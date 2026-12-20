"""TensorRT でネットワークを推論する (NetworkEvaluator の precision="trt").

PyTorch の fp16 の推論では, 行列の積の間の細かい処理 (LayerNorm, 足し算, softmax など) にも GPU の処理を 1 つずつ
起動するので, 計算の量に比べて時間がかかる. TensorRT はそれらをまとめた GPU の処理に作り直す (エンジンを作る).
探索と学習は何も変わらず, 推論の数値が fp16 の丸めの分だけ違う.

流れ:
    1. ネットワークを fp16 の ONNX に書き出す (入出力は fp32 で, 中で fp16 に変換する). TokenNet は, 書き出しやすい
       同じ計算 (ExportTokenNet) に置き換える (PyTorch の Transformer の推論用の高速な経路は ONNX に書き出せないため)
    2. TensorRT のエンジンを作る (1 分程度). 精度は ONNX の型の通り (fp16) にする. 新しい TensorRT は型を ONNX の通りに
       使う方式 (strongly typed) だけになり, 「fp16 で計算して」という指定 (BuilderFlag.FP16) が無いため.
       バッチの大きさは 1〜MAX_BATCH (それより大きければ分けて評価する)
    3. エンジンはファイルに保存して使い回す (trt_cache/. 重み・TensorRT の版・GPU が同じなら作り直さない).
       自己対戦の複数のプロセスが同時に同じエンジンを求めたときは, 1 つのプロセスだけが作り, 他はそれを待つ

使うには, Windows などの GPU の環境で pip install tensorrt onnx を行い (onnx は ONNX への書き出しに要る), 環境変数 BL_PRECISION=trt を設定する.
    python -m az.bench_infer --checkpoint runs/az11/checkpoints/gen_0100.pt --precisions fp16 trt
"""
import copy
import hashlib
import io
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from az import features as F

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = Path(os.environ.get("BL_TRT_CACHE") or ROOT / "trt_cache")
MAX_BATCH = 1024            # エンジンが受け付けるバッチの最大 (自己対戦の同時 32 局 × 16 = 512 の倍)
OPT_BATCH = 512             # エンジンを最も速くするバッチの大きさ
KEEP_ENGINES = 16           # キャッシュに残すエンジンの数 (古いものから消す)
LOCK_TIMEOUT = 30 * 60      # 他のプロセスがエンジンを作り終えるのを待つ時間の上限 (秒). これより古いロックは消す
INPUTS = ("planes", "scalars")
OUTPUTS = ("logits", "value")


def available() -> bool:
    """TensorRT が使えるか (tensorrt と onnx を読み込めて, CUDA が使える)"""
    try:
        import onnx  # noqa: F401
        import tensorrt  # noqa: F401
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


# ---------------------------------------------------------------------------
# ONNX への書き出し
# ---------------------------------------------------------------------------

def _export_module(model):
    import torch
    from torch import nn

    class ExportTokenNet(nn.Module):
        """TokenNet と同じ計算を, ONNX に書き出しやすい演算だけで行う (fp32 で TokenNet.forward と一致する).

        - Transformer の層は, PyTorch の推論用の高速な経路を使わず, 行列の積と softmax で書く
        - カードとフラッグの埋め込みのうち, 色・数字・位置の one-hot (定数) の分は前もって計算して足す
          (バッチの大きさに合わせて定数を並べる expand を使わない)
        """

        def __init__(self, net):
            super().__init__()
            self.net = net
            d = net.card_embed.out_features
            loc = self.num_planes = net.num_planes       # oracle=True なら 24
            w = net.card_embed.weight
            self.card_loc = nn.Parameter(w[:, :loc].detach().clone(), requires_grad=False)
            self.register_buffer("card_const", (net.card_identity @ w[:, loc:].T + net.card_embed.bias).detach())
            w = net.flag_embed.weight
            self.flag_scalar_w = nn.Parameter(w[:, :4].detach().clone(), requires_grad=False)
            self.flag_count_w = nn.Parameter(w[:, 4 + F.NUM_FLAGS:].detach().clone(), requires_grad=False)
            self.register_buffer("flag_const",
                                 (net.flag_position @ w[:, 4:4 + F.NUM_FLAGS].T + net.flag_embed.bias).detach())
            for layer in net.encoder.layers:
                if not layer.norm_first or layer.activation_relu_or_gelu != 1:
                    raise ValueError("ExportTokenNet は norm_first=True, activation=relu の層だけに対応する")
            heads = {layer.self_attn.num_heads for layer in net.encoder.layers}
            assert len(heads) == 1
            self.d_model, self.heads = d, heads.pop()
            self.tokens = F.NUM_CARDS + F.NUM_FLAGS + 1     # 形は定数で持つ (書き出しで可変なのはバッチだけ)

        def forward(self, planes, scalars):
            net = self.net
            location = planes.reshape(-1, self.num_planes, F.NUM_CARDS).transpose(1, 2)     # (B, 60, 20 or 24)
            card = location @ self.card_loc.T + self.card_const                              # (B, 60, d)
            flag_scalars = scalars[:, :F.SCALAR_DECK].reshape(-1, 4, F.NUM_FLAGS).transpose(1, 2)   # (B, 9, 4)
            counts = torch.stack([location[:, :, F.PLANE_MY_FLAG:F.PLANE_OPP_FLAG].sum(1),
                                  location[:, :, F.PLANE_OPP_FLAG:F.NUM_PLANES].sum(1)], 2) / 3.0   # (B, 9, 2)
            flag = flag_scalars @ self.flag_scalar_w.T + counts @ self.flag_count_w.T + self.flag_const
            glob = net.global_embed(scalars[:, F.SCALAR_DECK:]).unsqueeze(1)                  # (B, 1, d)
            h = torch.cat([card, flag, glob], 1)
            for layer in net.encoder.layers:
                h = h + self._attention(layer.self_attn, layer.norm1(h))
                h = h + layer.linear2(torch.relu(layer.linear1(layer.norm2(h))))
            if net.encoder.norm is not None:
                h = net.encoder.norm(h)
            h = net.norm(h)
            card, flag, glob = h[:, :F.NUM_CARDS], h[:, F.NUM_CARDS:F.NUM_CARDS + F.NUM_FLAGS], h[:, -1]
            pair = net.policy_card(card) @ net.policy_flag(flag).transpose(1, 2) / math.sqrt(self.d_model)
            logits = torch.cat([pair.reshape(-1, F.NUM_CARDS * F.NUM_FLAGS), net.policy_pass(glob)], 1)
            return logits, torch.tanh(net.value_head(glob)).squeeze(-1)

        def _attention(self, mha, x):
            n, d, heads = self.tokens, self.d_model, self.heads
            qkv = torch.nn.functional.linear(x, mha.in_proj_weight, mha.in_proj_bias)
            qkv = qkv.reshape(-1, n, 3, heads, d // heads).permute(2, 0, 3, 1, 4)          # (3, B, H, N, d/H)
            q, k, v = qkv[0], qkv[1], qkv[2]
            weights = torch.softmax(q @ k.transpose(-1, -2) * (1.0 / math.sqrt(d // heads)), -1)
            return mha.out_proj((weights @ v).transpose(1, 2).reshape(-1, n, d))

    class Cast(nn.Module):
        """入力 (fp32) を dtype に変換してネットワークに渡し, 出力を fp32 に戻す"""

        def __init__(self, inner, dtype):
            super().__init__()
            self.inner, self.dtype = inner, dtype

        def forward(self, planes, scalars):
            logits, value = self.inner(planes.to(self.dtype), scalars.to(self.dtype))
            return logits.float(), value.float()

    model = copy.deepcopy(model).float().cpu().eval()
    inner = ExportTokenNet(model).eval() if model.config.get("arch") == "token" else model
    return Cast(inner, torch.float32).eval()


def input_shapes(model) -> dict:
    """エンジンの入力の形 (バッチを除く). oracle=True のネットワークは oracle の入力を含む"""
    oracle = bool(getattr(model, "config", {}).get("oracle"))       # az.model.input_sizes と同じ (torch を読まない)
    planes = F.NUM_PLANES + (F.NUM_ORACLE_PLANES if oracle else 0)
    scalars = F.NUM_SCALARS + (F.NUM_ORACLE_SCALARS if oracle else 0)
    return {"planes": (planes, *F.PLANE_SHAPE), "scalars": (scalars,)}


def export_onnx(model, half: bool = False, device="cpu") -> bytes:
    """ネットワークを ONNX (バッチの大きさは可変) に書き出して, その内容を返す.
    入出力はどちらも fp32. half なら中の計算 (重みを含む) を fp16 にする (device で書き出す. CPU では fp16 の計算が
    使えないことがあるので cuda を渡す)"""
    import torch
    try:
        import onnx  # noqa: F401     (PyTorch の ONNX への書き出しが使う)
    except ImportError:
        raise ImportError("onnx が入っていません (pip install onnx)") from None
    module = _export_module(model)
    if half:
        module.inner.half()
        module.dtype = torch.float16
    module = module.to(device)
    shapes = input_shapes(model)
    planes = torch.zeros(2, *shapes["planes"], device=device)
    scalars = torch.zeros(2, *shapes["scalars"], device=device)
    extra = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    buffer = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(module, (planes, scalars), buffer, input_names=list(INPUTS), output_names=list(OUTPUTS),
                          dynamic_axes={name: {0: "batch"} for name in INPUTS + OUTPUTS}, opset_version=17,
                          do_constant_folding=True, **extra)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# エンジンを作る・使い回す
# ---------------------------------------------------------------------------

def engine_key(model, device) -> str:
    """エンジンを使い回すための鍵: 重み・構造・TensorRT と PyTorch の版・GPU・バッチの範囲が同じなら同じ"""
    import tensorrt as trt
    import torch
    h = hashlib.sha256()
    props = torch.cuda.get_device_properties(device)
    h.update(json.dumps({"config": model.config, "trt": trt.__version__, "torch": torch.__version__,
                         "gpu": props.name, "cc": [props.major, props.minor], "batch": [OPT_BATCH, MAX_BATCH],
                         "version": 2}, sort_keys=True).encode())
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()[:24]


_LOGGER = None


def _logger():
    """TensorRT のログの出力先. TensorRT はプロセスで 1 つしか使わないので, 作ったものを使い回す
    (別のものを渡すと, 推論を始めるたびに警告が出る)"""
    global _LOGGER
    if _LOGGER is None:
        import tensorrt as trt
        _LOGGER = trt.Logger(trt.Logger.WARNING)
    return _LOGGER


def build_engine(onnx: bytes, log=print, shapes: dict | None = None) -> bytes:
    """ONNX から fp16 の TensorRT のエンジンを作り, その内容 (保存できるバイト列) を返す.
    shapes: 入力の形 (バッチを除く. input_shapes). 省略時は oracle の入力が無いネットワークの形"""
    import tensorrt as trt
    logger = _logger()
    builder = trt.Builder(logger)
    flags = 0
    if int(trt.__version__.split(".")[0]) < 10:         # TensorRT 8 では明示的なバッチの次元を指定する
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT が ONNX を読めませんでした:\n{errors}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if hasattr(trt.BuilderFlag, "FP16"):    # 古い TensorRT (型を ONNX の通りに使う方式だけになる前) では fp16 を許す
        config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    shapes = shapes or {"planes": (F.NUM_PLANES, *F.PLANE_SHAPE), "scalars": (F.NUM_SCALARS,)}
    for name, shape in shapes.items():
        profile.set_shape(name, (1, *shape), (OPT_BATCH, *shape), (MAX_BATCH, *shape))
    config.add_optimization_profile(profile)
    start = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT のエンジンを作れませんでした (上の TensorRT のメッセージを見てください)")
    log(f"  TensorRT {trt.__version__} のエンジンを作りました ({time.perf_counter() - start:.0f} 秒)")
    return bytes(serialized)


def _prune(cache: Path) -> None:
    """古いエンジンを消して, KEEP_ENGINES 個だけ残す"""
    engines = sorted(cache.glob("*.engine"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in engines[KEEP_ENGINES:]:
        try:
            path.unlink()
        except OSError:             # 他のプロセスが読んでいる (Windows) など. 次の機会に消す
            pass


def load_or_build_engine(model, device, cache: Path | None = None, log=None) -> bytes:
    """キャッシュにエンジンがあれば読み込み, 無ければ作って保存する. 同時に呼ばれたときは 1 つのプロセスだけが作る"""
    log = log or (lambda text: print(text, file=sys.stderr, flush=True))
    cache = Path(cache or CACHE_DIR)
    cache.mkdir(parents=True, exist_ok=True)
    key = engine_key(model, device)
    path, lock = cache / f"{key}.engine", cache / f"{key}.lock"
    start = time.time()
    while True:
        if path.exists():
            os.utime(path)          # 使ったエンジンは新しいものとして残す
            return path.read_bytes()
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:     # 他のプロセスが作っている
            try:
                if time.time() - lock.stat().st_mtime > LOCK_TIMEOUT:
                    lock.unlink()   # 作っていたプロセスが止まった
                    continue
            except FileNotFoundError:
                continue
            if time.time() - start > LOCK_TIMEOUT:
                raise TimeoutError(f"TensorRT のエンジン {path} ができるのを待ちきれませんでした")
            time.sleep(1.0)
            continue
        os.close(fd)
        try:
            if path.exists():       # ロックを取る直前に他のプロセスが作り終えた
                continue
            log(f"TensorRT のエンジンを作っています (初回だけ. 鍵 {key}) ...")
            engine = build_engine(export_onnx(model, half=True, device=device), log, shapes=input_shapes(model))
            temp = path.with_suffix(f".tmp{os.getpid()}")
            temp.write_bytes(engine)
            os.replace(temp, path)
            _prune(cache)
            return engine
        finally:
            try:
                lock.unlink()
            except FileNotFoundError:
                pass


# ---------------------------------------------------------------------------
# 推論
# ---------------------------------------------------------------------------

class TrtRunner:
    """TensorRT のエンジンで (planes, scalars) → (方策のロジット (B, 541), 価値 (B,)) を求める"""

    def __init__(self, model, device="cuda", cache: Path | None = None, log=None):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("TensorRT は cuda の装置でしか使えません")
        try:
            import tensorrt as trt
        except ImportError:
            raise ImportError("TensorRT が入っていません (pip install tensorrt)") from None
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        with torch.cuda.device(self.device):
            engine = load_or_build_engine(model, self.device, cache, log)
            self.logger = _logger()
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(engine)
            if self.engine is None:
                raise RuntimeError("TensorRT のエンジンを読み込めませんでした")
            self.context = self.engine.create_execution_context()
            self.stream = torch.cuda.Stream(self.device)     # 既定のストリームでは TensorRT が余分な同期をする
        to_torch = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
        self.dtypes = {name: to_torch[self.engine.get_tensor_dtype(name)] for name in INPUTS + OUTPUTS}

    def __call__(self, planes: np.ndarray, scalars: np.ndarray) -> tuple:
        n = len(planes)
        if n <= MAX_BATCH:
            return self._run(planes, scalars)
        parts = [self._run(planes[i:i + MAX_BATCH], scalars[i:i + MAX_BATCH]) for i in range(0, n, MAX_BATCH)]
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    def _run(self, planes: np.ndarray, scalars: np.ndarray) -> tuple:
        torch = self.torch
        n = len(planes)
        with torch.inference_mode(), torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            tensors = {
                "planes": torch.as_tensor(planes, device=self.device).to(self.dtypes["planes"]).contiguous(),
                "scalars": torch.as_tensor(scalars, device=self.device).to(self.dtypes["scalars"]).contiguous(),
                "logits": torch.empty((n, F.NUM_ACTIONS), dtype=self.dtypes["logits"], device=self.device),
                "value": torch.empty((n,), dtype=self.dtypes["value"], device=self.device),
            }
            for name in INPUTS:
                self.context.set_input_shape(name, tuple(tensors[name].shape))
            for name, tensor in tensors.items():
                self.context.set_tensor_address(name, tensor.data_ptr())
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT の推論に失敗しました")
            return tensors["logits"].float().cpu().numpy(), tensors["value"].float().cpu().numpy()
