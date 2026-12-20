"""az/trt.py (TensorRT による推論) のテスト. TensorRT と CUDA が無い環境では, 書き出しの計算とキャッシュの仕組みだけを調べる"""
import os
import time

import numpy as np
import pytest

from az import trt


def _token_net(torch, hand_head=False, oracle=False):
    from az.model import TokenNet
    torch.manual_seed(0)
    model = TokenNet(d_model=32, layers=2, heads=2, hand_head=hand_head, oracle=oracle)
    for p in model.parameters():            # 0 で初期化された重み (補助の出力) も含め, 値を散らす
        torch.nn.init.normal_(p, std=0.2)
    return model.eval()


@pytest.mark.parametrize("hand_head,oracle", [(False, False), (True, False), (False, True)])
def test_export_module_matches_token_net(hand_head, oracle):
    """ONNX に書き出す計算 (ExportTokenNet) は, fp32 で TokenNet.forward と同じ値になる"""
    torch = pytest.importorskip("torch")
    from az import features as F
    from az.bench_infer import random_positions
    model = _token_net(torch, hand_head, oracle)
    planes, scalars, _ = random_positions(40, seed=2)
    if oracle:      # 公開カードの入力も散らす
        rng = np.random.default_rng(0)
        codes = rng.integers(0, 48, size=(len(planes), F.NUM_CARDS)) * (rng.random((len(planes), F.NUM_CARDS)) < 0.3)
        planes = np.concatenate([planes.astype(np.float32), F.oracle_planes(codes)], 1)
        scalars = np.concatenate([scalars, rng.random((len(scalars), 1)).astype(np.float32)], 1)
    p, s = torch.as_tensor(planes).float(), torch.as_tensor(scalars).float()
    module = trt._export_module(model)
    with torch.no_grad():
        ref_logits, ref_values = model(p, s)
        logits, values = module(p, s)
    assert logits.shape == ref_logits.shape and values.shape == ref_values.shape
    assert torch.allclose(logits, ref_logits, atol=1e-4) and torch.allclose(values, ref_values, atol=1e-5)
    assert all(param.dtype == torch.float32 for param in model.parameters())     # 元のネットワークは変えない


def test_export_onnx():
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    onnx = trt.export_onnx(_token_net(torch))
    assert isinstance(onnx, bytes) and len(onnx) > 10_000
    ort = pytest.importorskip("onnxruntime")
    from az.bench_infer import random_positions
    planes, scalars, _ = random_positions(5, seed=4)
    session = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
    logits, values = session.run(None, {"planes": planes.astype(np.float32), "scalars": scalars.astype(np.float32)})
    with torch.no_grad():
        ref_logits, ref_values = _token_net(torch)(torch.as_tensor(planes).float(), torch.as_tensor(scalars).float())
    assert np.allclose(logits, ref_logits.numpy(), atol=1e-4) and np.allclose(values, ref_values.numpy(), atol=1e-5)


@pytest.fixture
def fake_build(monkeypatch):
    """エンジンを作る部分を偽物にする (キャッシュとロックの仕組みだけを調べる). 作った回数を数える"""
    calls = []
    monkeypatch.setattr(trt, "engine_key", lambda model, device: f"key{model}")
    monkeypatch.setattr(trt, "export_onnx", lambda model, **kwargs: b"onnx")

    def build(onnx, log=print, **kwargs):
        calls.append(onnx)
        return b"engine"
    monkeypatch.setattr(trt, "build_engine", build)
    return calls


def test_engine_cache(tmp_path, fake_build):
    logs = []
    assert trt.load_or_build_engine(1, None, tmp_path, logs.append) == b"engine"
    assert trt.load_or_build_engine(1, None, tmp_path, logs.append) == b"engine"      # 2 回目は保存したものを読む
    assert len(fake_build) == 1 and len(logs) == 1
    assert (tmp_path / "key1.engine").exists() and not list(tmp_path.glob("*.lock"))
    trt.load_or_build_engine(2, None, tmp_path, logs.append)                         # 重みが違えば作り直す
    assert len(fake_build) == 2


def test_engine_cache_waits_for_other_process(tmp_path, fake_build, monkeypatch):
    """他のプロセスがロックを持っていれば作らずに待ち, そのプロセスが止まって古くなったロックは消して作る"""
    lock = tmp_path / "key1.lock"
    lock.write_text("")
    sleeps = []

    def sleep(seconds):                     # 待っている間に, 他のプロセスがエンジンを作り終える
        sleeps.append(seconds)
        (tmp_path / "key1.engine").write_bytes(b"other")
        lock.unlink()
    monkeypatch.setattr(trt.time, "sleep", sleep)
    assert trt.load_or_build_engine(1, None, tmp_path, print) == b"other"
    assert sleeps and not fake_build

    stale = tmp_path / "key2.lock"
    stale.write_text("")
    old = time.time() - trt.LOCK_TIMEOUT - 10
    os.utime(stale, (old, old))
    assert trt.load_or_build_engine(2, None, tmp_path, print) == b"engine"
    assert len(fake_build) == 1 and not stale.exists()


def test_engine_cache_keeps_recent(tmp_path, fake_build, monkeypatch):
    monkeypatch.setattr(trt, "KEEP_ENGINES", 3)
    for k in range(5):
        trt.load_or_build_engine(k, None, tmp_path, print)
        old = time.time() - 100 + k
        os.utime(tmp_path / f"key{k}.engine", (old, old))
    assert sorted(p.name for p in tmp_path.glob("*.engine")) == ["key2.engine", "key3.engine", "key4.engine"]


def test_trt_requires_cuda():
    torch = pytest.importorskip("torch")
    from az.mcts import NetworkEvaluator
    with pytest.raises(ValueError):
        NetworkEvaluator(_token_net(torch), "cpu", precision="trt")


def test_trt_evaluator_matches_fp32(tmp_path, monkeypatch):
    if not trt.available():
        pytest.skip("TensorRT か CUDA が無い")
    import torch
    from az.bench_infer import masked_probs, random_positions
    from az.mcts import NetworkEvaluator
    monkeypatch.setattr(trt, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(trt, "MAX_BATCH", 32)              # 32 を超える呼び出しは分けて評価する
    monkeypatch.setattr(trt, "OPT_BATCH", 16)
    model = _token_net(torch, hand_head=True).to("cuda")
    planes, scalars, masks = random_positions(70, seed=5)
    fp32 = NetworkEvaluator(model, "cuda", precision="fp32")
    monkeypatch.setenv("BL_PRECISION", "trt")
    engine = NetworkEvaluator(model, "cuda")
    assert engine.precision == "trt" and len(list(tmp_path.glob("*.engine"))) == 1
    for n in (1, 32, 70):
        logits, values = engine(planes[:n], scalars[:n])
        ref_logits, ref_values = fp32(planes[:n], scalars[:n])
        assert logits.shape == (n, ref_logits.shape[1]) and values.shape == (n,) and logits.dtype == np.float32
        assert np.abs(values - ref_values).max() < 0.02
        assert np.abs(masked_probs(logits, masks[:n]) - masked_probs(ref_logits, masks[:n])).max() < 0.02
    start = time.perf_counter()
    NetworkEvaluator(model, "cuda", precision="trt")          # 2 回目は保存したエンジンを読むだけ
    assert time.perf_counter() - start < 10 and len(list(tmp_path.glob("*.engine"))) == 1
