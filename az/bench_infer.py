"""ネットワークの推論の速さと精度を, 推論の方式 (NetworkEvaluator の precision) ごとに比べる.

各方式について, 次を表示する:
    1回の評価の時間 (転送と結果の受け取りを含む. 自己対戦と同じ呼び出し方), 1秒あたりの局面数, autocast に対する速さ
    PyTorch の Transformer の推論用の高速な経路が使われたか
    fp32 に対する差: 価値の差の最大と平均, 合法手の方策の確率の差の最大, 最善手 (方策の確率が最大の手) の一致率

局面は, --data を指定すれば自己対戦の棋譜 (最初の part ファイル) から, 省略時はランダムに指した局から取る.

    python -m az.bench_infer --checkpoint runs/az11/checkpoints/gen_0021.pt
    python -m az.bench_infer --checkpoint runs/az11/checkpoints/gen_0021.pt --data runs/az11/data/gen_0034 --batch-sizes 233 460
    python -m az.bench_infer --checkpoint runs/az11/checkpoints/gen_0100.pt --precisions fp16 trt --batch-sizes 233 512

trt (TensorRT) は tensorrt が入っているときだけ既定で比べる (初回はエンジンを作るので 1 分程度かかる).

bl_ex のディレクトリで実行する.
"""
import argparse
import random
import time
from pathlib import Path

import numpy as np

import pybl
from az import features as F
from az import trt
from az.mcts import PRECISIONS, NetworkEvaluator


def random_positions(count: int, seed: int = 0) -> tuple:
    """ランダムに指した局から count 局面を集め, (planes, scalars, masks) を返す (合法手が2つ以上の局面だけ)"""
    rng = random.Random(seed)
    planes, scalars, masks = [], [], []
    while len(planes) < count:
        state = pybl.GameState(seed=rng.getrandbits(64))
        while not state.is_terminal and len(planes) < count:
            obs = state.observe(state.side_to_move)
            moves = obs.get_legal_moves()
            if len(moves) > 1:
                p, s = F.encode(obs)
                planes.append(p.astype(np.uint8))
                scalars.append(s)
                masks.append(F.legal_mask(obs))
            state.play(moves[rng.randrange(len(moves))])
    return np.stack(planes), np.stack(scalars).astype(np.float32), np.stack(masks)


def data_positions(directory, count: int) -> tuple:
    """自己対戦の棋譜の最初の part ファイルから count 局面を取り, (planes, scalars, masks) を返す"""
    files = sorted(Path(directory).glob("part_*.npz"))
    if not files:
        raise FileNotFoundError(f"{directory} に part_*.npz が無い")
    with np.load(files[0]) as data:
        n = min(count, len(data["planes"]))
        return data["planes"][:n], data["scalars"][:n].astype(np.float32), data["masks"][:n]


def masked_probs(logits: np.ndarray, masks: np.ndarray) -> np.ndarray:
    x = np.where(masks, logits.astype(np.float64), -np.inf)
    x = np.exp(x - x.max(axis=1, keepdims=True))
    return x / x.sum(axis=1, keepdims=True)


def uses_fast_path(evaluator, planes: np.ndarray, scalars: np.ndarray) -> bool:
    """1回の評価で, Transformer の推論用の高速な経路 (aten::_transformer_encoder_layer_fwd) が使われたか"""
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        evaluator(planes, scalars)
    return any(event.key == "aten::_transformer_encoder_layer_fwd" for event in prof.key_averages())


def time_calls(evaluator, planes: np.ndarray, scalars: np.ndarray, repeats: int, warmup: int = 10) -> float:
    """evaluator を repeats 回呼んだときの, 1回あたりの時間 (秒)"""
    for _ in range(warmup):
        evaluator(planes, scalars)
    start = time.perf_counter()
    for _ in range(repeats):
        evaluator(planes, scalars)
    return (time.perf_counter() - start) / repeats


def compare(model, device: str, planes, scalars, masks, batch_sizes, precisions, repeats: int) -> list:
    """方式ごと・バッチの大きさごとに, 速さと fp32 に対する差を測って行のリストで返す"""
    evaluators = {name: NetworkEvaluator(model, device, precision=name) for name in precisions}
    reference = NetworkEvaluator(model, device, precision="fp32")
    ref_logits, ref_values = reference(planes, scalars)
    ref_probs = masked_probs(ref_logits, masks)
    rows = []
    for name, evaluator in evaluators.items():
        logits, values = evaluator(planes, scalars)
        probs = masked_probs(logits, masks)
        diff = {"value_max": float(np.abs(values - ref_values).max()),
                "value_mean": float(np.abs(values - ref_values).mean()),
                "prob_max": float(np.abs(probs - ref_probs).max()),
                "argmax_agree": float((probs.argmax(1) == ref_probs.argmax(1)).mean())}
        fast = uses_fast_path(evaluator, planes[:batch_sizes[0]], scalars[:batch_sizes[0]])
        for size in batch_sizes:
            seconds = time_calls(evaluator, planes[:size], scalars[:size], repeats)
            rows.append({"precision": name, "batch": size, "ms": seconds * 1000, "per_sec": size / seconds,
                         "fast_path": fast, **diff})
    return rows


def main():
    parser = argparse.ArgumentParser(description="ネットワークの推論の速さと精度を, 推論の方式ごとに比べる")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data", default=None, help="局面を取る自己対戦の棋譜のディレクトリ (省略時はランダムに指した局)")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[233, 460],
                        help="1回に評価する局面の数 (自己対戦の同時 32 局で平均 233, 64 局でその約2倍)")
    parser.add_argument("--precisions", nargs="+", choices=PRECISIONS,
                        default=[p for p in PRECISIONS if p != "trt" or trt.available()])
    parser.add_argument("--repeats", type=int, default=300, help="時間を測る呼び出しの回数")
    args = parser.parse_args()

    import torch
    from az.model import load_checkpoint
    count = max(args.batch_sizes)
    planes, scalars, masks = data_positions(args.data, count) if args.data else random_positions(count)
    if len(planes) < count:
        raise SystemExit(f"局面が {len(planes)} しか無い (必要なのは {count})")
    model = load_checkpoint(args.checkpoint, device=args.device)[0]
    print(f"torch {torch.__version__}, 装置 {args.device}"
          + (f" ({torch.cuda.get_device_name()})" if args.device.startswith("cuda") else "")
          + f", 局面 {'棋譜 ' + args.data if args.data else 'ランダムに指した局'}")

    rows = compare(model, args.device, planes, scalars, masks, args.batch_sizes, args.precisions, args.repeats)
    base_name = "autocast" if "autocast" in args.precisions else rows[0]["precision"]   # 速さの比の基準
    base = {row["batch"]: row["ms"] for row in rows if row["precision"] == base_name}
    print(f"\n{'方式':<9} {'バッチ':>6} {'ms/回':>8} {'局面/秒':>9} {'対' + base_name:>10} {'高速経路':>8} "
          f"{'価値の差 最大':>13} {'平均':>9} {'確率の差 最大':>13} {'最善手の一致':>12}")
    for row in rows:
        ratio = f"{base[row['batch']] / row['ms']:.2f}倍" if row["batch"] in base else "-"
        print(f"{row['precision']:<9} {row['batch']:>6} {row['ms']:>8.2f} {row['per_sec']:>9.0f} {ratio:>10} "
              f"{'使う' if row['fast_path'] else '使わない':>8} {row['value_max']:>13.5f} {row['value_mean']:>9.5f} "
              f"{row['prob_max']:>13.5f} {row['argmax_agree'] * 100:>11.1f}%")


if __name__ == "__main__":
    main()
