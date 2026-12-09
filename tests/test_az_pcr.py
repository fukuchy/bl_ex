"""az/selfplay.py の Playout cap randomization (full_search_prob, fast_simulations) のテスト (torch は使わない)"""
import argparse

import numpy as np
import pytest

from az import features as F
from az import mcts
from az import selfplay


class RowEvaluator:
    """各局面の入力だけから (ロジット, 価値) を決める評価器"""

    def __call__(self, planes, scalars):
        flat = planes.reshape(len(planes), -1).astype(np.float32)
        logits = flat[:, :F.NUM_ACTIONS] * 0.5 - np.arange(F.NUM_ACTIONS, dtype=np.float32) * 0.003
        values = np.tanh(flat.sum(1) * 0.01 + scalars.sum(1) * 0.05 - 0.3).astype(np.float32)
        return logits, values


def config(**overrides):
    return {**selfplay.DEFAULT_CONFIG, "num_simulations": 16, "fast_simulations": 4, "batch_size": 4,
            "temperature_moves": 4, **overrides}


def play(cfg, games: int = 1, seed: int = 0, monkeypatch=None) -> tuple:
    """games 局の自己対戦を行い, (記録のリスト, 探索の呼び出しの (シミュレーションの回数, dirichlet_alpha) のリスト) を返す"""
    calls = []
    original = mcts.search_steps

    def recording(obs, **kwargs):
        calls.append((kwargs["num_simulations"], kwargs["dirichlet_alpha"]))
        return original(obs, **kwargs)

    monkeypatch.setattr(mcts, "search_steps", recording)
    tasks = [(i, seed + i, cfg) for i in range(games)]
    return list(selfplay.play_games_batched(tasks, RowEvaluator(), concurrency=2)), calls


def test_default_records_every_decision(monkeypatch):
    records, calls = play(config(), games=2, monkeypatch=monkeypatch)
    assert selfplay.DEFAULT_CONFIG["full_search_prob"] == 1.0
    assert calls and set(calls) == {(16, selfplay.DEFAULT_CONFIG["dirichlet_alpha"])}
    assert sum(len(r["values"]) for r in records) == len(calls)


def test_playout_cap_randomization(monkeypatch):
    records, calls = play(config(full_search_prob=0.25), games=6, monkeypatch=monkeypatch)
    full = [c for c in calls if c[0] == 16]
    fast = [c for c in calls if c[0] == 4]
    assert len(full) + len(fast) == len(calls)
    assert all(alpha == selfplay.DEFAULT_CONFIG["dirichlet_alpha"] for _, alpha in full)
    assert all(alpha == 0.0 for _, alpha in fast)                     # 記録しない手はノイズなし
    assert sum(len(r["values"]) for r in records) == len(full)       # 記録するのは全探索の手だけ
    assert 0.1 < len(full) / len(calls) < 0.45
    for record in records:
        n = len(record["values"])
        assert all(len(record[key]) == n for key in record)
        assert np.allclose(record["policy"].astype(np.float32).sum(1), 1.0, atol=1e-2)


def test_playout_cap_randomization_is_reproducible(monkeypatch):
    first, _ = play(config(full_search_prob=0.3), games=2, seed=5, monkeypatch=monkeypatch)
    second, _ = play(config(full_search_prob=0.3), games=2, seed=5, monkeypatch=monkeypatch)
    for a, b in zip(sorted(first, key=lambda r: r["games"][0] if len(r["games"]) else -1),
                    sorted(second, key=lambda r: r["games"][0] if len(r["games"]) else -1)):
        assert all(np.array_equal(a[key], b[key]) for key in a)


def test_no_full_search_records_nothing(monkeypatch):
    records, calls = play(config(full_search_prob=0.0), games=1, monkeypatch=monkeypatch)
    assert calls and set(calls) == {(4, 0.0)}
    record = records[0]
    assert len(record["values"]) == 0
    assert record["planes"].shape == (0, F.NUM_PLANES, *F.PLANE_SHAPE)
    assert record["policy"].shape == (0, F.NUM_ACTIONS)


def test_config_arguments():
    parser = argparse.ArgumentParser()
    selfplay.add_config_arguments(parser)
    args = parser.parse_args([])
    assert (args.full_search_prob, args.fast_simulations) == (1.0, 100)
    args = parser.parse_args(["--full-search-prob", "0.25", "--fast-simulations", "150"])
    assert (args.full_search_prob, args.fast_simulations) == (0.25, 150)
