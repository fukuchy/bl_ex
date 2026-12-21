"""PyBL の C++ 版のアルファベータ法 (pybl.alphabeta_search) が, agent_ab.py の Python 版と同じ結果になることのテスト"""
import random

import pytest

import pybl
import agent_ab
from agent_abDeck import abdeck_move

if not hasattr(pybl, "alphabeta_search"):
    pytest.skip("PyBL が古い (pybl.alphabeta_search が無い). PyBL を作り直す", allow_module_level=True)

PARAMS = (agent_ab.WIN_SCORE, agent_ab.CLAIMED_FLAG_SCORE, agent_ab.FLAG_DIFF_LIMIT)


def random_positions(count: int, seed: int, min_moves: int = 0, max_moves: int = 80):
    """ランダムに手を進めた局面を, 手番のプレイヤーの観測から生成した局面 (abdeck が探索する局面) にして返す"""
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        state = pybl.GameState(seed=rng.getrandbits(32))
        for _ in range(rng.randrange(min_moves, max_moves)):
            if state.is_terminal:
                break
            moves = state.get_legal_moves()
            state.play(moves[rng.randrange(len(moves))])
        if not state.is_terminal:
            out.append(state.observe(state.side_to_move).sample_state(seed=rng.getrandbits(64)))
    return out


def test_fast_is_used():
    assert agent_ab._FAST


@pytest.mark.parametrize("seed", range(3))
def test_evaluate_matches_python(seed):
    for state in random_positions(200, seed):
        assert pybl.alphabeta_evaluate(state, *PARAMS) == agent_ab.evaluate(state)


@pytest.mark.parametrize("depth, count", [(1, 100), (2, 60), (3, 8)])
def test_search_matches_python(depth, count):
    for state in random_positions(count, depth):
        before = str(state)
        move, value = pybl.alphabeta_search(state, depth, *PARAMS)
        assert str(state) == before  # 探索の後, 局面が元に戻る
        assert (int(move), value) == agent_ab._search_root_py(state, depth)


def test_abdeck_move_matches_python(monkeypatch):
    """abdeck の手 (局面の生成と投票を含む) が, Python 版の探索を使った場合と一致する"""
    obs_list = [s.observe(s.side_to_move) for s in random_positions(15, 20, max_moves=40)]  # 山札が残っている局面
    fast = [abdeck_move(obs, rng=random.Random(i)) for i, obs in enumerate(obs_list)]
    monkeypatch.setattr(agent_ab, "_FAST", False)
    slow = [abdeck_move(obs, rng=random.Random(i)) for i, obs in enumerate(obs_list)]
    assert fast == slow


def test_search_rejects_terminal_and_bad_depth():
    state = random_positions(1, 0)[0]
    with pytest.raises(ValueError):
        pybl.alphabeta_search(state, 0)
    while not state.is_terminal:
        state.play(state.get_legal_moves()[0])
    with pytest.raises(ValueError):
        pybl.alphabeta_search(state, 2)
