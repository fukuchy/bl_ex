"""match.py --batch (試合をまたいでネットワークの評価をまとめる) のテスト"""
import contextlib
import io
import random
import sys

import pytest

import pybl
import match
import fake_net_agents

FAKE = "fake_net_agents:fake_az_move"


def make_tasks(count: int, spec1: str, spec2: str, seed: int = 0) -> list:
    rng = random.Random(seed)
    return [match.GameTask(i, spec1, spec2, i % 2 == 0, rng.getrandbits(64), rng.getrandbits(64), rng.getrandbits(64))
            for i in range(count)]


def summary(result) -> tuple:
    return result.index, result.winner, result.move_count, result.forced, result.agent_moves


@pytest.mark.parametrize("spec2", [f"{FAKE}@num_simulations=12", "random"])
def test_batched_games_match_sequential(spec2):
    tasks = make_tasks(7, FAKE, spec2, seed=1)
    sequential = [match.run_game(task) for task in tasks]
    fake_net_agents.EVALUATOR.batch_sizes.clear()
    batched = sorted(match.run_games_batched(tasks, 5), key=lambda r: r.index)
    assert [summary(r) for r in batched] == [summary(r) for r in sequential]
    assert max(fake_net_agents.EVALUATOR.batch_sizes) > 4          # 複数の試合の要求をまとめて評価した
    for result in batched:
        assert result.think_time[0] > 0
        assert all(t >= 0 for t in result.think_time)


def test_batched_games_without_network_agents():
    tasks = make_tasks(4, "random", "random", seed=2)
    batched = sorted(match.run_games_batched(tasks, 3), key=lambda r: r.index)
    assert [summary(r) for r in batched] == [summary(match.run_game(task)) for task in tasks]


def test_make_chunks_and_run_game_chunk():
    tasks = make_tasks(10, FAKE, "random")
    chunks = match.make_chunks(tasks, 8, 32)
    assert [len(c[0]) for c in chunks] == [2] * 5 and all(c[1] == 2 for c in chunks)
    many = make_tasks(1000, FAKE, "random")
    chunks = match.make_chunks(many, 8, 32)
    assert [t.index for c in chunks for t in c[0]] == list(range(1000))
    assert max(len(c[0]) for c in chunks) == 125 and all(c[1] == 32 for c in chunks)
    assert len(match.make_chunks(many, 2, 32)) == 8                 # 1つの塊は batch の 4 倍まで
    results = match.run_game_chunk((tasks[:6], 4))
    assert [r.index for r in results] == list(range(6))


def test_load_agent_finds_steps_function():
    import agent_az
    assert match.load_agent("az").steps_func is agent_az.az_move_steps
    assert match.load_agent("azp").steps_func is agent_az.az_policy_move_steps
    assert match.load_agent("azb@hand_checkpoint=x").steps_func is agent_az.az_belief_move_steps
    assert match.load_agent("azo").steps_func is agent_az.az_oracle_move_steps
    assert match.load_agent("random").steps_func is None


def main_output(argv: list) -> list:
    out = io.StringIO()
    saved = sys.argv
    sys.argv = ["match.py", *argv]
    try:
        with contextlib.redirect_stdout(out):
            match.main()
    finally:
        sys.argv = saved
    return out.getvalue().splitlines()


def run_main(argv: list) -> list:
    lines = main_output(argv)
    begin = next(i for i, line in enumerate(lines) if line.startswith("=== 結果"))
    end = next(i for i, line in enumerate(lines) if line.startswith("1手あたり"))
    return lines[begin + 1:end]         # 成績の部分 (時間を除く)


def test_main_with_batch_gives_same_results():
    args = ["6", FAKE, "random", "--seed", "3", "--quiet", "--affinity", "none"]
    assert run_main(args + ["--batch", "4"]) == run_main(args + ["--batch", "1"]) == run_main(args)


def test_default_batch():
    assert match.default_batch(match.load_agent("az"), match.load_agent("abdeck")) == match.DEFAULT_BATCH
    assert match.default_batch(match.load_agent("random"), match.load_agent(FAKE)) == match.DEFAULT_BATCH
    assert match.default_batch(match.load_agent("random"), match.load_agent("abdeck")) == 1
    base = ["2", "--seed", "1", "--quiet", "--affinity", "none"]
    assert any(f"同時 {match.DEFAULT_BATCH} 試合" in line for line in main_output([*base[:1], FAKE, "random", *base[1:]]))
    assert not any("同時" in line for line in main_output([*base[:1], "random", "random", *base[1:]]))
    assert not any("同時" in line for line in main_output([*base[:1], FAKE, "random", *base[1:], "--batch", "1"]))


def test_evaluate_with_batch():
    from az.evaluate import evaluate
    one = evaluate(FAKE, "random", 6, jobs=1, seed=4, batch=1)
    batched = evaluate(FAKE, "random", 6, jobs=1, seed=4, batch=4)
    assert (one["wins"], one["losses"], one["draws"]) == (batched["wins"], batched["losses"], batched["draws"])


def test_az_agents_batched_with_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    import numpy as np
    import agent_az
    from az import features as F
    from az.model import TokenNet, predict, save_checkpoint
    path = tmp_path / "net.pt"
    torch.manual_seed(0)
    model = TokenNet(d_model=32, layers=1, heads=2)
    save_checkpoint(path, model)
    tasks = make_tasks(4, f"az@checkpoint={path},num_simulations=16,batch_size=4", f"azp@checkpoint={path}", seed=5)
    results = list(match.run_games_batched(tasks, 4))
    assert sorted(r.index for r in results) == [0, 1, 2, 3]
    assert all(r.think_time[0] > 0 and r.think_time[1] > 0 for r in results)
    # azp (評価器を通す実装) は, 以前の実装 (predict の確率が最大の合法手) と同じ手を選ぶ
    model.eval()
    state = pybl.GameState(seed=6)
    rng = random.Random(0)
    for _ in range(20):
        if state.is_terminal:
            break
        obs = state.observe(state.side_to_move)
        moves = obs.get_legal_moves()
        if len(moves) > 1:
            planes, scalars = F.encode(obs)
            with torch.no_grad():
                probs, _ = predict(model, planes[None], scalars[None], F.legal_mask(obs)[None])
            assert agent_az.az_policy_move(obs, checkpoint=str(path)) == moves[int(np.argmax(probs[0][moves]))]
        state.play(moves[rng.randrange(len(moves))])
