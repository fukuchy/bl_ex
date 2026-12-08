"""az/mcts.py (ネットワークを使う ISMCTS) のテスト"""
import math
import random

import numpy as np
import pytest

import pybl
from az import features as F
from az import mcts


class UniformEvaluator:
    """方策は一様 (ロジット 0), 価値は 0 を返すダミーの評価器. 呼び出しのバッチの大きさを記録する"""

    def __init__(self):
        self.batch_sizes = []

    def __call__(self, planes, scalars):
        self.batch_sizes.append(len(planes))
        return np.zeros((len(planes), F.NUM_ACTIONS), dtype=np.float32), np.zeros(len(planes), dtype=np.float32)


class LosingEvaluator(UniformEvaluator):
    """方策は一様, 価値は手番のプレイヤーから見て常に +0.5 (ルートの手を指した直後の局面は相手の手番なので, ルートの手の Q は負になる)"""

    def __call__(self, planes, scalars):
        logits, values = super().__call__(planes, scalars)
        return logits, values + 0.5


def random_position(seed: int, max_moves: int = 30) -> pybl.GameState:
    rng = random.Random(seed)
    while True:
        state = pybl.GameState(seed=rng.getrandbits(32))
        for _ in range(rng.randrange(max_moves)):
            if state.is_terminal:
                break
            moves = state.get_legal_moves()
            state.play(moves[rng.randrange(len(moves))])
        if not state.is_terminal and len(state.get_legal_moves()) > 1:
            return state


def walk(node):
    yield node
    for child in node.children.values():
        yield from walk(child)


@pytest.mark.parametrize("seed", range(6))
def test_visit_counts_and_virtual_loss(seed, monkeypatch):
    state = random_position(seed)
    obs = state.observe(state.side_to_move)
    roots = []
    original = mcts.Node

    class RecordingNode(original):
        __slots__ = ()

        def __init__(self, move, player, parent):
            super().__init__(move, player, parent)
            if parent is None:
                roots.append(self)

    monkeypatch.setattr(mcts, "Node", RecordingNode)
    evaluator = UniformEvaluator()
    result = mcts.search(obs, evaluator, num_simulations=150, batch_size=8, rng=random.Random(seed))
    assert result.visits.sum() == 150
    root = roots[0]
    for node in walk(root):
        if node is not root:
            # 仮想損失が取り除かれていれば, 価値の平均は -1〜1 に収まる
            assert node.visits >= 1 and abs(node.value_sum) <= node.visits + 1e-9
        assert sum(c.visits for c in node.children.values()) <= max(node.visits, 150)
    assert max(evaluator.batch_sizes) <= 8


@pytest.mark.parametrize("seed", range(6))
def test_policy_target(seed):
    state = random_position(seed)
    obs = state.observe(state.side_to_move)
    result = mcts.search(obs, UniformEvaluator(), num_simulations=100, rng=random.Random(seed))
    legal = set(obs.get_legal_moves().tolist())
    assert result.policy.sum() == pytest.approx(1.0, abs=1e-5)
    assert all(result.policy[a] == 0 for a in range(F.NUM_ACTIONS) if a not in legal)
    # 代表にまとめた手は, 同等な手に均等に分けられる
    classes = mcts._equivalence_classes(obs, True)
    for rep, members in classes.items():
        values = result.policy[members]
        assert np.allclose(values, values[0])


def test_initial_position_uses_symmetry():
    state = pybl.GameState(seed=0)
    obs = state.observe(state.side_to_move)
    result = mcts.search(obs, UniformEvaluator(), num_simulations=50, rng=random.Random(0))
    assert len(result.moves) == 35                       # 63 手が左右対称で 35 手にまとまる
    full = mcts.search(obs, UniformEvaluator(), num_simulations=50, use_representatives=False, rng=random.Random(0))
    assert len(full.moves) == 63


def test_reproducible():
    state = random_position(7)
    obs = state.observe(state.side_to_move)
    a = mcts.search(obs, UniformEvaluator(), num_simulations=80, rng=random.Random(3))
    b = mcts.search(obs, UniformEvaluator(), num_simulations=80, rng=random.Random(3))
    assert a.best_move() == b.best_move() and np.array_equal(a.visits, b.visits)


def find_winning_positions(count: int):
    """その手を指せば勝ちが決まる手と, そうでない手の両方がある局面を集める"""
    found, seed = [], 0
    while len(found) < count and seed < 3000:
        rng = random.Random(seed)
        state = pybl.GameState(seed=seed)
        seed += 1
        while not state.is_terminal:
            me = state.side_to_move
            win = pybl.FIRST_WIN if me == pybl.FIRST else pybl.SECOND_WIN
            moves = state.get_legal_moves().tolist()
            winning = []
            for m in moves:
                s = state.copy(); s.play(m)
                if s.result == win:
                    winning.append(m)
            if winning and len(winning) < len(moves):
                found.append((state.copy(), set(winning)))
                break
            state.play(moves[rng.randrange(len(moves))])
    return found


@pytest.mark.parametrize("case", range(5))
def test_finds_immediate_win(case):
    positions = find_winning_positions(5)
    state, winning = positions[case]
    obs = state.observe(state.side_to_move)
    result = mcts.search(obs, UniformEvaluator(), num_simulations=300, use_representatives=False,
                         rng=random.Random(case))
    assert result.best_move() in winning


@pytest.mark.parametrize("seed", range(5))
def test_fpu_reduction_narrows_search_in_losing_positions(seed):
    state = random_position(seed, max_moves=10)
    obs = state.observe(state.side_to_move)
    kwargs = dict(num_simulations=100, batch_size=1, use_representatives=False)
    absolute = mcts.search(obs, LosingEvaluator(), rng=random.Random(seed), **kwargs)
    reduced = mcts.search(obs, LosingEvaluator(), fpu_reduction=0.2, rng=random.Random(seed), **kwargs)
    # fpu=0 では Q が負の訪問済みの手より未訪問の手が優先され, 合法手の全てを訪問する
    assert (absolute.visits > 0).sum() == min(len(absolute.moves), 100)
    assert (reduced.visits > 0).sum() < (absolute.visits > 0).sum()
    assert reduced.visits.sum() == absolute.visits.sum() == 100


def test_fpu_reduction_with_zero_is_parent_value():
    """fpu_reduction=0 では, 未訪問の手の Q は訪問済みの子の平均価値になる (一様な事前確率で全ての手を訪問しうる)"""
    state = random_position(3)
    obs = state.observe(state.side_to_move)
    result = mcts.search(obs, UniformEvaluator(), num_simulations=60, batch_size=4, fpu_reduction=0.0,
                         rng=random.Random(0))
    assert result.visits.sum() == 60


def test_az_move_with_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from az.model import TokenNet, save_checkpoint
    import agent_az
    path = tmp_path / "net.pt"
    torch.manual_seed(0)
    save_checkpoint(path, TokenNet(d_model=32, layers=1, heads=2))
    rng = random.Random(0)
    state = pybl.GameState(seed=1)
    while not state.is_terminal:
        obs = state.observe(state.side_to_move)
        move = agent_az.az_move(obs, checkpoint=str(path), num_simulations=20, batch_size=4,
                                fpu_reduction=0.2 if state.move_count % 2 else None, rng=rng)
        assert state.is_legal(move)
        state.play(move)


@pytest.mark.parametrize("device", ["cpu", "auto", "mps", "cuda"])
def test_az_agents_on_device(tmp_path, device):
    torch = pytest.importorskip("torch")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS が無い")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA が無い")
    from az.model import TokenNet, save_checkpoint
    import agent_az
    path = tmp_path / "net.pt"
    torch.manual_seed(0)
    save_checkpoint(path, TokenNet(d_model=32, layers=1, heads=2))
    rng = random.Random(0)
    state = random_position(2)
    obs = state.observe(state.side_to_move)
    assert state.is_legal(agent_az.az_move(obs, checkpoint=str(path), num_simulations=20, batch_size=4,
                                           device=device, rng=rng))
    assert state.is_legal(agent_az.az_policy_move(obs, checkpoint=str(path), device=device))


@pytest.mark.parametrize("seed", range(10))
def test_revealed_world_sampler(seed):
    state = random_position(seed, max_moves=60)
    me = state.side_to_move
    opp = pybl.to_opponent(me)
    sample = mcts.revealed_world_sampler(state, "hand")
    rng = random.Random(seed)
    decks = set()
    for _ in range(5):
        world = sample(rng)
        # 見える情報と合法手は同じで, 相手の手札は本当のもの
        assert world.observe(me) == state.observe(me)
        assert world.get_legal_moves().tolist() == state.get_legal_moves().tolist()
        assert int(world.get_hand(opp)) == int(state.get_hand(opp))
        assert world.deck_count == state.deck_count
        for i in range(pybl.NUM_FLAGS):
            assert world.get_flag_owner(i) == state.get_flag_owner(i)
            assert world.get_flag_first_completer(i) == state.get_flag_first_completer(i)
        # 山札の順番はランダム (引いたカードで区別する)
        if world.deck_count > 1:
            world.play(world.get_legal_moves()[0])
            decks.add(int(world.get_hand(me)))
    if state.deck_count > 1:
        assert len(decks) > 1

    exact = mcts.revealed_world_sampler(state, "all")(rng)
    assert exact.observe(opp) == state.observe(opp) and exact.observe(me) == state.observe(me)
    with pytest.raises(ValueError):
        mcts.revealed_world_sampler(state, "deck")


def test_search_with_revealed_world():
    state = random_position(4)
    obs = state.observe(state.side_to_move)
    result = mcts.search(obs, UniformEvaluator(), num_simulations=60, batch_size=4,
                         sample_world=mcts.revealed_world_sampler(state, "hand"), rng=random.Random(0))
    assert result.visits.sum() == 60


def test_az_oracle_move_via_match(tmp_path):
    torch = pytest.importorskip("torch")
    from az.model import TokenNet, save_checkpoint
    import match
    path = tmp_path / "net.pt"
    torch.manual_seed(0)
    save_checkpoint(path, TokenNet(d_model=32, layers=1, heads=2))
    agents = [match.load_agent(f"azo@checkpoint={path},num_simulations=16,batch_size=4,reveal={reveal}")
              for reveal in ("hand", "all")]
    rng = random.Random(0)
    state = pybl.GameState(seed=5)
    while not state.is_terminal:
        agent = agents[state.move_count % 2]
        move = agent.choose(state.observe(state.side_to_move), rng, state)
        assert state.is_legal(move)
        state.play(move)


class PeakedEvaluator(UniformEvaluator):
    """方策は1つの行動 (番号が最小の合法手を選びやすいよう, 行動の番号が小さいほど大きいロジット), 価値は 0"""

    def __call__(self, planes, scalars):
        logits, values = super().__call__(planes, scalars)
        return logits - np.arange(F.NUM_ACTIONS, dtype=np.float32) * 0.05, values


@pytest.mark.parametrize("seed", range(4))
def test_search_result_keeps_prior_without_noise(seed):
    """SearchResult.prior はディリクレノイズを混ぜる前のネットワークの事前確率 (代表の手ごとの合計)"""
    state = random_position(seed)
    obs = state.observe(state.side_to_move)
    result = mcts.search(obs, PeakedEvaluator(), num_simulations=30, batch_size=4, dirichlet_alpha=0.3,
                         dirichlet_epsilon=0.25, rng=random.Random(seed))
    legal = obs.get_legal_moves()
    logits = -legal.astype(np.float64) * 0.05
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    assert result.prior is not None and np.isclose(result.prior.sum(), 1.0)
    assert len(result.prior) == len(result.moves)
    # 事前確率が最大の代表の手は, 番号が最小の合法手を含む
    assert result.prior.max() >= probs.max() - 1e-9
    assert result.prior_agrees() == (int(result.moves[int(np.argmax(result.prior))]) == result.best_move())


def test_hand_sampler_matches_conditional_bernoulli():
    """HandSampler の分布は, 独立な二値の確率を「ちょうど k 枚」で条件付けた分布と一致する (全ての組を数えて比べる)"""
    import itertools
    cards = [3, 8, 15, 22, 41]
    probs = np.array([0.9, 0.5, 0.2, 0.6, 0.05])
    k = 2
    weight = {}
    for combo in itertools.combinations(range(len(cards)), k):
        w = 1.0
        for i in range(len(cards)):
            w *= probs[i] if i in combo else 1 - probs[i]
        weight[tuple(cards[i] for i in combo)] = w
    total = sum(weight.values())
    sampler = mcts.HandSampler(cards, probs, k)
    rng = random.Random(0)
    n = 40000
    counts = {}
    for _ in range(n):
        hand = sampler.sample(rng)
        assert len(hand) == k and len(set(hand)) == k and set(hand) <= set(cards)
        counts[tuple(hand)] = counts.get(tuple(hand), 0) + 1
    for combo, w in weight.items():
        expected = w / total
        assert abs(counts.get(combo, 0) / n - expected) < 4 * math.sqrt(expected * (1 - expected) / n) + 1e-3


def test_hand_sampler_edge_cases():
    rng = random.Random(0)
    assert mcts.HandSampler([1, 2, 3], [0.5, 0.5, 0.5], 0).sample(rng) == []
    assert sorted(mcts.HandSampler([1, 2, 3], [0.1, 0.1, 0.1], 3).sample(rng)) == [1, 2, 3]
    # 確率がほぼ 1 のカードと ほぼ 0 のカード: 確率の高いカードが選ばれる
    sampler = mcts.HandSampler(list(range(40)), [1.0 if c in (5, 17, 30) else 0.0 for c in range(40)], 3)
    for _ in range(50):
        assert sorted(sampler.sample(rng)) == [5, 17, 30]
    # 全て同じ確率なら一様に選ぶ
    sampler = mcts.HandSampler(list(range(10)), [0.3] * 10, 3)
    freq = np.zeros(10)
    for _ in range(20000):
        freq[sampler.sample(rng)] += 1
    assert np.allclose(freq / 20000, 0.3, atol=0.02)
    with pytest.raises(ValueError):
        mcts.HandSampler([1, 2], [0.5, 0.5], 3)


@pytest.mark.parametrize("seed", range(10))
def test_belief_world_sampler(seed):
    state = random_position(seed, max_moves=60)
    me = state.side_to_move
    opp = pybl.to_opponent(me)
    obs = state.observe(me)
    unseen = [int(c) for c in pybl.CardIterator(obs.unseen_cards)]
    k = obs.opponent_hand_count
    favored = unseen[:k]
    probs = np.zeros(F.NUM_CARDS)
    probs[unseen] = 0.0
    probs[favored] = 1.0
    sample = mcts.belief_world_sampler(obs, probs, random.Random(seed))
    rng = random.Random(seed)
    for _ in range(5):
        world = sample(rng)
        # 見える情報と合法手は同じで, 相手の手札は確率が 1 のカード
        assert world.observe(me) == obs
        assert world.get_legal_moves().tolist() == state.get_legal_moves().tolist()
        assert sorted(int(c) for c in pybl.CardIterator(world.get_hand(opp))) == sorted(favored)
        assert world.deck_count == state.deck_count
        for i in range(pybl.NUM_FLAGS):
            assert world.get_flag_owner(i) == state.get_flag_owner(i)
            assert world.get_flag_first_completer(i) == state.get_flag_first_completer(i)
    # 一様な確率なら, 相手の手札は見えないカードからランダムに選ばれる
    uniform = np.zeros(F.NUM_CARDS)
    uniform[unseen] = k / len(unseen)
    sample = mcts.belief_world_sampler(obs, uniform, random.Random(seed))
    hands = {int(sample(rng).get_hand(opp)) for _ in range(10)}
    if 0 < k < len(unseen):
        assert len(hands) > 1
    result = mcts.search(obs, UniformEvaluator(), num_simulations=40, batch_size=4, sample_world=sample,
                         rng=random.Random(seed))
    assert result.visits.sum() == 40


def test_az_belief_move_via_match(tmp_path):
    torch = pytest.importorskip("torch")
    from az.model import TokenNet, save_checkpoint
    from az.hand_predict import build_hand_model
    import match
    path = tmp_path / "net.pt"
    hand_path = tmp_path / "hand.pt"
    torch.manual_seed(0)
    save_checkpoint(path, TokenNet(d_model=32, layers=1, heads=2))
    hand = build_hand_model(None, 32, 1, 2)
    torch.save({"config": hand.config, "state_dict": hand.state_dict(), "init": None}, hand_path)
    agent = match.load_agent(f"azb@checkpoint={path},hand_checkpoint={hand_path},num_simulations=16,batch_size=4,"
                             f"fpu_reduction=0.2")
    rng = random.Random(0)
    state = pybl.GameState(seed=5)
    while not state.is_terminal:
        move = agent.choose(state.observe(state.side_to_move), rng, state)
        assert state.is_legal(move)
        state.play(move)


class CountingEvaluator(UniformEvaluator):
    """評価した局面の数を数える"""

    def __init__(self):
        super().__init__()
        self.positions = 0

    def __call__(self, planes, scalars):
        self.positions += len(planes)
        return super().__call__(planes, scalars)


@pytest.mark.parametrize("seed", range(6))
def test_policy_opponent_visit_counts_and_virtual_loss(seed, monkeypatch):
    state = random_position(seed)
    obs = state.observe(state.side_to_move)
    roots = []
    original = mcts.Node

    class RecordingNode(original):
        __slots__ = ()

        def __init__(self, move, player, parent):
            super().__init__(move, player, parent)
            if parent is None:
                roots.append(self)

    monkeypatch.setattr(mcts, "Node", RecordingNode)
    evaluator = CountingEvaluator()
    result = mcts.search(obs, evaluator, num_simulations=150, batch_size=8, opponent="policy",
                         rng=random.Random(seed))
    assert result.visits.sum() == 150
    for node in walk(roots[0]):
        if node is not roots[0]:
            assert node.visits >= 1 and abs(node.value_sum) <= node.visits + 1e-9
    assert max(evaluator.batch_sizes) <= 8
    # 木の中の相手の手番ごとに評価するので, 評価する局面はシミュレーションの回数より多くなりうる
    tree = CountingEvaluator()
    mcts.search(obs, tree, num_simulations=150, batch_size=8, rng=random.Random(seed))
    assert tree.positions <= 151 < evaluator.positions


def test_policy_opponent_samples_from_policy():
    """相手の手は, そのシミュレーションの局面の方策から抽選する (方策がほぼ決定的なら, その手だけが選ばれる)"""
    state = random_position(11, max_moves=20)
    obs = state.observe(state.side_to_move)
    me = obs.player

    class FavorPass(UniformEvaluator):
        """相手から見た局面では, 合法手のうち番号が最小の手のロジットを大きくする"""
        def __call__(self, planes, scalars):
            logits, values = super().__call__(planes, scalars)
            return logits - np.arange(F.NUM_ACTIONS, dtype=np.float32) * 50.0, values

    chosen = []
    original = mcts._descend

    def recording(sim, move):
        work = sim[0]
        if work.side_to_move != me and len(work.get_legal_moves()) > 1:
            chosen.append((move, int(work.get_legal_moves().min())))
        original(sim, move)

    mcts._descend = recording
    try:
        mcts.search(obs, FavorPass(), num_simulations=120, batch_size=4, opponent="policy", rng=random.Random(0))
    finally:
        mcts._descend = original
    assert chosen and all(move == smallest for move, smallest in chosen)


def test_policy_opponent_reproducible_and_finds_win():
    state = random_position(7)
    obs = state.observe(state.side_to_move)
    a = mcts.search(obs, UniformEvaluator(), num_simulations=80, opponent="policy", rng=random.Random(3))
    b = mcts.search(obs, UniformEvaluator(), num_simulations=80, opponent="policy", rng=random.Random(3))
    assert a.best_move() == b.best_move() and np.array_equal(a.visits, b.visits)
    for state, winning in find_winning_positions(3):
        obs = state.observe(state.side_to_move)
        result = mcts.search(obs, UniformEvaluator(), num_simulations=300, use_representatives=False,
                             opponent="policy", rng=random.Random(0))
        assert result.best_move() in winning
    with pytest.raises(ValueError):
        mcts.search(obs, UniformEvaluator(), num_simulations=10, opponent="best", rng=random.Random(0))


@pytest.mark.parametrize("world", ["hand", "all"])
@pytest.mark.parametrize("seed", range(4))
def test_pimc_search(seed, world):
    state = random_position(seed)
    obs = state.observe(state.side_to_move)
    evaluator = UniformEvaluator()
    result = mcts.pimc_search(obs, evaluator, num_worlds=5, world=world, num_simulations=103, batch_size=4,
                              rng=random.Random(seed))
    assert result.visits.sum() == 103
    assert result.policy.sum() == pytest.approx(1.0, abs=1e-5)
    # 全ての木の要求をまとめて評価する (1 本の木のバッチは batch_size / 木の数. ルートの評価は木の数だけまとまる)
    assert max(evaluator.batch_sizes) <= 5
    single = mcts.search(obs, UniformEvaluator(), num_simulations=10, rng=random.Random(0))
    assert result.moves == single.moves
    again = mcts.pimc_search(obs, UniformEvaluator(), num_worlds=5, world=world, num_simulations=103, batch_size=4,
                             rng=random.Random(seed))
    assert np.array_equal(again.visits, result.visits)
    # 木の数はシミュレーションの回数を超えない
    few = mcts.pimc_search(obs, UniformEvaluator(), num_worlds=8, num_simulations=3, rng=random.Random(seed))
    assert few.visits.sum() == 3


def test_pimc_merges_trees():
    """PIMC の訪問回数と平均価値は, 各木の結果の合計 (平均価値は訪問回数で重み付けした平均) と一致する"""
    state = random_position(5)
    obs = state.observe(state.side_to_move)
    original = mcts.search_steps
    results = []

    def recording(*args, **kwargs):
        result = yield from original(*args, **kwargs)
        results.append(result)
        return result

    mcts.search_steps = recording
    try:
        merged = mcts.pimc_search(obs, UniformEvaluator(), num_worlds=4, num_simulations=80, rng=random.Random(1))
    finally:
        mcts.search_steps = original
    assert len(results) == 4
    visits = sum(r.visits for r in results)
    assert np.array_equal(merged.visits, visits)
    weighted = sum(r.visits * r.q_values for r in results)
    assert np.allclose(merged.q_values, np.where(visits > 0, weighted / np.maximum(visits, 1), 0.0))
    for state, winning in find_winning_positions(3):
        obs = state.observe(state.side_to_move)
        result = mcts.pimc_search(obs, UniformEvaluator(), num_worlds=4, num_simulations=300,
                                  use_representatives=False, rng=random.Random(0))
        assert result.best_move() in winning
    with pytest.raises(ValueError):
        next(mcts.pimc_search_steps(obs, world="deck"))


def test_az_move_with_policy_opponent_and_pimc(tmp_path):
    torch = pytest.importorskip("torch")
    from az.model import TokenNet, save_checkpoint
    import match
    path = tmp_path / "net.pt"
    torch.manual_seed(0)
    save_checkpoint(path, TokenNet(d_model=32, layers=1, heads=2))
    agents = [match.load_agent(f"az@checkpoint={path},num_simulations=16,batch_size=4,opponent=policy"),
              match.load_agent(f"az@checkpoint={path},num_simulations=16,batch_size=4,num_worlds=4,world=all")]
    rng = random.Random(0)
    state = pybl.GameState(seed=5)
    while not state.is_terminal:
        agent = agents[state.move_count % 2]
        move = agent.choose(state.observe(state.side_to_move), rng, state)
        assert state.is_legal(move)
        state.play(move)


def _small_token_net(torch):
    from az.model import TokenNet
    torch.manual_seed(0)
    return TokenNet(d_model=32, layers=2, heads=2)


def test_network_evaluator_precision_on_cpu(monkeypatch):
    torch = pytest.importorskip("torch")
    model = _small_token_net(torch)
    monkeypatch.setenv("BL_PRECISION", "autocast")      # cuda 以外では環境変数を使わない
    assert mcts.NetworkEvaluator(model, "cpu").precision == "fp32"
    with pytest.raises(ValueError):
        mcts.NetworkEvaluator(model, "cpu", precision="bf16")
    state = random_position(3)
    planes, scalars = F.encode(state.observe(state.side_to_move))
    logits, values = mcts.NetworkEvaluator(model, "cpu")(planes[None], scalars[None])
    assert logits.shape == (1, F.NUM_ACTIONS) and values.shape == (1,)
    assert logits.dtype == np.float32 and values.dtype == np.float32


def test_network_evaluator_fp16_on_cuda(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA が無い")
    from az.bench_infer import masked_probs, random_positions, uses_fast_path
    model = _small_token_net(torch).to("cuda")
    planes, scalars, masks = random_positions(64)
    monkeypatch.delenv("BL_PRECISION", raising=False)
    fp16 = mcts.NetworkEvaluator(model, "cuda")
    assert fp16.precision == "fp16"
    monkeypatch.setenv("BL_PRECISION", "autocast")
    autocast = mcts.NetworkEvaluator(model, "cuda")
    assert autocast.precision == "autocast"
    fp32 = mcts.NetworkEvaluator(model, "cuda", precision="fp32")
    # fp16 は複製を半精度にするので, 元のネットワーク (azp などと共有) は fp32 のまま
    assert all(p.dtype == torch.float32 for p in model.parameters())
    ref_logits, ref_values = fp32(planes, scalars)
    for evaluator in (fp16, autocast):
        logits, values = evaluator(planes, scalars)
        assert logits.dtype == np.float32
        assert np.abs(values - ref_values).max() < 0.02
        assert np.abs(masked_probs(logits, masks) - masked_probs(ref_logits, masks)).max() < 0.02
    assert uses_fast_path(fp16, planes, scalars)
    assert not uses_fast_path(autocast, planes, scalars)


def test_bench_infer_compare_on_cpu(tmp_path):
    torch = pytest.importorskip("torch")
    from az import bench_infer
    planes, scalars, masks = bench_infer.random_positions(12, seed=1)
    assert planes.shape == (12, F.NUM_PLANES, *F.PLANE_SHAPE) and planes.dtype == np.uint8
    assert masks.shape == (12, F.NUM_ACTIONS) and (masks.sum(1) > 1).all()
    np.savez_compressed(tmp_path / "part_0000.npz", planes=planes, scalars=scalars, masks=masks)
    loaded = bench_infer.data_positions(tmp_path, 8)
    assert all(len(x) == 8 for x in loaded) and (loaded[0] == planes[:8]).all()
    rows = bench_infer.compare(_small_token_net(torch), "cpu", planes, scalars, masks, [4, 8], ["fp32"], repeats=2)
    assert [(row["precision"], row["batch"]) for row in rows] == [("fp32", 4), ("fp32", 8)]
    assert rows[0]["value_max"] == 0.0 and rows[0]["argmax_agree"] == 1.0
