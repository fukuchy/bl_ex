"""oracle guiding (az14) のテスト: 公開カードの入力, 公開カードを固定した探索, 自己対戦の記録, 学習, スケジュール"""
import math
import random

import numpy as np
import pytest

import pybl
from az import features as F
from az import mcts


def random_position(seed: int, max_moves: int = 30) -> pybl.GameState:
    rng = random.Random(seed)
    state = pybl.GameState(seed=seed)
    for _ in range(rng.randrange(max_moves)):
        moves = state.get_legal_moves()
        if state.is_terminal or len(moves) == 0:
            break
        state.play(moves[rng.randrange(len(moves))])
    return state


def all_unseen(state, player) -> int:
    return int(state.get_unseen_cards(player))


# ---------------------------------------------------------------------------
# 入力
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(10))
def test_oracle_codes(seed):
    state = random_position(seed)
    player = state.side_to_move
    opp = pybl.to_opponent(player)
    rng = random.Random(seed)
    revealed = F.random_revealed(0.5, rng)
    codes = F.oracle_codes(state, player, revealed)
    assert codes.shape == (F.NUM_CARDS,) and codes.dtype == np.int8
    hand, deck = int(state.get_hand(opp)), state.get_deck().tolist()
    for card in range(F.NUM_CARDS):
        if not revealed >> card & 1 or not all_unseen(state, player) >> card & 1:
            assert codes[card] == 0             # 公開されていない, または見えているカード
        elif hand >> card & 1:
            assert codes[card] == F.ORACLE_HAND
        else:
            assert codes[card] == F.ORACLE_DECK + deck.index(card)
    assert not F.oracle_codes(state, player, 0).any()


def test_oracle_planes():
    codes = np.zeros(F.NUM_CARDS, dtype=np.int8)
    codes[3], codes[10], codes[20] = F.ORACLE_HAND, F.ORACLE_DECK + 0, F.ORACLE_DECK + 5
    planes = F.oracle_planes(codes).reshape(F.NUM_ORACLE_PLANES, F.NUM_CARDS)
    assert planes[0].tolist() == [1.0 if c == 3 else 0.0 for c in range(F.NUM_CARDS)]
    assert np.flatnonzero(planes[1]).tolist() == [10, 20]
    assert planes[2, 10] == 1.0 and planes[2, 20] == pytest.approx(1 - 5 / 46) and planes[2, 3] == 0
    assert np.flatnonzero(planes[3]).tolist() == [10]          # 上から 0 枚目は手番のプレイヤーが引く
    p, s = F.encode(random_position(1).observe())
    p2, s2 = F.add_oracle(p, s, codes, 0.25)
    assert p2.shape == (F.NUM_PLANES + F.NUM_ORACLE_PLANES, *F.PLANE_SHAPE) and s2.shape == (F.NUM_SCALARS + 1,)
    assert np.array_equal(p2[:F.NUM_PLANES], p) and s2[F.SCALAR_VISIBLE] == 0.25
    p3, s3 = F.pad_oracle(p[None], s[None])
    p4, s4 = F.add_oracle(p, s, None, 0.0)
    assert np.array_equal(p3[0], p4) and np.array_equal(s3[0], s4)


@pytest.mark.parametrize("seed", range(20))
def test_encode_oracle_matches_add_oracle(seed):
    state = random_position(seed, max_moves=60)
    for player in (pybl.FIRST, pybl.SECOND):
        for visible in (0.0, 0.3, 1.0):
            revealed = F.random_revealed(visible, random.Random(seed))
            p, s = F.encode(state.observe(player))
            slow = F.add_oracle(p, s, F.oracle_codes(state, player, revealed), visible)
            # Cython 版 (あれば) と Python 版のどちらも同じ値
            for fast in (F.encode_oracle(state, player, revealed, visible, p, s),
                         F._encode_oracle_py(state, player, revealed, visible, p, s)):
                assert np.array_equal(fast[0], slow[0]) and np.array_equal(fast[1], slow[1])
                assert fast[0].dtype == np.float32 and fast[1].dtype == np.float32


@pytest.mark.parametrize("seed", range(5))
def test_symmetry_with_oracle(seed):
    """対称変換は, 公開カードの面にはカードの並べ替えとして効く (符号を並べ替えてから面を作るのと同じ)"""
    state = random_position(seed)
    player = state.side_to_move
    codes = F.oracle_codes(state, player, F.random_revealed(0.6, random.Random(seed)))
    p, s = F.encode(state.observe(player))
    full_p, full_s = F.add_oracle(p, s, codes, 0.6)
    sym = F.random_symmetry(random.Random(seed + 100))
    expect_p, expect_s = F.add_oracle(sym.planes(p), sym.scalars(s), sym.cards(codes), 0.6)
    assert np.array_equal(sym.planes(full_p), expect_p) and np.array_equal(sym.scalars(full_s), expect_s)


def test_random_revealed():
    assert F.random_revealed(0.0, random.Random(0)) == 0
    assert F.random_revealed(1.0, random.Random(0)) == int(pybl.ALL_CARDS)
    counts = [bin(F.random_revealed(0.3, random.Random(s))).count("1") for s in range(200)]
    assert abs(np.mean(counts) - 18) < 1.5


# ---------------------------------------------------------------------------
# 探索
# ---------------------------------------------------------------------------

class RecordingEvaluator:
    """一様な方策と価値 0 を返し, 渡された入力を記録する"""

    def __init__(self):
        self.planes, self.scalars = [], []

    def __call__(self, planes, scalars):
        self.planes.append(planes)
        self.scalars.append(scalars)
        return np.zeros((len(planes), F.NUM_ACTIONS), dtype=np.float32), np.zeros(len(planes), dtype=np.float32)


@pytest.mark.parametrize("seed", range(5))
def test_search_keeps_revealed_cards(seed):
    """探索の入力には公開カードの面が付き, 公開カードは配り直しで動かない"""
    state = random_position(seed)
    me = state.side_to_move
    revealed = F.random_revealed(0.5, random.Random(seed))
    reveal = mcts.Reveal(state, revealed, 0.5)
    evaluator = RecordingEvaluator()
    result = mcts.search(state.observe(me), evaluator, num_simulations=40, batch_size=4,
                         rng=random.Random(seed), reveal=reveal)
    assert result.visits.sum() > 0
    planes = np.concatenate(evaluator.planes)
    scalars = np.concatenate(evaluator.scalars)
    assert planes.shape[1:] == (F.NUM_PLANES + F.NUM_ORACLE_PLANES, *F.PLANE_SHAPE)
    assert np.all(scalars[:, F.SCALAR_VISIBLE] == 0.5)
    # ルートの入力: 本当の局面の公開カード
    root_codes = F.oracle_codes(state, me, revealed)
    assert np.array_equal(planes[0, F.NUM_PLANES:], F.oracle_planes(root_codes))

    # 配り直した局面: 公開カードの場所は本当の局面と同じで, 公開されていないカードは変わることがある
    rng = random.Random(seed)
    opp = pybl.to_opponent(me)
    deck = state.get_deck().tolist()
    changed = False
    for s in range(20):
        world = state.copy()
        world.determinize(me, seed=rng.getrandbits(64), fixed=revealed)
        assert np.array_equal(F.oracle_codes(world, me, revealed), root_codes)
        changed |= world.get_deck().tolist() != deck or world.get_hand(opp) != state.get_hand(opp)
    if bin(all_unseen(state, me) & ~revealed).count("1") >= 2:
        assert changed


def test_search_with_everything_revealed_uses_true_state():
    """全て公開なら, 全てのシミュレーションが本当の局面から始まる (完全情報の探索)"""
    state = random_position(3)
    me = state.side_to_move
    seen = []
    original = mcts.Reveal.encode

    def encode(self, world, player, planes, scalars):
        seen.append(world.get_deck().tolist())
        return original(self, world, player, planes, scalars)
    reveal = mcts.Reveal(state, int(pybl.ALL_CARDS), 1.0)
    mcts.Reveal.encode = encode
    try:
        mcts.search(state.observe(me), RecordingEvaluator(), num_simulations=30, batch_size=4,
                    rng=random.Random(0), reveal=reveal)
    finally:
        mcts.Reveal.encode = original
    assert seen
    deck = state.get_deck().tolist()
    for d in seen:          # 葉の局面は本当の局面から何手か進んだもの: 山札は本当の山札の後ろの部分
        assert d == deck[len(deck) - len(d):]


def test_equivalence_classes_with_revealed_cards():
    """公開カードの場所が色ごとに違えば, その色どうしの手は同等でなくなる"""
    state = pybl.GameState(seed=0)
    me = state.side_to_move
    obs = state.observe(me)
    base = mcts._equivalence_classes(obs, True)
    assert len(base) < len(obs.get_legal_moves())     # 最初の局面は左右対称なので代表にまとまる
    codes = F.oracle_codes(state, me, int(pybl.ALL_CARDS))
    revealed = mcts._equivalence_classes(obs, True, codes)
    colors = {int(pybl.card_color(pybl.move_card(m))) for m in revealed if m != pybl.PASS_MOVE}
    hand_colors = {int(pybl.card_color(c)) for c in pybl.CardIterator(obs.hand)}
    assert colors == hand_colors        # 全て公開すると, 色の入れ替えで同じになる色は (ほぼ確実に) 無い
    assert sum(len(v) for v in revealed.values()) == len(obs.get_legal_moves())
    assert mcts._equivalence_classes(obs, True, np.zeros(F.NUM_CARDS, dtype=np.int8)) == base


# ---------------------------------------------------------------------------
# スケジュール
# ---------------------------------------------------------------------------

def test_oracle_visible_schedule():
    from az.loop import oracle_visible
    assert oracle_visible("log", 1, 50) == 1.0
    assert oracle_visible("log", 10, 50) == pytest.approx(1 - math.log(10) / math.log(50))
    assert oracle_visible("log", 50, 50) == 0.0 and oracle_visible("log", 60, 50) == 0.0
    assert oracle_visible("log-late", 1, 50) == 1.0
    assert oracle_visible("log-late", 49, 50) == pytest.approx(math.log(2) / math.log(50))
    assert oracle_visible("linear", 1, 50) == 1.0 and oracle_visible("linear", 25, 50) == pytest.approx(25 / 49)
    assert oracle_visible("off", 1, 50) == 0.0
    for schedule in ("log", "log-late", "linear"):
        values = [oracle_visible(schedule, g, 50) for g in range(1, 52)]
        assert all(a >= b for a, b in zip(values, values[1:]))
    with pytest.raises(ValueError):
        oracle_visible("cosine", 1, 50)


# ---------------------------------------------------------------------------
# ネットワーク・自己対戦・学習 (torch が必要)
# ---------------------------------------------------------------------------

def _random_inputs(n, seed=0):
    from az.bench_infer import random_positions
    planes, scalars, _ = random_positions(n, seed=seed)
    rng = np.random.default_rng(seed)
    codes = (rng.integers(0, 48, size=(n, F.NUM_CARDS)) * (rng.random((n, F.NUM_CARDS)) < 0.3)).astype(np.int8)
    visible = rng.random(n).astype(np.float32)
    return planes, scalars, codes, visible


def test_oracle_inputs_match_numpy():
    torch = pytest.importorskip("torch")
    from az.model import oracle_inputs
    _, _, codes, visible = _random_inputs(20)
    planes, scalars = oracle_inputs(torch.as_tensor(codes), torch.as_tensor(visible))
    assert np.allclose(planes.numpy(), F.oracle_planes(codes))
    assert np.allclose(scalars.numpy()[:, 0], visible)


def test_with_oracle_keeps_outputs():
    """oracle の入力を足した直後は, 公開カードの入力によらず元のネットワークと同じ出力になる"""
    torch = pytest.importorskip("torch")
    from az.model import TokenNet, with_oracle, oracle_inputs
    torch.manual_seed(0)
    model = TokenNet(d_model=32, layers=2, heads=2).eval()
    oracle = with_oracle(model)
    assert oracle.config["oracle"] and with_oracle(oracle) is oracle
    planes, scalars, codes, visible = _random_inputs(16)
    p, s = torch.as_tensor(planes).float(), torch.as_tensor(scalars)
    extra_p, extra_s = oracle_inputs(torch.as_tensor(codes), torch.as_tensor(visible))
    with torch.no_grad():
        ref = model(p, s)
        narrow = oracle(p, s)                                                   # 20 面 → 0 を足す
        full = oracle(torch.cat([p, extra_p], 1), torch.cat([s, extra_s], 1))
    for out in (narrow, full):
        assert torch.allclose(out[0], ref[0], atol=1e-5) and torch.allclose(out[1], ref[1], atol=1e-6)


def test_network_evaluator_pads_and_checks():
    torch = pytest.importorskip("torch")
    from az.model import TokenNet, with_oracle
    torch.manual_seed(0)
    model = TokenNet(d_model=32, layers=1, heads=2)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.2)
    oracle = with_oracle(model)
    planes, scalars, _, _ = _random_inputs(8)
    a = mcts.NetworkEvaluator(oracle, "cpu")(planes, scalars)
    b = mcts.NetworkEvaluator(oracle, "cpu")(*F.pad_oracle(planes.astype(np.float32), scalars))
    assert np.allclose(a[0], b[0], atol=1e-5) and np.allclose(a[1], b[1], atol=1e-6)
    with pytest.raises(ValueError):
        mcts.NetworkEvaluator(model, "cpu")(*F.pad_oracle(planes.astype(np.float32), scalars))


def test_augmenter_with_oracle_planes():
    """学習の対称変換は, 公開カードの面を符号の並べ替えと同じように変換する"""
    torch = pytest.importorskip("torch")
    from az.model import SymmetryAugmenter, oracle_inputs
    planes, scalars, codes, visible = _random_inputs(32, seed=1)
    extra_p, extra_s = oracle_inputs(torch.as_tensor(codes), torch.as_tensor(visible))
    p = torch.cat([torch.as_tensor(planes).float(), extra_p], 1)
    s = torch.cat([torch.as_tensor(scalars), extra_s], 1)
    policy = torch.zeros(32, F.NUM_ACTIONS)
    mask = torch.ones(32, F.NUM_ACTIONS, dtype=torch.bool)
    augmenter = SymmetryAugmenter("cpu")
    gen = torch.Generator().manual_seed(3)
    out_p, out_s, _, _, out_codes = augmenter(p, s, policy, mask, generator=gen, cards=torch.as_tensor(codes))
    expect_p, expect_s = oracle_inputs(out_codes, torch.as_tensor(visible))
    assert torch.equal(out_p[:, F.NUM_PLANES:], expect_p) and torch.equal(out_s[:, F.NUM_SCALARS:], expect_s)
    # 元の面は oracle の面が無いときと同じ変換
    gen = torch.Generator().manual_seed(3)
    base_p, base_s, _, _ = augmenter(torch.as_tensor(planes).float(), torch.as_tensor(scalars), policy, mask,
                                     generator=gen)
    assert torch.equal(out_p[:, :F.NUM_PLANES], base_p) and torch.equal(out_s[:, :F.NUM_SCALARS], base_s)


@pytest.fixture(scope="module")
def oracle_checkpoint(tmp_path_factory):
    torch = pytest.importorskip("torch")
    from az.model import TokenNet, save_checkpoint, with_oracle
    path = tmp_path_factory.mktemp("oracle") / "net.pt"
    torch.manual_seed(0)
    save_checkpoint(path, with_oracle(TokenNet(d_model=32, layers=1, heads=2)))
    return str(path)


def _config(visible):
    from az import selfplay
    return {**selfplay.DEFAULT_CONFIG, "num_simulations": 16, "batch_size": 4, "temperature_moves": 4,
            "oracle_visible": visible}


def _selfplay(seed, config, evaluator=None):
    """自己対戦を1局行う (evaluator を省略すると, 一様な方策と価値 0 を返す偽物の評価器を使う)"""
    from az import selfplay
    return selfplay.play_selfplay_game((seed, None, seed, config), evaluator or RecordingEvaluator())


@pytest.mark.parametrize("visible", [0.0, 0.5, 1.0])
def test_selfplay_records_oracle(visible):
    evaluator = RecordingEvaluator()
    record = _selfplay(7, _config(visible), evaluator)
    n = len(record["values"])
    assert record["oracle"].shape == (n, F.NUM_CARDS) and record["oracle"].dtype == np.int8
    assert np.all(record["visible"] == visible)
    assert record["planes"].shape == (n, F.NUM_PLANES, *F.PLANE_SHAPE)       # 記録する planes は 20 面のまま
    widths = {p.shape[1] for p in evaluator.planes}
    assert widths == ({F.NUM_PLANES} if visible == 0 else {F.NUM_PLANES + F.NUM_ORACLE_PLANES})
    revealed = (record["oracle"] != 0).sum(1)
    if visible == 0.0:
        assert revealed.sum() == 0
    else:
        # 公開カードは見えないカード (相手の手札 + 山札) の中にある. 全て公開なら見えないカードの全て
        unseen = record["planes"][:, F.PLANE_UNSEEN].reshape(n, F.NUM_CARDS).astype(bool)
        assert np.all(unseen[record["oracle"] != 0])
        hand = record["oracle"] == F.ORACLE_HAND
        assert np.array_equal(hand, hand & record["opp_hand"])
        if visible == 1.0:
            assert np.array_equal(revealed, unseen.sum(1))
            assert np.array_equal(hand, record["opp_hand"])


def test_selfplay_without_oracle_is_unchanged():
    """oracle_visible = 0 の自己対戦は, 今までの設定と同じ局になる"""
    a = _selfplay(5, _config(0.0))
    config = _config(0.0)
    del config["oracle_visible"]
    b = _selfplay(5, config)
    assert np.array_equal(a["planes"], b["planes"]) and np.array_equal(a["values"], b["values"])


def test_selfplay_with_oracle_network(oracle_checkpoint):
    """oracle=True のネットワークで, 公開ありと公開なしの自己対戦ができる"""
    from az import selfplay
    for visible in (0.0, 0.6):
        record = selfplay.play_selfplay_game((0, oracle_checkpoint, 3, _config(visible)))
        assert len(record["values"]) > 0


def test_fit_with_oracle(oracle_checkpoint, tmp_path):
    torch = pytest.importorskip("torch")
    from az import selfplay
    from az.model import TokenNet, load_checkpoint
    from az.train import concat, fit
    records = [selfplay.play_selfplay_game((i, oracle_checkpoint, i, _config(0.7))) for i in range(3)]
    data = concat(records)
    model, _ = load_checkpoint(oracle_checkpoint)
    out = tmp_path / "trained.pt"
    result = fit(model, data, out=out, epochs=2, batch_size=32, lr=1e-3, device="cpu", val_ratio=0.34)
    assert math.isfinite(result["train_loss"])
    trained, _ = load_checkpoint(out)
    assert trained.config.get("oracle")
    # 学習で公開カードの入力の重みが 0 から動く
    assert trained.card_embed.weight[:, F.NUM_PLANES:F.NUM_PLANES + F.NUM_ORACLE_PLANES].abs().sum() > 0
    # 公開カードの記録が無いデータ (今までのデータ) でも学習できる
    plain = {k: v for k, v in data.items() if k not in ("oracle", "visible")}
    fit(model, plain, out=None, epochs=1, batch_size=32, device="cpu")
    # oracle の無いネットワークは今までどおり (記録の oracle は使わない)
    fit(TokenNet(d_model=32, layers=1, heads=2), data, out=None, epochs=1, batch_size=32, device="cpu")
