"""az/hand_predict.py (相手の手札の推測の測定) のテスト"""
import random

import numpy as np
import pytest

import pybl
from az import features as F
from az import hand_predict as H


def _bits(cards) -> np.ndarray:
    v = np.zeros(F.NUM_CARDS, dtype=bool)
    v[[int(c) for c in pybl.CardIterator(cards)]] = True
    return v


def random_records(num_games: int, seed: int = 0) -> tuple:
    """ランダムな手の対局を, 自己対戦と同じ形式 (選択の余地が無い局面は記録しない) で記録する.
    返り値: (planes, scalars, games, 各局面での本当の相手の手札 (N, 60))"""
    rng = random.Random(seed)
    planes, scalars, games, truth = [], [], [], []
    for g in range(num_games):
        state = pybl.GameState(seed=rng.getrandbits(64))
        while not state.is_terminal:
            player = state.side_to_move
            obs = state.observe(player)
            legal = obs.get_legal_moves().tolist()
            if len(legal) > 1:
                p, s = F.encode(obs)
                planes.append(p.astype(np.uint8))
                scalars.append(s)
                games.append(g)
                truth.append(_bits(state.get_hand(pybl.to_opponent(player))))
            state.play(rng.choice(legal))
    return np.array(planes), np.array(scalars), np.array(games), np.array(truth)


@pytest.fixture(scope="module")
def records():
    return random_records(60)


def test_labels_match_true_opponent_hand(records):
    planes, scalars, games, truth = records
    labels, valid = H.opponent_hand_labels(planes, scalars, games)
    assert valid.mean() > 0.9                       # 局の最後の記録などを除いて, ほとんどの局面で復元できる
    assert (labels[valid] == truth[valid]).all()
    assert not labels[~valid].any()
    last = np.r_[games[1:] != games[:-1], True]
    assert not valid[last].any()                    # 局の最後の記録には正解が無い


def test_labels_are_rejected_when_opponent_placed_a_card(records):
    planes, scalars, games, _ = records
    labels, valid = H.opponent_hand_labels(planes, scalars, games)
    i = int(np.flatnonzero(valid)[0])
    broken = planes.copy()
    # 次の記録で, 相手自身の陣地にカードが1枚増えたことにする (相手がカードを置いた → 手札は変わりうる)
    card = int(np.flatnonzero(broken[i + 1, F.PLANE_HAND].reshape(-1))[0])
    broken[i + 1, F.PLANE_MY_FLAG].reshape(-1)[card] = 1
    _, valid2 = H.opponent_hand_labels(broken, scalars, games)
    assert not valid2[i]
    # 局をまたぐ記録は使わない
    games2 = games.copy()
    games2[i + 1:] += 1000
    _, valid3 = H.opponent_hand_labels(planes, scalars, games2)
    assert not valid3[i]


def test_labels_follow_symmetry(records):
    """色の入れ替えと左右反転をした棋譜から復元した正解は, 正解を同じように変換したものと一致する (学習データの拡張の前提)"""
    planes, scalars, games, _ = records
    labels, valid = H.opponent_hand_labels(planes, scalars, games)
    sym = F.Symmetry((3, 1, 5, 0, 2, 4), mirror=True)
    labels2, valid2 = H.opponent_hand_labels(sym.planes(planes), sym.scalars(scalars), games)
    assert (valid2 == valid).all()
    assert (labels2 == labels[:, sym._card_inv]).all()


def test_uniform_prediction_metrics(records):
    planes, scalars, games, truth = records
    k, u, unseen = H.hand_counts(planes, scalars)
    assert (k == truth.sum(axis=1)).all()
    assert (truth <= unseen).all()                  # 相手の手札は見えないカードに含まれる
    keep = H.informative(k, u)
    k, u, unseen, truth = k[keep], u[keep], unseen[keep], truth[keep]
    deck = np.rint(scalars[keep, F.SCALAR_DECK] * 46).astype(int)
    uniform = H.uniform_probs(k, u, unseen)
    assert np.allclose(uniform.sum(axis=1), k)

    base = H.position_metrics(uniform, truth, unseen, k)
    rows = H.report(base, base, k, u, deck)
    total = rows[0][1]
    assert total["gain_bits"] == pytest.approx(0.0)
    assert total["ce_card"] == pytest.approx(total["ce_card_uniform"])
    assert sum(r["positions"] for _, r in rows[1:]) == total["positions"]
    # 一様な予測の交差エントロピーは, 1 枚あたり 2 値のエントロピー H(k/u) と一致する
    p = k / u
    entropy = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    assert total["ce_card"] == pytest.approx((entropy * u).sum() / u.sum())

    # 本当の手札を確率 1 で当てると, 情報量の増分は一様な予測の交差エントロピーの合計になり, 適中率は 100%
    perfect = H.position_metrics(truth.astype(float), truth, unseen, k)
    best = H.summarize(perfect, base, k, u, deck)
    assert best["hit_rate"] == pytest.approx(1.0)
    assert best["gain_bits"] == pytest.approx(base["ce"].mean(), rel=1e-3)
    assert 0 < best["hit_rate_uniform"] < 1
    assert "全体" in H.format_report(rows)


def test_train_and_evaluate_runs(records, tmp_path):
    pytest.importorskip("torch")
    planes, scalars, games, _ = records
    labels, valid = H.opponent_hand_labels(planes, scalars, games)
    k, u, unseen = H.hand_counts(planes, scalars)
    keep = valid & H.informative(k, u)
    data = {"planes": planes[keep], "scalars": scalars[keep], "labels": labels[keep], "k": k[keep], "u": u[keep],
            "unseen": unseen[keep], "deck": np.rint(scalars[keep, F.SCALAR_DECK] * 46).astype(int)}
    logs = []
    rows = H.train_and_evaluate(data, data, d_model=32, layers=1, heads=2, epochs=1, batch_size=64, device="cpu",
                                out=tmp_path / "hand.pt", log=logs.append)
    assert rows[0][1]["positions"] == int(keep.sum())
    assert (tmp_path / "hand.pt").exists()
    # 学習前は一様な予測と同じ (追加した層を 0 で初期化している)
    before = logs[1].splitlines()[1].split()
    assert float(before[2]) == pytest.approx(float(before[3]), abs=1e-4)


def test_load_and_predict_hand(records, tmp_path):
    torch = pytest.importorskip("torch")
    path = tmp_path / "hand.pt"
    torch.manual_seed(0)
    model = H.build_hand_model(None, 32, 1, 2)
    with torch.no_grad():
        model.head.bias.fill_(0.7)          # 一様な予測からずらす
    torch.save({"config": model.config, "state_dict": model.state_dict(), "init": None}, path)
    loaded = H.load_hand_model(path)
    rng = random.Random(1)
    state = pybl.GameState(seed=3)
    checked = 0
    while not state.is_terminal:
        obs = state.observe(state.side_to_move)
        probs = H.predict_hand(loaded, obs)
        unseen = _bits(obs.unseen_cards)
        assert probs.shape == (F.NUM_CARDS,)
        assert (probs[~unseen] == 0).all() and (probs >= 0).all() and (probs <= 1).all()
        k, u = obs.opponent_hand_count, int(unseen.sum())
        if 0 < k < u:
            # 一様な確率のロジットに 0.7 を足したもの
            p = k / u
            expected = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + 0.7)))
            assert np.allclose(probs[unseen], expected, atol=1e-5)
            checked += 1
        state.play(rng.choice(state.get_legal_moves().tolist()))
    assert checked > 5


def records_with_ages(num_games: int, seed: int = 0) -> tuple:
    """random_records と同じ記録と, 各局面で盤面の各カードが何手前に置かれたかの本当の値 (N, 60)"""
    rng = random.Random(seed)
    planes, games, ages = [], [], []
    for g in range(num_games):
        state = pybl.GameState(seed=rng.getrandbits(64))
        order = []                                  # 置かれた順のカード
        while not state.is_terminal:
            player = state.side_to_move
            obs = state.observe(player)
            legal = obs.get_legal_moves().tolist()
            if len(legal) > 1:
                p, _ = F.encode(obs)
                planes.append(p.astype(np.uint8))
                games.append(g)
                a = np.full(F.NUM_CARDS, H.NOT_PLACED, dtype=np.int32)
                for i, card in enumerate(order):
                    a[card] = len(order) - 1 - i
                ages.append(a)
            move = rng.choice(legal)
            if move != pybl.PASS_MOVE:
                order.append(int(pybl.move_card(move)))
            state.play(move)
    return np.array(planes), np.array(games), np.array(ages)


def test_placement_ages_match_true_order():
    planes, games, truth = records_with_ages(40)
    ages = H.placement_ages(planes, games).astype(np.int32)
    assert ((ages == H.NOT_PLACED) == (truth == H.NOT_PLACED)).all()
    on = truth != H.NOT_PLACED
    # 選択の余地が無い局面は記録されないので, 2 枚が同時に現れたときだけ 1 手ずれる
    assert (ages[on] == truth[on]).mean() > 0.97
    assert ((truth[on] - ages[on]) >= 0).all() and ((truth[on] - ages[on]) <= 1).all()
    # 直前に置かれたカードは何手前 0 で, 1 局面に 1 枚以上ある (初手の局面を除く)
    assert ((ages == 0).sum(axis=1) >= 1)[on.any(axis=1)].all()


def test_placement_ages_follow_symmetry(records):
    planes, _, games, _ = records
    ages = H.placement_ages(planes, games)
    sym = F.Symmetry((3, 1, 5, 0, 2, 4), mirror=True)
    assert (H.placement_ages(sym.planes(planes), games) == ages[:, sym._card_inv]).all()


def test_train_with_history_runs(records, tmp_path):
    torch = pytest.importorskip("torch")
    planes, scalars, games, _ = records
    labels, valid = H.opponent_hand_labels(planes, scalars, games)
    k, u, unseen = H.hand_counts(planes, scalars)
    keep = valid & H.informative(k, u)
    data = {"planes": planes[keep], "scalars": scalars[keep], "labels": labels[keep], "k": k[keep], "u": u[keep],
            "unseen": unseen[keep], "ages": H.placement_ages(planes, games)[keep],
            "deck": np.rint(scalars[keep, F.SCALAR_DECK] * 46).astype(int)}
    logs = []
    path = tmp_path / "hand.pt"
    H.train_and_evaluate(data, data, d_model=32, layers=1, heads=2, epochs=1, batch_size=64, history=True,
                         device="cpu", out=path, log=logs.append)
    before = logs[1].splitlines()[1].split()
    assert float(before[2]) == pytest.approx(float(before[3]), abs=1e-4)
    model = H.load_hand_model(path)
    assert model.history
    state = pybl.GameState(seed=2)
    for _ in range(10):
        state.play(state.get_legal_moves()[0])
    obs = state.observe(state.side_to_move)
    probs = H.predict_hand(model, obs, ages=np.full(F.NUM_CARDS, H.NOT_PLACED, dtype=np.uint8))
    assert probs.shape == (F.NUM_CARDS,)
    with pytest.raises(ValueError):
        H.predict_hand(model, obs)
