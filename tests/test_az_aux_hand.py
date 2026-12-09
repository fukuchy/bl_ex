"""相手の手札を予測する補助の出力 (az13: selfplay の opp_hand, model の hand_head, train の hand_weight) のテスト"""
import numpy as np
import pytest

import pybl
from az import features as F
from az import selfplay
from test_az_pcr import RowEvaluator, config


def records(games: int = 3, seed: int = 0, **overrides) -> list:
    tasks = [(i, seed + i, config(**overrides)) for i in range(games)]
    return list(selfplay.play_games_batched(tasks, RowEvaluator(), concurrency=3))


def test_card_flags():
    flags = selfplay.card_flags(pybl.GameState(seed=3).get_hand(pybl.FIRST))
    assert flags.shape == (F.NUM_CARDS,) and flags.dtype == bool and flags.sum() == pybl.HAND_SIZE


def test_selfplay_records_opponent_hand():
    for record in records(full_search_prob=0.5):
        n = len(record["values"])
        hand = record["opp_hand"]
        assert hand.shape == (n, F.NUM_CARDS) and hand.dtype == bool
        planes = record["planes"].reshape(n, F.NUM_PLANES, F.NUM_CARDS)
        # 相手の手札は, 手番のプレイヤーから見えないカードの一部で, 枚数は scalars の相手の手札の枚数と同じ
        assert not (hand & (planes[:, F.PLANE_UNSEEN] == 0)).any()
        counts = np.round(record["scalars"][:, F.SCALAR_OPP_HAND] * F.HAND_SIZE)
        assert np.array_equal(hand.sum(1), counts)


def test_hand_head_keeps_outputs_and_converts():
    torch = pytest.importorskip("torch")
    from az.model import TokenNet, build_model, with_hand_head
    torch.manual_seed(0)
    base = TokenNet(d_model=32, layers=1, heads=2).eval()
    model = with_hand_head(base).eval()
    assert model.config["hand_head"] and "hand_head" not in base.config
    assert with_hand_head(model) is model
    assert build_model(model.config).config == model.config
    data = records(games=1)[0]
    planes = torch.as_tensor(data["planes"][:8]).float()
    scalars = torch.as_tensor(data["scalars"][:8])
    with torch.no_grad():
        logits, value = base(planes, scalars)
        logits2, value2, hand = model.forward_with_hand(planes, scalars)
        logits3, value3 = model(planes, scalars)
    assert torch.allclose(logits, logits2) and torch.allclose(value, value2)
    assert torch.allclose(logits, logits3) and torch.allclose(value, value3)
    assert hand.shape == (8, F.NUM_CARDS) and torch.all(hand == 0)     # 0 で初期化 → 一様な予測
    with pytest.raises(ValueError):
        from az.model import BattleLineNet
        with_hand_head(BattleLineNet(hidden=16, blocks=1))


def test_hand_loss_and_prior():
    torch = pytest.importorskip("torch")
    from az.model import hand_loss_sums, hand_prior
    data = records(games=2)
    planes = torch.as_tensor(np.concatenate([d["planes"] for d in data])).float()
    scalars = torch.as_tensor(np.concatenate([d["scalars"] for d in data]))
    hand = torch.as_tensor(np.concatenate([d["opp_hand"] for d in data]))
    unseen, prior, valid = hand_prior(planes, scalars)
    k = hand.sum(1).float()
    u = unseen.sum(1).float()
    assert torch.allclose(torch.sigmoid(prior[valid]), (k / u)[valid], atol=1e-5)
    zero = torch.zeros(len(planes), F.NUM_CARDS)
    total, uniform, cards = hand_loss_sums(zero, hand, planes, scalars)
    assert torch.isclose(total, uniform) and cards == unseen[valid].sum()
    # 正解に近い予測は一様な予測より損失が小さい
    better = (hand.float() * 2 - 1) * 3.0
    assert hand_loss_sums(better, hand, planes, scalars)[0] < uniform


def test_augmenter_permutes_cards_with_planes():
    torch = pytest.importorskip("torch")
    from az.model import SymmetryAugmenter
    data = records(games=1)[0]
    planes = torch.as_tensor(data["planes"]).float()
    scalars = torch.as_tensor(data["scalars"])
    policy = torch.as_tensor(data["policy"]).float()
    masks = torch.as_tensor(data["masks"])
    hand = torch.as_tensor(data["opp_hand"])
    augmenter = SymmetryAugmenter("cpu")
    assert len(augmenter(planes, scalars, policy, masks)) == 4
    p, s, _, _, h = augmenter(planes, scalars, policy, masks, generator=torch.Generator().manual_seed(1), cards=hand)
    unseen = p.reshape(len(p), F.NUM_PLANES, F.NUM_CARDS)[:, F.PLANE_UNSEEN] > 0.5
    assert not (h & ~unseen).any() and torch.equal(h.sum(1), hand.sum(1))


def test_fit_with_hand_weight(tmp_path):
    torch = pytest.importorskip("torch")
    from az.model import TokenNet, load_checkpoint, with_hand_head
    from az.train import concat, fit
    data = concat(records(games=8, seed=10))
    torch.manual_seed(0)
    with pytest.raises(ValueError):
        fit(TokenNet(d_model=32, layers=1, heads=2), data, out=None, hand_weight=0.5, device="cpu", log=lambda *_: None)
    model = with_hand_head(TokenNet(d_model=32, layers=1, heads=2))
    with pytest.raises(ValueError):
        fit(model, {k: v for k, v in data.items() if k != "opp_hand"}, out=None, hand_weight=0.5, device="cpu",
            log=lambda *_: None)
    out = tmp_path / "net.pt"
    result = fit(model, data, out=out, epochs=3, batch_size=64, lr=3e-3, hand_weight=0.5, val_ratio=0.25,
                 device="cpu", log=lambda *_: None)
    val = result["val"]
    assert np.isfinite(val["hand"]) and np.isfinite(val["hand_uniform"]) and val["hand"] > 0
    loaded, _ = load_checkpoint(out)
    assert loaded.config.get("hand_head") and hasattr(loaded, "hand_out")
    plain = fit(TokenNet(d_model=32, layers=1, heads=2), data, out=None, epochs=1, batch_size=64, val_ratio=0.25,
                device="cpu", log=lambda *_: None)["val"]
    assert "hand" not in plain
