"""相手の手札をどれだけ推測できるかを測る (探索の determinization を改善する余地の見積もり).

自己対戦の棋譜で, 見えないカード (相手の手札 + 山札) のそれぞれが相手の手札にある確率をネットワークで予測し,
一様な予測 (相手の手札の枚数 / 見えないカードの枚数) より当たるかを, 学習に使わない棋譜で調べる.
現在の探索は見えないカードを一様に配り直すので, 一様な予測より大きく当たるなら, その確率で配り直す余地がある.

正解 (相手の手札) は棋譜から復元する:
    局面 i (手番 P) の次の記録が同じ局の相手の手番 j で, j の相手自身の陣地のカード (チャンネル 2〜10) が
    i の相手側のカード (チャンネル 11〜19) と同じなら, 相手は i から j までカードを置いていない.
    パスは置けるカードが無いときだけの強制手で, カードを引くのは置いた後だけなので, 相手の手札は変わっていない.
    よって j の自分の手札 (チャンネル 0) が, i での相手の手札になる. 局の最後の記録などは正解なし.

ネットワーク: TokenNet の本体 (--init で既存のチェックポイントから始められる) の各カードのトークンから,
    ロジット = Linear(d, 1) + logit(一様な確率) を出す. 追加した層は 0 で初期化するので, 学習前は一様な予測と同じ.
    損失は, 見えないカードだけの二値の交差エントロピー. 色の入れ替えと左右反転で学習データを拡張する.
    相手の手札が全て決まる局面 (見えないカードが全て相手の手札, または相手の手札が 0 枚) は除く.

評価の指標 (局面ごとの値の平均. 全体と, 山札の枚数で分けた序盤・中盤・終盤):
    交差エントロピー (見えないカード 1 枚あたり, ビット) の一様な予測との差
    情報量の増分 (1 局面あたりのビット) = 見えないカードについての交差エントロピーの合計の, 一様な予測からの減少
    上位 k 枚の適中率: 確率の高い k 枚 (k = 相手の手札の枚数) のうち本当に相手の手札にあった割合.
                      一様な予測の期待値は k / 見えないカードの枚数

    python -m az.hand_predict --train runs/az8/data/gen_009[1-8] --test runs/az8/data/gen_0099 runs/az8/data/gen_0100 \\
        --init runs/az8/checkpoints/gen_0082.pt --epochs 2 --amp --out runs/hand/hand.pt

--history を付けると, 盤面の各カードが何手前に置かれたか (置いた順番) もネットワークに入れる.
置いた順番は, 同じ局の棋譜の盤面の差分から復元する (placement_ages). 付けない場合, 測れるのは盤面と手札から
推測できる分だけ (推測できる量の下限).

    python -m az.hand_predict --train ... --test ... --init runs/az8/checkpoints/gen_0082.pt --epochs 2 --amp \\
        --history --out runs/hand/hand_hist.pt

bl_ex のディレクトリで実行する.
"""
import argparse
import glob
import math
import os
import time
from pathlib import Path

import numpy as np

from az import features as F

LOG2 = math.log(2.0)
NOT_PLACED = 255                                                    # placement_ages で盤面に無いカード
AGE_BUCKETS = ((0, 0), (1, 1), (2, 2), (3, 3), (4, 5), (6, 9), (10, 254))   # 何手前に置かれたかの区分
NUM_HISTORY_FEATURES = 2 + len(AGE_BUCKETS)                         # 盤面にあるか, 何手前 / 40, 区分の one-hot
PHASES = (("序盤", 31, 46), ("中盤", 16, 30), ("終盤", 0, 15))     # 山札の枚数の範囲
_KEYS = ("planes", "scalars", "games")


def load_records(directories: list, max_files: int = 0, seed: int = 0) -> dict:
    """ディレクトリの npz ファイルから planes, scalars, games だけを読み込む (局の番号はファイルをまたいで重ならないようにする).
    max_files > 0 なら各ディレクトリからその数のファイルだけを選ぶ"""
    parts, offset = [], 0
    rng = np.random.default_rng(seed)
    for directory in directories:
        files = sorted(glob.glob(os.path.join(str(directory), "*.npz")))
        if max_files > 0 and len(files) > max_files:
            files = sorted(rng.choice(files, size=max_files, replace=False).tolist())
        for path in files:
            with np.load(path) as z:
                part = {k: z[k] for k in _KEYS}
            part["games"] = part["games"].astype(np.int64) + offset
            part["ages"] = placement_ages(part["planes"], part["games"])
            offset = int(part["games"].max()) + 1
            parts.append(part)
    if not parts:
        raise SystemExit(f"データが見つかりません: {', '.join(map(str, directories))}")
    return {k: np.concatenate([p[k] for p in parts]) for k in _KEYS + ("ages",)}


def placement_ages(planes: np.ndarray, games: np.ndarray) -> np.ndarray:
    """各局面で, 盤面の各カードが何手前に置かれたか (N, 60) uint8. 0 は直前の手 (相手が最後に置いたカード).
    盤面に無いカードは NOT_PLACED. 同じ局の記録は棋譜の順に並んでいるものとする.

    何手前 = 今の盤面のカードの枚数 − そのカードが現れた記録での盤面のカードの枚数 (パスは数えない).
    選択の余地が無い局面は記録されないので, 2 枚が同時に現れた場合は, 2 枚とも後の方の順番にする
    """
    n = len(games)
    board = planes.reshape(n, F.NUM_PLANES, F.NUM_CARDS)[:, F.PLANE_MY_FLAG:].astype(bool).any(axis=1)
    count = board.sum(axis=1).astype(np.int32)
    new_game = np.r_[True, games[1:] != games[:-1]]
    previous = np.vstack([np.zeros((1, F.NUM_CARDS), dtype=bool), board[:-1]])
    previous[new_game] = False
    appear = board & ~previous
    # そのカードが最後に現れた記録の番号 (カードは盤面から消えないので, 同じ局ではそれが現れた記録)
    index = np.where(appear, np.arange(n, dtype=np.int32)[:, None], -1)
    np.maximum.accumulate(index, axis=0, out=index)
    ages = count[:, None] - count[np.maximum(index, 0)]
    return np.where(board, np.clip(ages, 0, NOT_PLACED - 1), NOT_PLACED).astype(np.uint8)


def opponent_hand_labels(planes: np.ndarray, scalars: np.ndarray, games: np.ndarray) -> tuple:
    """各局面での相手の手札を復元する. 返り値: (labels (N, 60) bool, valid (N,) bool).

    同じ局の記録は棋譜の順に並んでいるものとする. 復元できない局面は valid が False (labels は全て False)
    """
    n = len(games)
    flat = planes.reshape(n, F.NUM_PLANES, F.NUM_CARDS).astype(bool)
    labels = np.zeros((n, F.NUM_CARDS), dtype=bool)
    valid = np.zeros(n, dtype=bool)
    if n < 2:
        return labels, valid
    i = np.arange(n - 1)
    j = i + 1
    my_turn_first = scalars[:, F.SCALAR_FIRST_PLAYER] > 0.5
    candidate = (games[i] == games[j]) & (my_turn_first[i] != my_turn_first[j])     # 次の記録が同じ局の相手の手番
    opp_side_i = flat[i, F.PLANE_OPP_FLAG:F.PLANE_OPP_FLAG + F.NUM_FLAGS]
    own_side_j = flat[j, F.PLANE_MY_FLAG:F.PLANE_MY_FLAG + F.NUM_FLAGS]
    candidate &= (opp_side_i == own_side_j).all(axis=(1, 2))                          # 相手はカードを置いていない
    hand_j = flat[j, F.PLANE_HAND]
    unseen_i = flat[i, F.PLANE_UNSEEN]
    count_i = np.rint(scalars[i, F.SCALAR_OPP_HAND] * 7).astype(int)
    candidate &= ~(hand_j & ~unseen_i).any(axis=1)                                    # 見えないカードに含まれる
    candidate &= hand_j.sum(axis=1) == count_i                                        # 枚数が一致する
    valid[i] = candidate
    labels[i] = hand_j & candidate[:, None]
    return labels, valid


def hand_counts(planes: np.ndarray, scalars: np.ndarray) -> tuple:
    """(相手の手札の枚数 k (N,), 見えないカードの枚数 u (N,), 見えないカードのマスク (N, 60))"""
    n = len(planes)
    unseen = planes.reshape(n, F.NUM_PLANES, F.NUM_CARDS)[:, F.PLANE_UNSEEN].astype(bool)
    k = np.rint(scalars[:, F.SCALAR_OPP_HAND] * 7).astype(int)
    return k, unseen.sum(axis=1), unseen


def informative(k: np.ndarray, u: np.ndarray) -> np.ndarray:
    """相手の手札が全て決まってはいない局面 (0 < k < u)"""
    return (k > 0) & (k < u)


def uniform_probs(k: np.ndarray, u: np.ndarray, unseen: np.ndarray) -> np.ndarray:
    """一様な予測: 見えないカードのそれぞれに k / u (見えないカード以外は 0)"""
    p = np.where(u > 0, k / np.maximum(u, 1), 0.0)
    return unseen * p[:, None]


def position_metrics(probs: np.ndarray, labels: np.ndarray, unseen: np.ndarray, k: np.ndarray) -> dict:
    """局面ごとの指標: ce (見えないカードの交差エントロピーの合計, ビット), cards (見えないカードの枚数),
    hits (確率の高い k 枚のうち相手の手札にあった枚数)"""
    p = np.clip(probs.astype(np.float64), 1e-7, 1 - 1e-7)
    y = labels.astype(np.float64)
    ce = -(y * np.log(p) + (1 - y) * np.log(1 - p)) * unseen
    order = np.argsort(-np.where(unseen, p, -1.0), axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(order.shape[1])[None].repeat(len(order), 0), axis=1)
    top = (rank < k[:, None]) & unseen
    return {"ce": ce.sum(axis=1) / LOG2, "cards": unseen.sum(axis=1), "hits": (top & labels).sum(axis=1)}


def summarize(model: dict, uniform: dict, k: np.ndarray, u: np.ndarray, deck: np.ndarray, select=None) -> dict:
    """position_metrics の結果を, 局面の集合 select (bool) でまとめる"""
    s = np.ones(len(k), dtype=bool) if select is None else select
    if not s.any():
        return {"positions": 0}
    cards = model["cards"][s].sum()
    return {
        "positions": int(s.sum()),
        "ce_card": float(model["ce"][s].sum() / cards),                 # 見えないカード 1 枚あたり (ビット)
        "ce_card_uniform": float(uniform["ce"][s].sum() / cards),
        "gain_bits": float((uniform["ce"][s] - model["ce"][s]).mean()),     # 1 局面あたりの情報量の増分 (ビット)
        "hit_rate": float(model["hits"][s].sum() / k[s].sum()),
        "hit_rate_uniform": float((k[s] / u[s] * k[s]).sum() / k[s].sum()),
        "deck": float(deck[s].mean()),
    }


def report(model: dict, uniform: dict, k, u, deck) -> list:
    """全体と時期ごとの summarize の結果のリスト [(名前, 結果)]"""
    rows = [("全体", summarize(model, uniform, k, u, deck))]
    for name, lo, hi in PHASES:
        rows.append((name, summarize(model, uniform, k, u, deck, (deck >= lo) & (deck <= hi))))
    return rows


def format_report(rows: list) -> str:
    lines = [f"{'':6}{'局面数':>10}{'交差エントロピー':>18}{'一様':>8}{'情報量の増分':>14}{'上位k枚の適中率':>16}{'一様':>8}"]
    for name, r in rows:
        if r["positions"] == 0:
            lines.append(f"{name:6}{0:>10}")
            continue
        lines.append(f"{name:6}{r['positions']:>10}{r['ce_card']:>18.4f}{r['ce_card_uniform']:>8.4f}"
                     f"{r['gain_bits']:>14.3f}{r['hit_rate'] * 100:>15.1f}%{r['hit_rate_uniform'] * 100:>7.1f}%")
    return "\n".join(lines)


def prepare(directories: list, max_files: int, seed: int, log=print) -> dict:
    """棋譜を読み込み, 正解を復元して, 学習と評価に使う局面 (正解があり, 手札が決まっていない局面) だけを返す"""
    data = load_records(directories, max_files, seed)
    labels, valid = opponent_hand_labels(data["planes"], data["scalars"], data["games"])
    k, u, unseen = hand_counts(data["planes"], data["scalars"])
    keep = valid & informative(k, u)
    log(f"  {', '.join(Path(d).name for d in directories)}: 局面 {len(valid)}, 正解を復元 {int(valid.sum())} "
        f"({valid.mean() * 100:.1f}%), 手札が決まっていない局面 {int(keep.sum())}")
    return {"planes": data["planes"][keep], "scalars": data["scalars"][keep], "labels": labels[keep],
            "k": k[keep], "u": u[keep], "unseen": unseen[keep], "ages": data["ages"][keep],
            "deck": np.rint(data["scalars"][keep, F.SCALAR_DECK] * 46).astype(int)}


def history_features(ages):
    """placement_ages の値 (B, 60) (torch の整数) → カードのトークンに足す特徴 (B, 60, NUM_HISTORY_FEATURES)"""
    import torch
    on = ages < NOT_PLACED
    a = torch.where(on, ages.long(), torch.zeros_like(ages, dtype=torch.long))
    columns = [on, a.float() / 40.0 * on]
    columns += [on & (a >= lo) & (a <= hi) for lo, hi in AGE_BUCKETS]
    return torch.stack([c.float() for c in columns], dim=-1)


def build_hand_model(init: str | None, d_model: int, layers: int, heads: int, history: bool = False):
    """TokenNet の本体と, 各カードのトークンから相手の手札にある確率のロジットを出す層.
    history なら, 盤面の各カードが何手前に置かれたか (history_features) をカードのトークンに足す層を加える (0 で初期化)"""
    import torch
    from torch import nn
    from az.model import TokenNet, load_checkpoint

    if init:
        trunk, _ = load_checkpoint(init, device="cpu")
        if not isinstance(trunk, TokenNet):
            raise SystemExit("--init は TokenNet のチェックポイントにしてください")
        trunk.train()
    else:
        trunk = TokenNet(d_model=d_model, layers=layers, heads=heads)

    class HandNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = trunk
            self.config = {"kind": "hand", "trunk": trunk.config, "history": bool(history)}
            self.history = bool(history)
            d = trunk.config["d_model"]
            self.head = nn.Linear(d, 1)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
            if self.history:
                self.history_embed = nn.Linear(NUM_HISTORY_FEATURES, d)
                nn.init.zeros_(self.history_embed.weight)
                nn.init.zeros_(self.history_embed.bias)

        def forward(self, planes, scalars, ages=None):
            """→ 各カードのロジットの, 一様な確率のロジットからの差 (B, 60). ages: placement_ages の値 (history のとき必須)"""
            t = self.trunk
            tokens = t.tokens(planes, scalars)
            if self.history:
                if ages is None:
                    raise ValueError("history のネットワークには ages が必要です")
                extra = self.history_embed(history_features(ages).to(tokens.dtype))
                tokens = torch.cat([tokens[:, :F.NUM_CARDS] + extra, tokens[:, F.NUM_CARDS:]], 1)
            h = t.norm(t.encoder(tokens))[:, :F.NUM_CARDS]
            return self.head(h).squeeze(-1)

    return HandNet()


def _prior_logit(k: np.ndarray, u: np.ndarray) -> np.ndarray:
    p = k / u
    return np.log(p / (1 - p)).astype(np.float32)


def load_hand_model(path, device="cpu"):
    """train_and_evaluate (--out) で保存した手札の予測ネットワークを読み込む (推論用)"""
    import torch
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    if config.get("kind") != "hand":
        raise ValueError(f"{path} は手札の予測ネットワークではありません")
    trunk = dict(config["trunk"])
    trunk.pop("arch", None)
    model = build_hand_model(None, trunk["d_model"], trunk["layers"], trunk["heads"], config.get("history", False))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


def predict_hand(model, obs, device="cpu", ages=None) -> np.ndarray:
    """obs (手番のプレイヤーの観測) で, 各カードが相手の手札にある確率 (60,) を返す. 見えないカード以外は 0.
    相手の手札が全て決まる局面 (0 枚, または見えないカードが全て手札) では一様な確率 (0 か 1) を返す.
    ages: history のネットワークでは, 盤面の各カードが何手前に置かれたか (60,) (placement_ages と同じ形式)"""
    import torch
    planes, scalars = F.encode(obs)
    k, u, unseen = hand_counts(planes[None], scalars[None])
    if not informative(k, u)[0]:
        return uniform_probs(k, u, unseen)[0]
    with torch.no_grad():
        p = torch.as_tensor(planes[None], device=device).float()
        s = torch.as_tensor(scalars[None], dtype=torch.float32, device=device)
        a = None if ages is None else torch.as_tensor(np.asarray(ages, dtype=np.uint8)[None], device=device)
        residual = model(p, s, a).float().cpu().numpy()[0].astype(np.float64)
    logits = residual + float(_prior_logit(k, u)[0])
    return np.where(unseen[0], 1.0 / (1.0 + np.exp(-logits)), 0.0)


def train_and_evaluate(train: dict, test: dict, *, init=None, d_model=256, layers=6, heads=8, epochs=2,
                       batch_size=1024, lr=5e-4, weight_decay=1e-4, amp=False, augment=True, history=False,
                       device=None, seed=0, out=None, log=print) -> list:
    """学習し, エポックごとに評価用の局面で report を計算して表示する. 最後のエポックの report を返す"""
    import torch
    import torch.nn.functional as TF
    from az.model import default_device

    device = torch.device(device) if device else default_device()
    torch.manual_seed(seed)
    model = build_hand_model(init, d_model, layers, heads, history).to(device)
    use_amp = amp and device.type == "cuda" and torch.cuda.is_bf16_supported()

    def tensors(d):
        return {"planes": torch.as_tensor(d["planes"], device=device),
                "scalars": torch.as_tensor(d["scalars"], device=device),
                "labels": torch.as_tensor(d["labels"], device=device),
                "unseen": torch.as_tensor(d["unseen"], device=device),
                "ages": torch.as_tensor(d["ages"], device=device) if history else None,
                "prior": torch.as_tensor(_prior_logit(d["k"], d["u"]), device=device)}

    tr, te = tensors(train), tensors(test)
    tables = {key: torch.as_tensor(v, dtype=torch.long, device=device) for key, v in F.symmetry_tables().items()}
    tables["channel"] = tables["channel"][:, :F.NUM_PLANES]         # oracle の入力は使わない
    tables["scalar"] = tables["scalar"][:, :F.NUM_SCALARS]
    num_sym = len(tables["card"])

    def forward(planes, scalars, prior, ages):
        """ロジット (B, 60). 一様な確率のロジット prior (B,) は混合精度でも fp32 で足す"""
        if not use_amp:
            return model(planes, scalars, ages) + prior[:, None]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            residual = model(planes, scalars, ages)
        return residual.float() + prior[:, None]

    def batch(d, idx, sym=False):
        b = len(idx)
        planes = d["planes"][idx].float().reshape(b, F.NUM_PLANES, F.NUM_CARDS)
        scalars, labels, unseen = d["scalars"][idx], d["labels"][idx].float(), d["unseen"][idx]
        ages = d["ages"][idx] if history else None
        if sym:
            s = torch.randint(num_sym, (b,), device=device)
            card = tables["card"][s]
            planes = planes.gather(1, tables["channel"][s][:, :, None].expand(b, F.NUM_PLANES, F.NUM_CARDS))
            planes = planes.gather(2, card[:, None, :].expand(b, F.NUM_PLANES, F.NUM_CARDS))
            scalars = scalars.gather(1, tables["scalar"][s])
            labels, unseen = labels.gather(1, card), unseen.gather(1, card)
            if history:
                ages = ages.gather(1, card)
        return planes.reshape(b, F.NUM_PLANES, *F.PLANE_SHAPE), scalars, labels, unseen, d["prior"][idx], ages

    @torch.no_grad()
    def predict_test():
        model.eval()
        out_probs = []
        for start in range(0, len(te["labels"]), 4096):
            idx = torch.arange(start, min(start + 4096, len(te["labels"])), device=device)
            planes, scalars, _, _, prior, ages = batch(te, idx)
            out_probs.append(torch.sigmoid(forward(planes, scalars, prior, ages)).cpu().numpy())
        model.train()
        return np.concatenate(out_probs)

    def evaluate(probs):
        m = position_metrics(probs, test["labels"], test["unseen"], test["k"])
        base = position_metrics(uniform_probs(test["k"], test["u"], test["unseen"]), test["labels"],
                                test["unseen"], test["k"])
        return report(m, base, test["k"], test["u"], test["deck"])

    log("学習前 (一様な予測と同じになるはず):")
    log(format_report(evaluate(predict_test())))

    n = len(tr["labels"])
    steps = max(1, math.ceil(n / batch_size))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=epochs * steps)
    start_time = time.perf_counter()
    rows = None
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n, device=device)
        running = 0.0
        for step in range(steps):
            idx = perm[step * batch_size:(step + 1) * batch_size]
            planes, scalars, labels, unseen, prior, ages = batch(tr, idx, sym=augment)
            logits = forward(planes, scalars, prior, ages)
            loss = (TF.binary_cross_entropy_with_logits(logits, labels, reduction="none") * unseen).sum() / unseen.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += loss.item()
        rows = evaluate(predict_test())
        log(f"\nepoch {epoch}  学習の損失 {running / steps / LOG2:.4f} ビット/枚  [{time.perf_counter() - start_time:.0f} 秒]")
        log(format_report(rows))
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": model.config, "state_dict": model.state_dict(), "init": init}, out)
        log(f"保存: {out}")
    return rows


def main():
    parser = argparse.ArgumentParser(description="相手の手札をどれだけ推測できるかを, 自己対戦の棋譜で測る")
    parser.add_argument("--train", nargs="+", required=True, help="学習に使う棋譜のディレクトリ")
    parser.add_argument("--test", nargs="+", required=True, help="評価に使う棋譜のディレクトリ (学習に使わない)")
    parser.add_argument("--init", default=None, help="本体の初期値にする TokenNet のチェックポイント (省略時はランダム)")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-files", type=int, default=0, help="各ディレクトリから読み込むファイルの数 (0 で全て)")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--amp", action="store_true", help="混合精度 (bf16) で学習する")
    parser.add_argument("--history", action="store_true", help="盤面の各カードが何手前に置かれたかもネットワークに入れる")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="学習したネットワークの保存先")
    args = parser.parse_args()

    print("棋譜の読み込み:", flush=True)
    train = prepare(args.train, args.max_files, args.seed)
    test = prepare(args.test, args.max_files, args.seed)
    train_and_evaluate(train, test, init=args.init, d_model=args.d_model, layers=args.layers, heads=args.heads,
                       epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
                       amp=args.amp, augment=not args.no_augment, history=args.history, device=args.device,
                       seed=args.seed, out=args.out, log=lambda text: print(text, flush=True))


if __name__ == "__main__":
    main()
