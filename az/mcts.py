"""ネットワークを使う ISMCTS (AlphaZero 型の探索).

v1 の ISMCTS (agent_ismcts.py) と同じく, シミュレーションごとに自分から見えないカード (相手の手札と山札) を
配り直した局面 (determinization) を使う. AlphaZero と同じく, ロールアウトの代わりにネットワークの価値で
葉を評価し, ネットワークの方策を事前確率として PUCT で手を選ぶ.

1シミュレーションの流れ:
    determinization → 選択 (PUCT) → 新しいノードに来たらネットワークで評価して終わる → 逆伝播
    (終局した局面では, ネットワークの代わりに勝敗 (勝ち +1・引き分け 0・負け -1) を使う)

選択 (PUCT): 子 a の値 = Q(a) + c_puct × P(a) × √(Σ_b N(b)) / (1 + N(a))
    Q(a): 子 a の平均価値 (その手を指したプレイヤーから見た値, -1〜1). 未訪問なら fpu
          (fpu_reduction を指定すると, 未訪問の手の Q を 訪問済みの子の平均価値 − fpu_reduction × √(訪問済みの子の P の合計)
           にする (Leela Zero の FPU reduction). 負けている局面で未訪問の手ばかりが選ばれて探索が広がりすぎるのを防ぐ)
    P(a): ノードを評価したときに保存した方策のロジットを, この determinization で合法な手だけで softmax したもの
    Σ_b N(b): この determinization で合法な手の子の訪問回数の合計 (ISMCTS の availability に当たる)

バッチ推論: batch_size 個のシミュレーションを先に進め, 葉をまとめてネットワークで評価する.
    search_steps は評価をジェネレータの外に任せるので, 複数の探索 (自己対戦の複数の局) の葉をまとめて GPU で評価できる.
    同じ葉にシミュレーションが集中しないよう, 評価を待つ間は仮想損失 (N を 1 増やし, 負けとして数える) を加える.

ルート:
    - v1 と同じく, 厳密に同等な手 (フラッグの左右対称・色の入れ替え) を1つの代表にまとめて探索する
    - 自己対戦では, 事前確率にディリクレノイズを混ぜて探索を促す (dirichlet_alpha > 0)
    - 結果の訪問回数の分布は, 代表の手の訪問回数を同等な手に均等に分けて, 541 通りの行動に戻す (学習の正解 π)
"""
import math
import random
from dataclasses import dataclass

import numpy as np

import pybl
from az import features as F


class _PyNode:
    __slots__ = ("move", "player", "parent", "children", "visits", "value_sum", "logits")

    def __init__(self, move, player, parent):
        self.move = move            # このノードに至った着手 (ルートは None)
        self.player = player        # 手を指したプレイヤー (value_sum はこの視点. ルートは自分の相手)
        self.parent = parent
        self.children = {}          # 着手 -> 子ノード
        self.visits = 0             # 訪問回数 N
        self.value_sum = 0.0        # 価値の合計 W (-1〜1 の値の合計)
        self.logits = None          # ネットワークで評価したときの方策のロジット (541,). 未評価なら None


try:
    from az._fast import Node      # Cython 版 (python setup.py build_ext --inplace でビルドする)
except ImportError:
    Node = _PyNode


class NetworkEvaluator:
    """ネットワークで局面をまとめて評価する: (planes, scalars) → (方策のロジット (B, 541), 価値 (B,))"""

    def __init__(self, model, device="cpu", half: bool | None = None):
        """half: 半精度 (float16) で推論するか. 省略時は GPU (cuda) なら半精度にする"""
        import torch
        self.torch = torch
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.half = self.device.type == "cuda" if half is None else half

    def __call__(self, planes: np.ndarray, scalars: np.ndarray) -> tuple:
        torch = self.torch
        with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.float16, enabled=self.half):
            p = torch.as_tensor(planes, device=self.device).float()     # uint8 のまま転送してから変換する
            s = torch.as_tensor(scalars, dtype=torch.float32, device=self.device)
            logits, value = self.model(p, s)
        return logits.float().cpu().numpy(), value.float().cpu().numpy()


@dataclass
class SearchResult:
    moves: list             # ルートで探索した手 (代表の手)
    visits: np.ndarray      # 各手の訪問回数
    q_values: np.ndarray    # 各手の平均価値 (自分から見た値, -1〜1. 未訪問は 0)
    policy: np.ndarray      # 訪問回数の分布を 541 通りの行動に戻したもの (同等な手には均等に分ける)
    root_value: float       # ルートの価値の推定 (自分から見た値)
    prior: np.ndarray | None = None     # 各手のネットワークの事前確率 (ディリクレノイズを混ぜる前)

    def prior_agrees(self) -> bool:
        """探索で選んだ手 (best_move) が, ネットワークの事前確率が最大の手と同じか"""
        return self.prior is not None and int(self.moves[int(np.argmax(self.prior))]) == self.best_move()

    def best_move(self) -> int:
        """訪問回数が最大の手 (同数なら平均価値が大きい手)"""
        order = np.lexsort((self.q_values, self.visits))
        return int(self.moves[order[-1]])

    def sample_move(self, temperature: float, rng: random.Random) -> int:
        """訪問回数^(1/temperature) に比例した確率で手を選ぶ (temperature <= 0 なら best_move)"""
        if temperature <= 0:
            return self.best_move()
        weights = self.visits.astype(np.float64) ** (1.0 / temperature)
        if weights.sum() <= 0:
            return self.best_move()
        return int(self.moves[rng.choices(range(len(self.moves)), weights=weights)[0]])


def _equivalence_classes(obs: pybl.Observation, use_representatives: bool) -> dict:
    """ルートの代表の手 -> それと同等な合法手のリスト"""
    legal = obs.get_legal_moves().tolist()
    if not use_representatives:
        return {m: [m] for m in legal}
    from agent_ismcts import _color_representatives, _flag_representatives
    flag_rep, color_rep = _flag_representatives(obs), _color_representatives(obs)
    classes = {}
    for move in legal:
        rep = move
        if move != pybl.PASS_MOVE:
            card = pybl.move_card(move)
            rep_card = pybl.make_card(color_rep[int(pybl.card_color(card))], pybl.card_rank(card))
            rep = int(pybl.make_move(rep_card, flag_rep[pybl.move_flag(move)]))
        classes.setdefault(rep, []).append(move)
    return classes


_PASS = int(pybl.PASS_MOVE)


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def _terminal_value(state, player) -> float:
    """終局した局面の, player から見た価値"""
    winner = state.winner
    if winner == pybl.NULL_PLAYER:
        return 0.0
    return 1.0 if winner == player else -1.0


def run_steps(steps, evaluator):
    """評価の要求を出すジェネレータ (search_steps など) を, evaluator で評価しながら最後まで進めて, その戻り値を返す"""
    try:
        request = next(steps)
        while True:
            request = steps.send(evaluator(*request))
    except StopIteration as stop:
        return stop.value


def search(obs: pybl.Observation, evaluator, num_simulations: int = 200, c_puct: float = 1.5,
           batch_size: int = 16, fpu: float = 0.0, fpu_reduction: float | None = None, dirichlet_alpha: float = 0.0,
           dirichlet_epsilon: float = 0.25, use_representatives: bool = True, sample_world=None,
           rng: random.Random | None = None) -> SearchResult:
    """obs (手番のプレイヤーの観測) から ISMCTS で探索し, ルートの統計を返す.

    evaluator: (planes, scalars) をまとめて受け取り (方策のロジット, 価値) を返す関数 (NetworkEvaluator など)
    その他の引数は search_steps と同じ
    """
    return run_steps(search_steps(obs, num_simulations=num_simulations, c_puct=c_puct, batch_size=batch_size, fpu=fpu,
                                  fpu_reduction=fpu_reduction, dirichlet_alpha=dirichlet_alpha,
                                  dirichlet_epsilon=dirichlet_epsilon, use_representatives=use_representatives,
                                  sample_world=sample_world, rng=rng), evaluator)


def search_steps(obs: pybl.Observation, num_simulations: int = 200, c_puct: float = 1.5, batch_size: int = 16,
                 fpu: float = 0.0, fpu_reduction: float | None = None, dirichlet_alpha: float = 0.0,
                 dirichlet_epsilon: float = 0.25, use_representatives: bool = True, sample_world=None,
                 rng: random.Random | None = None):
    """search と同じ探索を, ネットワークの評価を外に任せるジェネレータとして行う.

    評価してほしい局面を (planes (B, ...), scalars (B, ...)) として yield し, (方策のロジット (B, 541), 価値 (B,)) を
    send で受け取る. 終わると SearchResult を返す (StopIteration.value). 複数の探索の要求をまとめて評価するのに使う.

    num_simulations: シミュレーションの回数
    c_puct: PUCT の探索係数
    batch_size: まとめてネットワークで評価する葉の数
    fpu: 未訪問の子の Q の値 (first play urgency). fpu_reduction を指定した場合は使わない
    fpu_reduction: 指定すると, 未訪問の子の Q を 訪問済みの子の平均価値 − fpu_reduction × √(訪問済みの子の P の合計) にする
    dirichlet_alpha: ルートの事前確率に混ぜるディリクレノイズの集中度 (0 なら混ぜない)
    dirichlet_epsilon: ディリクレノイズを混ぜる割合
    use_representatives: ルートで同等な手を1つの代表にまとめるか
    sample_world: シミュレーションごとの局面を作る関数 (rng → GameState). 省略時は見えないカードを配り直す
                  (determinization). 診断用に, 本当の相手の手札を使う局面などを渡せる (revealed_world_sampler)
    rng: 乱数 (determinization, ノイズ)
    """
    rng = rng or random.Random()
    me = obs.player
    classes = _equivalence_classes(obs, use_representatives)
    root_moves = list(classes)
    root = Node(None, pybl.to_opponent(me), None)

    # ルートの事前確率 (代表の手には, 同等な手の確率の合計を割り当てる)
    planes, scalars = F.encode(obs)
    logits, values = yield planes[None], scalars[None]
    legal = obs.get_legal_moves()
    probs = dict(zip(legal.tolist(), _softmax(logits[0][legal])))
    root_prior = np.array([sum(probs[m] for m in classes[r]) for r in root_moves])
    net_prior = root_prior.copy()
    if dirichlet_alpha > 0 and len(root_moves) > 1:
        noise = np.random.default_rng(rng.getrandbits(64)).dirichlet([dirichlet_alpha] * len(root_moves))
        root_prior = (1 - dirichlet_epsilon) * root_prior + dirichlet_epsilon * noise
    root_priors = np.ascontiguousarray(root_prior, dtype=np.float64)
    root_value = float(values[0])

    if sample_world is None:
        base = obs.sample_state(seed=rng.getrandbits(64))

        def sample_world(rng):
            work = base.copy()
            work.determinize(me, seed=rng.getrandbits(64))
            return work
    root_masks = F.flag_card_masks(obs)      # フラッグに置かれたカード (determinization で変わらない)
    done = 0
    while done < num_simulations:
        pending = []        # (葉のノード, 経路, 葉の局面の手番のプレイヤー)
        inputs = []
        for _ in range(min(batch_size, num_simulations - done)):
            done += 1
            work = sample_world(rng)
            node, path = root, []
            masks = list(root_masks)
            while True:
                if work.is_terminal:
                    _backup(path, lambda p, s=work: _terminal_value(s, p), virtual=True)
                    break
                if node is not root and node.logits is None:
                    if node.visits > 1:     # 同じバッチの別のシミュレーションが評価待ちにしたノード
                        _backup(path, lambda p: 0.0, virtual=True)
                        break
                    o = work.observe(work.side_to_move)
                    planes, scalars = F.encode(o, masks)
                    inputs.append((planes, scalars))
                    pending.append((node, path, work.side_to_move))
                    break
                move = _select(node, root, root_moves, root_priors, work, c_puct, fpu, fpu_reduction)
                mover = work.side_to_move
                child = node.children.get(move)
                if child is None:
                    child = Node(move, mover, node)
                    node.children[move] = child
                work.play(move)
                if move != _PASS:
                    masks[int(mover) * F.NUM_FLAGS + move % F.NUM_FLAGS] |= 1 << (move // F.NUM_FLAGS)
                node = child
                path.append(node)
                node.visits += 1            # 仮想損失: 評価を待つ間は負けとして数える
                node.value_sum -= 1.0

        if pending:
            logits, values = yield np.stack([x[0] for x in inputs]), np.stack([x[1] for x in inputs])
            for (node, path, to_move), node_logits, value in zip(pending, logits, values):
                if node.logits is None:
                    node.logits = np.ascontiguousarray(node_logits, dtype=np.float32)
                v = float(value)
                _backup(path, lambda p, v=v, t=to_move: v if p == t else -v, virtual=True)

    children = [root.children.get(m) for m in root_moves]
    visits = np.array([c.visits if c else 0 for c in children], dtype=np.int64)
    q_values = np.array([c.value_sum / c.visits if c and c.visits else 0.0 for c in children])
    policy = np.zeros(F.NUM_ACTIONS, dtype=np.float32)
    total = visits.sum()
    if total > 0:
        for rep, n in zip(root_moves, visits):
            for m in classes[rep]:
                policy[m] = n / total / len(classes[rep])
    if total > 0:
        root_value = float((visits * q_values).sum() / total)
    return SearchResult(root_moves, visits, q_values, policy, root_value, net_prior)


def _cards(bits) -> list:
    return [int(c) for c in pybl.CardIterator(bits)]


def _position_parts(state) -> dict:
    """state から, 見えないカード (相手の手札と山札) 以外の set_position の引数を取り出す"""
    players = (pybl.FIRST, pybl.SECOND)
    return {
        "hands": tuple(_cards(state.get_hand(p)) for p in players),
        "flags": [tuple([int(c) for c in state.get_flag_cards(i, p)] for p in players) for i in range(F.NUM_FLAGS)],
        "owners": [None if o == pybl.NULL_PLAYER else o for o in (state.get_flag_owner(i) for i in range(F.NUM_FLAGS))],
        "completers": [None if c == pybl.NULL_PLAYER else c
                       for c in (state.get_flag_first_completer(i) for i in range(F.NUM_FLAGS))],
        "side": state.side_to_move,
        "first": state.first_player,
    }


def _make_world(parts: dict, hands: tuple, deck: list):
    world = pybl.GameState()
    world.set_position(parts["side"], hands, parts["flags"], deck, parts["owners"], parts["completers"],
                       parts["first"])
    return world


def revealed_world_sampler(state, reveal: str = "hand"):
    """本当の局面 state から, シミュレーションごとの局面を作る関数を返す (診断用. 相手の情報を見る「ずる」をする).

    reveal="hand": 相手の手札は本当のものを使い, 山札の順番だけをシミュレーションごとにランダムにする
    reveal="all":  山札の順番も含めて, 本当の局面をそのまま使う
    """
    if reveal == "all":
        return lambda rng: state.copy()
    if reveal != "hand":
        raise ValueError(f"reveal must be 'hand' or 'all': {reveal}")
    parts = _position_parts(state)
    used = int(state.board_cards) | int(state.get_hand(pybl.FIRST)) | int(state.get_hand(pybl.SECOND))
    deck = _cards(int(pybl.ALL_CARDS) & ~used)

    def sample(rng):
        order = list(deck)
        rng.shuffle(order)
        return _make_world(parts, parts["hands"], order)
    return sample


class HandSampler:
    """見えないカードから相手の手札 k 枚を選ぶ. 各カードが手札にある確率 probs をもとに,
    「各カードが独立に確率 p で手札にある」として, 枚数がちょうど k 枚になる条件の下での分布から選ぶ (conditional Bernoulli).

    手札の予測ネットワーク (az/hand_predict.py) はカードごとに独立な二値の確率として学習しているので,
    それを k 枚という制約と組み合わせる自然な方法. 全てのカードの確率が同じなら, 一様に k 枚を選ぶのと同じになる.
    cards: 見えないカードの列, probs: それぞれが相手の手札にある確率 (cards と同じ長さ), k: 相手の手札の枚数
    """

    EPS = 1e-4

    def __init__(self, cards: list, probs, k: int):
        self.cards = list(cards)
        n = len(self.cards)
        if not 0 <= k <= n:
            raise ValueError(f"k={k} は 0〜{n} にしてください")
        self.k = k
        p = np.clip(np.asarray(probs, dtype=np.float64), self.EPS, 1 - self.EPS)
        odds = p / (1 - p)
        odds = odds / np.exp(np.log(odds).mean())       # 全体を定数倍しても分布は変わらない (桁あふれを防ぐ)
        self.odds = odds.tolist()
        # rest[i][j]: カード i 以降から j 枚を選ぶ全ての組の, オッズの積の合計
        rest = np.zeros((n + 1, k + 1))
        rest[n, 0] = 1.0
        for i in range(n - 1, -1, -1):
            rest[i, 0] = 1.0
            rest[i, 1:] = rest[i + 1, 1:] + odds[i] * rest[i + 1, :-1]
        self.rest = rest.tolist()

    def sample(self, rng: random.Random) -> list:
        chosen, j = [], self.k
        rest, odds = self.rest, self.odds
        for i, card in enumerate(self.cards):
            if j == 0:
                break
            if rng.random() * rest[i][j] < odds[i] * rest[i + 1][j - 1]:
                chosen.append(card)
                j -= 1
        return chosen


def belief_world_sampler(obs: pybl.Observation, probs: np.ndarray, rng: random.Random):
    """相手の手札の確率 probs (60,) で見えないカードを配り直す, シミュレーションごとの局面を作る関数を返す.

    相手の手札は HandSampler で選び, 残りの見えないカードを山札としてランダムな順番に並べる.
    probs は見えないカード以外は使わない. rng は見えないカード以外の部分を作るのに 1 回だけ使う
    """
    me, opp = obs.player, pybl.to_opponent(obs.player)
    parts = _position_parts(obs.sample_state(seed=rng.getrandbits(64)))
    unseen = _cards(int(obs.unseen_cards))
    probs = np.asarray(probs, dtype=np.float64)
    sampler = HandSampler(unseen, probs[unseen], int(obs.opponent_hand_count))
    mine = parts["hands"][int(me)]

    def sample(rng):
        hand = sampler.sample(rng)
        taken = set(hand)
        deck = [c for c in unseen if c not in taken]
        rng.shuffle(deck)
        hands = [None, None]
        hands[int(me)], hands[int(opp)] = mine, hand
        return _make_world(parts, tuple(hands), deck)
    return sample


def _select_py(node, root, root_moves: list, root_priors: np.ndarray, work, c_puct: float, fpu: float,
               fpu_reduction: float | None = None) -> int:
    """PUCT で手を選ぶ (root_priors は root_moves の順のルートの事前確率). Cython 版 (_fast.select) と同じ計算をする"""
    if node is root:
        legal = root_moves
        priors = root_priors
    else:
        legal = work.get_legal_moves()
        priors = _softmax(node.logits[legal].astype(np.float64))
        legal = legal.tolist()
    children = node.children
    total, value_total, visited_prior = 0, 0.0, 0.0
    for m, p in zip(legal, priors):
        child = children.get(m)
        if child is not None and child.visits > 0:
            total += child.visits
            value_total += child.value_sum
            visited_prior += p
    sqrt_total = math.sqrt(max(total, 1))
    if fpu_reduction is not None:
        # 子の価値はその手を指したプレイヤー (このノードの手番) から見た値なので, その平均を親の価値とする
        fpu = (value_total / total if total > 0 else 0.0) - fpu_reduction * math.sqrt(visited_prior)
    best, best_score = legal[0], -math.inf
    for m, p in zip(legal, priors):
        child = children.get(m)
        if child is None or child.visits == 0:
            score = fpu + c_puct * p * sqrt_total
        else:
            score = child.value_sum / child.visits + c_puct * p * sqrt_total / (1 + child.visits)
        if score > best_score:
            best, best_score = m, score
    return best


def _backup(path: list, value_for, virtual: bool) -> None:
    """経路上の各ノードに, そのノードの手を指したプレイヤーから見た価値を加える (仮想損失を取り除く)"""
    for node in path:
        if virtual:
            node.value_sum += 1.0       # 仮想損失 (-1) を取り除く (訪問回数はそのまま1回として数える)
        node.value_sum += value_for(node.player)


try:
    from az._fast import select as _select
except ImportError:
    _select = _select_py
