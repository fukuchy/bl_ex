"""学習したネットワーク (az/model.py) で着手を選ぶエージェント.

az_move (match.py では az): ネットワークを使う ISMCTS (az/mcts.py, AlphaZero 型) で探索して手を選ぶ
    opponent=policy: 相手の手番では木の統計を使わず, ネットワークの方策から手を抽選する (相手は自分の手札を知って指す)
    num_worlds=K (K > 0): PIMC. 見えないカードの配り方を K 通り作り, 配り方ごとに別の木で探索して結果を合計する
az_policy_move (azp): 探索を行わず, ネットワークの方策だけで手を選ぶ
az_belief_move (azb): az_move と同じ探索で, 見えないカードを一様に配り直す代わりに,
    手札の予測ネットワーク (az/hand_predict.py) の確率で相手の手札を選んで配り直す
az_oracle_move (azo): 診断用. az_move と同じ探索で, 決定化の代わりに本当の相手の手札 (reveal=all なら山札の順番も) を使う

各関数には, ネットワークの評価を外に任せるジェネレータ版 (az_move_steps など) もある. match.py --batch で
複数の試合の評価をまとめて GPU で行うのに使う (match.run_games_batched)

実行時の指定 (match.py / play_vs_agent.py):
    python3 match.py 400 az abdeck -j 8
    python3 match.py 400 az@checkpoint=checkpoints/pretrain.pt,num_simulations=400,c_puct=2.0 abdeck -j 8
    python3 match.py 400 az@fpu_reduction=0.2,c_puct=1.0 az -j 8
    python3 match.py 400 az@device=cuda abdeck -j 8         # 推論を GPU で行う (auto なら GPU があれば cuda)
    python3 match.py 4000 az@opponent=policy,device=cuda azp@device=cuda -j 8     # 相手は方策で指す探索
    python3 match.py 4000 az@num_worlds=8,device=cuda azp@device=cuda -j 8        # PIMC (8 通りの配り方)
    python3 match.py 400 azp random -j 8
    python3 match.py 400 azo@checkpoint=checkpoints/pretrain.pt,device=cuda az@checkpoint=checkpoints/pretrain.pt,device=cuda -j 8
    python3 match.py 400 azp@checkpoint=checkpoints/pretrain.pt,temperature=0.5 abdeck -j 8
    python3 match.py 4000 azb@checkpoint=net.pt,hand_checkpoint=runs/hand/hand.pt,device=cuda az@checkpoint=net.pt,device=cuda -j 8

使い方:
    import pybl
    from agent_az import az_policy_move

    state = pybl.GameState()
    move = az_policy_move(state.observe(state.side_to_move), checkpoint="checkpoints/pretrain.pt")
    state.play(move)
"""
import random
from pathlib import Path

import numpy as np

import pybl
from az import features as F

CHECKPOINT = "checkpoints/pretrain.pt"      # 既定のチェックポイント (bl_ex のディレクトリからの相対パスでもよい)
NUM_SIMULATIONS = 200                       # az_move の1手あたりのシミュレーションの回数
C_PUCT = 1.5                                # az_move の PUCT の探索係数
BATCH_SIZE = 16                             # az_move でまとめてネットワークで評価する葉の数

_default_rng = random.Random()
_models = {}


def _device(device: str) -> str:
    """推論に使う装置. auto なら GPU (cuda) があれば cuda, 無ければ cpu"""
    if device == "auto":
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _load(checkpoint: str, device: str = "cpu"):
    """チェックポイントを読み込む (プロセスと装置ごとに1回だけ). 対戦の並列実行を妨げないよう CPU では1スレッドで動かす"""
    path = Path(checkpoint)
    if not path.is_absolute() and not path.exists():
        path = Path(__file__).resolve().parent / path
    key = (str(path), device)
    if key not in _models:
        import torch
        from az.model import load_checkpoint
        torch.set_num_threads(1)
        _models[key] = load_checkpoint(path, device=device)[0]
    return _models[key]


def run_agent_steps(steps):
    """*_steps のジェネレータを, 要求に付いた評価器で評価しながら最後まで進め, その戻り値 (着手) を返す"""
    try:
        evaluator, request = next(steps)
        while True:
            evaluator, request = steps.send(evaluator(*request))
    except StopIteration as stop:
        return stop.value


def _tagged(steps, evaluator):
    """評価の要求 (planes, scalars) を出すジェネレータ (az.mcts.search_steps など) の要求に, 使う評価器を付けて
    (evaluator, (planes, scalars)) として yield し直す. 戻り値は steps の戻り値"""
    try:
        request = next(steps)
        while True:
            request = steps.send((yield evaluator, request))
    except StopIteration as stop:
        return stop.value


def _legal_moves(obs: pybl.Observation) -> list:
    if not isinstance(obs, pybl.Observation):
        raise TypeError("obs must be a pybl.Observation (use GameState.observe())")
    moves = obs.get_legal_moves()
    if len(moves) == 0:
        if obs.is_terminal:
            raise ValueError("the game is already over")
        raise ValueError("it is not the observing player's turn")
    return moves


def _search_kwargs(num_simulations, c_puct, batch_size, fpu, fpu_reduction, rng) -> dict:
    return dict(num_simulations=int(num_simulations), c_puct=float(c_puct), batch_size=int(batch_size),
                fpu=float(fpu), fpu_reduction=None if fpu_reduction is None else float(fpu_reduction), rng=rng)


def _chosen_move(result, temperature, rng):
    if len(result.moves) == 1:
        return pybl.Move(result.moves[0])
    return pybl.Move(result.sample_move(float(temperature), rng))


def az_policy_move(obs: pybl.Observation, checkpoint: str = CHECKPOINT, temperature: float = 0.0,
                   device: str = "cpu", rng: random.Random | None = None):
    """obs (手番のプレイヤーから見える情報) をもとに, ネットワークの方策だけで着手を選んで返す.

    checkpoint: 学習したネットワークのファイル
    temperature: 0 なら方策の確率が最大の手, 正なら確率^(1/temperature) に比例した確率で手を選ぶ
    device: 推論に使う装置 (cpu / cuda / auto. auto なら GPU があれば cuda. cuda では半精度で推論する)
    rng: random.Random を渡すと, temperature > 0 のときの手の選択にその乱数を使う

    置ける場所が無い場合は pybl.PASS_MOVE を返す. 終局している場合は ValueError を送出する.
    """
    return run_agent_steps(az_policy_move_steps(obs, checkpoint, temperature, device, rng))


def az_policy_move_steps(obs: pybl.Observation, checkpoint: str = CHECKPOINT, temperature: float = 0.0,
                         device: str = "cpu", rng: random.Random | None = None):
    """az_policy_move と同じ手を, ネットワークの評価を外に任せるジェネレータとして選ぶ.

    評価の要求を (評価器, (planes, scalars)) として yield し, (方策のロジット, 価値) を send で受け取る.
    戻り値が着手. match.py --batch で複数の試合の評価をまとめるのに使う (az_move_steps なども同じ形式)
    """
    moves = _legal_moves(obs)
    if len(moves) == 1:
        return moves[0]
    evaluator = _evaluator(checkpoint, _device(device))
    planes, scalars = F.encode(obs)
    logits, _ = yield evaluator, (planes[None], scalars[None])
    x = logits[0][moves].astype(np.float64)
    probs = np.exp(x - x.max())
    probs /= probs.sum()
    if temperature <= 0:
        return moves[int(np.argmax(probs))]
    weights = probs ** (1.0 / temperature)
    return moves[(rng or _default_rng).choices(range(len(moves)), weights=weights)[0]]


def az_move(obs: pybl.Observation, checkpoint: str = CHECKPOINT, num_simulations: int = NUM_SIMULATIONS,
            c_puct: float = C_PUCT, batch_size: int = BATCH_SIZE, fpu: float = 0.0,
            fpu_reduction: float | None = None, temperature: float = 0.0, device: str = "cpu",
            opponent: str = "tree", num_worlds: int = 0, world: str = "hand", rng: random.Random | None = None):
    """obs (手番のプレイヤーから見える情報) をもとに, ネットワークを使う ISMCTS で着手を選んで返す.

    checkpoint: 学習したネットワークのファイル
    num_simulations: 1手あたりのシミュレーションの回数
    c_puct: PUCT の探索係数
    batch_size: まとめてネットワークで評価する葉の数
    fpu: 未訪問の手の Q の値
    fpu_reduction: 指定すると, 未訪問の手の Q を 訪問済みの手の平均価値 − fpu_reduction × √(訪問済みの手の事前確率の合計) にする
    temperature: 0 なら訪問回数が最大の手, 正なら訪問回数^(1/temperature) に比例した確率で手を選ぶ
    device: 推論に使う装置 (cpu / cuda / auto. auto なら GPU があれば cuda. cuda では半精度で推論する)
    opponent: 相手の手番の手の選び方. tree なら PUCT (既定), policy なら そのシミュレーションの局面での
              ネットワークの方策から抽選する
    num_worlds: 0 なら ISMCTS (既定). 正なら PIMC: 見えないカードの配り方を num_worlds 通り作り, 配り方ごとに
                別の木で探索して訪問回数を合計する (シミュレーションの回数は木に均等に分ける)
    world: PIMC で 1 本の木の中で固定するもの. hand なら相手の手札だけ (山札の順番はシミュレーションごとにランダム),
           all なら山札の順番も
    rng: random.Random を渡すと, 探索と手の選択の全ての乱数をそこから作る (同じシードなら同じ手を返す)

    置ける場所が無い場合は pybl.PASS_MOVE を返す. 終局している場合は ValueError を送出する.
    """
    return run_agent_steps(az_move_steps(obs, checkpoint, num_simulations, c_puct, batch_size, fpu, fpu_reduction,
                                         temperature, device, opponent, num_worlds, world, rng))


def az_move_steps(obs: pybl.Observation, checkpoint: str = CHECKPOINT, num_simulations: int = NUM_SIMULATIONS,
                  c_puct: float = C_PUCT, batch_size: int = BATCH_SIZE, fpu: float = 0.0,
                  fpu_reduction: float | None = None, temperature: float = 0.0, device: str = "cpu",
                  opponent: str = "tree", num_worlds: int = 0, world: str = "hand",
                  rng: random.Random | None = None):
    """az_move と同じ手を, ネットワークの評価を外に任せるジェネレータとして選ぶ (形式は az_policy_move_steps と同じ)"""
    moves = _legal_moves(obs)
    if len(moves) == 1:
        return moves[0]
    from az.mcts import pimc_search_steps, search_steps
    rng = rng or _default_rng
    evaluator = _evaluator(checkpoint, _device(device))
    kwargs = _search_kwargs(num_simulations, c_puct, batch_size, fpu, fpu_reduction, rng)
    kwargs["opponent"] = str(opponent)
    if int(num_worlds) > 0:
        steps = pimc_search_steps(obs, num_worlds=int(num_worlds), world=str(world), **kwargs)
    else:
        steps = search_steps(obs, **kwargs)
    result = yield from _tagged(steps, evaluator)
    return _chosen_move(result, temperature, rng)


_evaluators = {}
_hand_models = {}


def _evaluator(checkpoint: str, device: str):
    evaluator = _evaluators.get((checkpoint, device))
    if evaluator is None:
        from az.mcts import NetworkEvaluator
        evaluator = _evaluators[(checkpoint, device)] = NetworkEvaluator(_load(checkpoint, device), device)
    return evaluator


def _load_hand(checkpoint: str, device: str):
    """手札の予測ネットワークを読み込む (プロセスと装置ごとに1回だけ)"""
    path = Path(checkpoint)
    if not path.is_absolute() and not path.exists():
        path = Path(__file__).resolve().parent / path
    key = (str(path), device)
    if key not in _hand_models:
        import torch
        from az.hand_predict import load_hand_model
        torch.set_num_threads(1)
        _hand_models[key] = load_hand_model(path, device=device)
    return _hand_models[key]


def az_belief_move(obs: pybl.Observation, hand_checkpoint: str, checkpoint: str = CHECKPOINT,
                   num_simulations: int = NUM_SIMULATIONS, c_puct: float = C_PUCT, batch_size: int = BATCH_SIZE,
                   fpu: float = 0.0, fpu_reduction: float | None = None, temperature: float = 0.0,
                   device: str = "cpu", rng: random.Random | None = None):
    """az_move と同じ探索で, 相手の手札を手札の予測ネットワークの確率で選んで配り直して, 着手を選んで返す.

    1 手ごとに, 見えないカードのそれぞれが相手の手札にある確率を hand_checkpoint のネットワークで 1 回だけ求め,
    シミュレーションごとにその確率で相手の手札を選ぶ (az.mcts.HandSampler). 残りの見えないカードは山札にする.
    hand_checkpoint: python -m az.hand_predict ... --out で保存した手札の予測ネットワーク
    その他の引数は az_move と同じ
    """
    return run_agent_steps(az_belief_move_steps(obs, hand_checkpoint, checkpoint, num_simulations, c_puct,
                                                batch_size, fpu, fpu_reduction, temperature, device, rng))


def az_belief_move_steps(obs: pybl.Observation, hand_checkpoint: str, checkpoint: str = CHECKPOINT,
                         num_simulations: int = NUM_SIMULATIONS, c_puct: float = C_PUCT,
                         batch_size: int = BATCH_SIZE, fpu: float = 0.0, fpu_reduction: float | None = None,
                         temperature: float = 0.0, device: str = "cpu", rng: random.Random | None = None):
    """az_belief_move と同じ手を, ネットワークの評価を外に任せるジェネレータとして選ぶ
    (手札の予測ネットワークの評価はまとめずに, その場で行う)"""
    moves = _legal_moves(obs)
    if len(moves) == 1:
        return moves[0]
    from az.hand_predict import predict_hand
    from az.mcts import belief_world_sampler, search_steps
    rng = rng or _default_rng
    device = _device(device)
    evaluator = _evaluator(checkpoint, device)
    probs = predict_hand(_load_hand(hand_checkpoint, device), obs, device=device)
    steps = search_steps(obs, **_search_kwargs(num_simulations, c_puct, batch_size, fpu, fpu_reduction, rng),
                         sample_world=belief_world_sampler(obs, probs, rng))
    result = yield from _tagged(steps, evaluator)
    return _chosen_move(result, temperature, rng)


def az_oracle_move(obs: pybl.Observation, state: pybl.GameState, reveal: str = "hand", checkpoint: str = CHECKPOINT,
                   num_simulations: int = NUM_SIMULATIONS, c_puct: float = C_PUCT, batch_size: int = BATCH_SIZE,
                   fpu: float = 0.0, fpu_reduction: float | None = None, temperature: float = 0.0,
                   device: str = "cpu", rng: random.Random | None = None):
    """診断用: az_move と同じ探索で, 見えないカードを配り直す代わりに本当の局面 state の情報を使って手を選ぶ.

    「相手の手札が分かっていたら, どれだけ強くなるか」(決定化を改善する余地の上限) を測るためのもので, ずるをする.
    reveal: hand なら相手の手札だけ本当のものを使い, 山札の順番はシミュレーションごとにランダムにする.
            all なら山札の順番も含めて本当の局面を使う
    state: 本当の局面 (match.py が写しを渡す). その他の引数は az_move と同じ
    """
    return run_agent_steps(az_oracle_move_steps(obs, state, reveal, checkpoint, num_simulations, c_puct,
                                                batch_size, fpu, fpu_reduction, temperature, device, rng))


def az_oracle_move_steps(obs: pybl.Observation, state: pybl.GameState, reveal: str = "hand",
                         checkpoint: str = CHECKPOINT, num_simulations: int = NUM_SIMULATIONS,
                         c_puct: float = C_PUCT, batch_size: int = BATCH_SIZE, fpu: float = 0.0,
                         fpu_reduction: float | None = None, temperature: float = 0.0, device: str = "cpu",
                         rng: random.Random | None = None):
    """az_oracle_move と同じ手を, ネットワークの評価を外に任せるジェネレータとして選ぶ"""
    if not isinstance(obs, pybl.Observation):
        raise TypeError("obs must be a pybl.Observation (use GameState.observe())")
    if state.observe(obs.player) != obs:
        raise ValueError("state does not match obs")
    moves = _legal_moves(obs)
    if len(moves) == 1:
        return moves[0]
    from az.mcts import revealed_world_sampler, search_steps
    rng = rng or _default_rng
    evaluator = _evaluator(checkpoint, _device(device))
    steps = search_steps(obs, **_search_kwargs(num_simulations, c_puct, batch_size, fpu, fpu_reduction, rng),
                         sample_world=revealed_world_sampler(state, str(reveal)))
    result = yield from _tagged(steps, evaluator)
    return _chosen_move(result, temperature, rng)
