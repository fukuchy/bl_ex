"""テスト用のエージェント: ネットワークの代わりに, 局面ごとに決まった値を返す評価器を使う ISMCTS
(match.py --batch のテストで, torch なしで試合をまたいだ評価のまとめ方を確かめる)"""
import numpy as np

import agent_az
from az import features as F
from az import mcts


class RowwiseEvaluator:
    """各局面の入力だけから (ロジット, 価値) を決める評価器 (まとめ方によらず同じ値になる). 呼び出しのバッチの大きさを記録する"""

    def __init__(self):
        self.batch_sizes = []

    def __call__(self, planes, scalars):
        self.batch_sizes.append(len(planes))
        flat = planes.reshape(len(planes), -1).astype(np.float32)
        logits = flat[:, :F.NUM_ACTIONS] * 0.5 - np.arange(F.NUM_ACTIONS, dtype=np.float32) * 0.003
        values = np.tanh(flat.sum(1) * 0.01 + scalars.sum(1) * 0.05 - 0.3).astype(np.float32)
        return logits, values


EVALUATOR = RowwiseEvaluator()


def fake_az_move(obs, num_simulations: int = 24, rng=None):
    return agent_az.run_agent_steps(fake_az_move_steps(obs, num_simulations, rng))


def fake_az_move_steps(obs, num_simulations: int = 24, rng=None):
    moves = agent_az._legal_moves(obs)
    if len(moves) == 1:
        return moves[0]
    steps = mcts.search_steps(obs, num_simulations=int(num_simulations), batch_size=4, fpu_reduction=0.2, rng=rng)
    result = yield from agent_az._tagged(steps, EVALUATOR)
    return agent_az._chosen_move(result, 0.0, rng)
