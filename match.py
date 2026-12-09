#!/usr/bin/env python3
"""エージェント同士を指定回数対戦させ, 成績を表示する.

使い方:
    python3 match.py 試合数 エージェント1 エージェント2 [--first {1,2,alt}] [--seed N] [--interval N] [--quiet] [-j N]

    python3 match.py 100 ab random                # 先手は交互 (既定)
    python3 match.py 100 ab random --first 1      # 常にエージェント1が先手
    python3 match.py 100 ab random --first 2      # 常にエージェント2が先手
    python3 match.py 100 ab ab --seed 0           # 同じ対局を再現できるようにする
    python3 match.py 100 ab dp -j 4               # 4試合ずつ並列に対戦させる (-j 0 で CPU のコア数)
    python3 match.py 100 ab dp --interval 10      # 10試合ごとに途中経過 (通算成績) を表示する
    python3 match.py 100 ab dp -j 8 --affinity 5555   # 論理プロセッサ 0,2,4,...,14 だけで実行する
    python3 match.py 4000 az@device=cuda azp@device=cuda -j 8 --batch 64   # 1プロセスで64試合ずつ同時に進める

複数の試合をまとめて評価する (--batch N. 省略時は, ネットワークを使うエージェントがいれば 32, いなければ 1):
    ネットワークを使うエージェント (az, azp, azb, azo) は, 1プロセスで N 試合を同時に進め, 各試合の評価の要求を
    まとめて1回でネットワークに渡す (GPU を効率よく使えるので速くなる). 他のエージェントはその場で手を選ぶ.
    エージェントのモジュールに 関数名_steps というジェネレータ版 (agent_az.az_move_steps など) があれば使われる.
    同じシードなら --batch の有無で対局は変わらない (評価の数値が, まとめ方によって変わらない限り).
    1手あたりの思考時間は, 自分の計算の時間と, まとめた評価の時間を局面数で割り振ったものの合計になる.

CPU アフィニティ (使う論理プロセッサの指定):
    環境変数 BL_AFFINITY に16進数のマスクを設定しておくと, 毎回自動で適用される (--affinity で上書き,
    --affinity none で無効). 並列実行の子プロセスにも引き継がれる. Windows と Linux で有効 (macOS では無視).
    例: Core i9-12900 で各 P コアの1スレッド目 (論理プロセッサ 0, 2, ..., 14) だけを使う場合は 5555

エージェントの指定:
    random                    agent_random.random_move
    ab                        agent_ab.alphabeta_move
    mon                       agent_mon.montecarlo_move
    ismcts                    agent_ismcts.ismcts_move
    root                      agent_root.root_ismcts_move
    dp                        agent_dp.deep_barca_move
    abdeck                    agent_abDeck.abdeck_move
    beam                      agent_beam.beam_move
    oracle                    agent_oracle.oracle_move (相手の手札と山札を見る完全情報 MCTS. 比較用)
    ismcts_eval               agent_ismcts_eval.ismcts_eval_move (打ち切り＋静的評価の ISMCTS)
    oracle_eval               agent_ismcts_eval.oracle_eval_move (打ち切り＋静的評価の完全情報 MCTS. 比較用)
    azp                       agent_az.az_policy_move (学習したネットワークの方策だけで手を選ぶ)
    az                        agent_az.az_move (学習したネットワークを使う ISMCTS)
    azb                       agent_az.az_belief_move (az と同じ探索で, 相手の手札を手札の予測ネットワークの確率で配る)
    モジュール名:関数名        例: agent_ab:alphabeta_move

エージェントの引数の指定 (エージェント名の後ろに @引数名=値 を付ける. 複数ある場合はカンマで区切る):
    abdeck@depth=3                    探索の深さを 3 にする
    abdeck@depth=3,num_samples=16     探索の深さを 3, 生成する局面の数を 16 にする
    mon@num_playouts=10000            プレイアウトの総数を 10000 にする
    beam@depth=4,num_samples=4,beam_width=5   ビームサーチの深さ・サンプル数・ビーム幅を指定する

エージェントは「局面を受け取って着手を返す関数」です. 公平のため, 手番のプレイヤーから見える情報
(pybl.Observation) のみを渡します. 関数が rng 引数を受け取る場合は, 試合ごとに random.Random を渡します.
ただし関数が state 引数を受け取る場合 (答えを見たエージェント oracle など) は, 比較実験のために
相手の手札と山札を含む本物の局面 (pybl.GameState) のコピーも渡します.
"""
import argparse
import ctypes
import importlib
import os
import inspect
import math
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import pybl

# 短い名前で指定できるエージェント
AGENTS = {
    "random": ("agent_random", "random_move"),
    "ab": ("agent_ab", "alphabeta_move"),
    "mon": ("agent_mon", "montecarlo_move"),
    "ismcts": ("agent_ismcts", "ismcts_move"),
    "root": ("agent_root", "root_ismcts_move"),
    "dp": ("agent_dp", "deep_barca_move"),
    "abdeck": ("agent_abDeck", "abdeck_move"),
    "beam": ("agent_beam", "beam_move"),
    "oracle": ("agent_oracle", "oracle_move"),
    "ismcts_eval": ("agent_ismcts_eval", "ismcts_eval_move"),
    "oracle_eval": ("agent_ismcts_eval", "oracle_eval_move"),
    "azp": ("agent_az", "az_policy_move"),
    "az": ("agent_az", "az_move"),
    "azb": ("agent_az", "az_belief_move"),
    "azo": ("agent_az", "az_oracle_move"),
}


@dataclass
class Agent:
    name: str
    func: object
    accepts_rng: bool
    accepts_state: bool = False                                     # 本物の局面を受け取るか (答えを見たエージェント用)
    kwargs: dict = field(default_factory=dict)                      # 着手のたびに関数へ渡す引数
    steps_func: object = None                                       # ジェネレータ版 (関数名_steps. 無ければ None)
    wins: int = 0
    losses: int = 0
    draws: int = 0
    first_record: list = field(default_factory=lambda: [0, 0, 0])   # 先手番での [勝ち, 負け, 引き分け]
    second_record: list = field(default_factory=lambda: [0, 0, 0])  # 後手番での [勝ち, 負け, 引き分け]
    move_count: int = 0
    think_time: float = 0.0

    def choose(self, obs: pybl.Observation, rng: random.Random, state: pybl.GameState | None = None):
        """着手を選ばせる. 関数が state 引数を受け取る場合に限り, 本物の局面のコピーを渡す"""
        extra = {}
        if self.accepts_rng:
            extra["rng"] = rng
        if self.accepts_state:
            extra["state"] = state.copy() if state is not None else None
        start = time.perf_counter()
        move = self.func(obs, **extra, **self.kwargs)
        self.think_time += time.perf_counter() - start
        self.move_count += 1
        return move

    def choose_steps(self, obs: pybl.Observation, rng: random.Random, state: pybl.GameState | None = None):
        """choose と同じ手を選ぶジェネレータ. ジェネレータ版があれば, その評価の要求 (評価器, (planes, scalars)) を
        yield する. 無ければ関数をその場で呼ぶ. 戻り値が着手 (思考時間と着手数はここでは数えない)"""
        extra = {}
        if self.accepts_rng:
            extra["rng"] = rng
        if self.accepts_state:
            extra["state"] = state.copy() if state is not None else None
        if self.steps_func is None:
            return self.func(obs, **extra, **self.kwargs)
        return (yield from self.steps_func(obs, **extra, **self.kwargs))

    def record(self, outcome: int, is_first: bool):
        """outcome: 0 = 勝ち, 1 = 負け, 2 = 引き分け"""
        (self.first_record if is_first else self.second_record)[outcome] += 1
        if outcome == 0:
            self.wins += 1
        elif outcome == 1:
            self.losses += 1
        else:
            self.draws += 1


def _parse_value(text: str):
    """引数の値を int, float, 文字列の順に解釈する"""
    for convert in (int, float):
        try:
            return convert(text)
        except ValueError:
            pass
    return text


def load_agent(spec: str) -> Agent:
    """エージェントの指定 (名前, モジュール名:関数名, 後ろに @引数名=値,... を付けてもよい) から Agent を作る"""
    target, _, params = spec.partition("@")
    kwargs = {}
    for item in filter(None, params.split(",")):
        key, eq, value = item.partition("=")
        if not eq or not key:
            raise SystemExit(f"エージェントの引数は 引数名=値 の形で指定してください: {item}")
        kwargs[key.strip()] = _parse_value(value.strip())

    module_name, sep, func_name = target.partition(":")
    if not sep:
        if target not in AGENTS:
            raise SystemExit(f"不明なエージェントです: {target} (指定できる名前: {', '.join(AGENTS)}, "
                             f"または モジュール名:関数名)")
        module_name, func_name = AGENTS[target]

    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as e:
        raise SystemExit(f"エージェントのモジュールを読み込めません: {module_name} ({e})")
    func = getattr(module, func_name, None)
    if not callable(func):
        raise SystemExit(f"{module_name} に関数 {func_name} がありません")

    parameters = inspect.signature(func).parameters
    reserved = ("obs", "rng", "state")     # match.py が渡す引数 (@ では指定できない)
    fixed = [key for key in kwargs if key in reserved]
    if fixed:
        raise SystemExit(f"引数 {', '.join(fixed)} は match.py が渡すため, @ では指定できません")
    unknown = [key for key in kwargs if key not in parameters]
    if unknown:
        accepted = [name for name in parameters if name not in reserved]
        raise SystemExit(f"{func_name} は引数 {', '.join(unknown)} を受け取りません "
                         f"(指定できる引数: {', '.join(accepted) or 'なし'})")
    steps_func = getattr(module, f"{func_name}_steps", None)
    return Agent(name=spec, func=func, accepts_rng="rng" in parameters, accepts_state="state" in parameters,
                 kwargs=kwargs, steps_func=steps_func if callable(steps_func) else None)


def play_game(agents: dict, state: pybl.GameState, rngs: dict) -> None:
    """agents, rngs はプレイヤー (pybl.FIRST / pybl.SECOND) -> Agent / random.Random"""
    while not state.is_terminal:
        player = state.side_to_move
        obs = state.observe(player)
        move = agents[player].choose(obs, rngs[player], state)
        if not state.is_legal(move):
            raise RuntimeError(f"{agents[player].name} が非合法手を返しました: {move!r} ({pybl.move_to_str(move)})\n{state}")
        state.play(move)


@dataclass
class GameTask:
    """1試合の条件. 並列実行のため, 別のプロセスに渡せる値だけを持つ"""
    index: int
    agent1_spec: str
    agent2_spec: str
    agent1_first: bool
    state_seed: int
    first_seed: int     # 先手のエージェントに渡す乱数のシード
    second_seed: int    # 後手のエージェントに渡す乱数のシード


@dataclass
class GameResult:
    index: int
    agent1_first: bool
    winner: int         # 1 = エージェント1の勝ち, 2 = エージェント2の勝ち, 0 = 引き分け
    move_count: int
    forced: bool
    think_time: tuple   # (エージェント1, エージェント2) の思考時間の合計 (秒)
    agent_moves: tuple  # (エージェント1, エージェント2) の着手数


# 各プロセスで読み込んだエージェント (エージェント1/2 の別ごとに1つ)
_loaded_agents = {}


def _agent_for(slot: int, spec: str) -> Agent:
    key = (slot, spec)
    if key not in _loaded_agents:
        _loaded_agents[key] = load_agent(spec)
    return _loaded_agents[key]


def run_game(task: GameTask) -> GameResult:
    """1試合を行い, 結果を返す (並列実行では別のプロセスで呼ばれる)"""
    agent1, agent2 = _agent_for(1, task.agent1_spec), _agent_for(2, task.agent2_spec)
    before = [(a.think_time, a.move_count) for a in (agent1, agent2)]

    state = pybl.GameState(seed=task.state_seed)
    first, second = state.first_player, pybl.to_opponent(state.first_player)
    agents = {first: agent1, second: agent2} if task.agent1_first else {first: agent2, second: agent1}
    rngs = {first: random.Random(task.first_seed), second: random.Random(task.second_seed)}
    play_game(agents, state, rngs)

    if state.winner == pybl.NULL_PLAYER:
        winner = 0
    else:
        winner = 1 if agents[state.winner] is agent1 else 2
    return GameResult(
        index=task.index, agent1_first=task.agent1_first, winner=winner, move_count=state.move_count,
        forced=bool(state.is_forced_termination),
        think_time=tuple(a.think_time - t for a, (t, _) in zip((agent1, agent2), before)),
        agent_moves=tuple(a.move_count - m for a, (_, m) in zip((agent1, agent2), before)),
    )


def _timed(steps, slot: int, times: list):
    """steps (Agent.choose_steps) を進めた時間 (yield で止まっている間を除く) を times[slot] に足しながら,
    評価の要求に slot を付けて (slot, 評価器, (planes, scalars)) として yield し直す. 戻り値は steps の戻り値"""
    start = time.perf_counter()
    try:
        evaluator, request = next(steps)
        while True:
            times[slot] += time.perf_counter() - start
            reply = yield slot, evaluator, request
            start = time.perf_counter()
            evaluator, request = steps.send(reply)
    except StopIteration as stop:
        times[slot] += time.perf_counter() - start
        return stop.value


def game_steps(task: GameTask):
    """run_game と同じ試合を, ネットワークの評価を外に任せるジェネレータとして行う.
    評価の要求を (0 = エージェント1 / 1 = エージェント2, 評価器, (planes, scalars)) として yield し,
    (方策のロジット, 価値) を send で受け取る. 戻り値は GameResult (思考時間は自分の計算の時間だけ)"""
    agent1, agent2 = _agent_for(1, task.agent1_spec), _agent_for(2, task.agent2_spec)
    state = pybl.GameState(seed=task.state_seed)
    first, second = state.first_player, pybl.to_opponent(state.first_player)
    agents = {first: agent1, second: agent2} if task.agent1_first else {first: agent2, second: agent1}
    rngs = {first: random.Random(task.first_seed), second: random.Random(task.second_seed)}
    times, moves = [0.0, 0.0], [0, 0]
    while not state.is_terminal:
        player = state.side_to_move
        agent = agents[player]
        slot = 0 if agent is agent1 else 1
        move = yield from _timed(agent.choose_steps(state.observe(player), rngs[player], state), slot, times)
        moves[slot] += 1
        if not state.is_legal(move):
            raise RuntimeError(f"{agent.name} が非合法手を返しました: {move!r} ({pybl.move_to_str(move)})\n{state}")
        state.play(move)

    if state.winner == pybl.NULL_PLAYER:
        winner = 0
    else:
        winner = 1 if agents[state.winner] is agent1 else 2
    return GameResult(index=task.index, agent1_first=task.agent1_first, winner=winner, move_count=state.move_count,
                      forced=bool(state.is_forced_termination), think_time=tuple(times), agent_moves=tuple(moves))


class _RunningGame:
    __slots__ = ("steps", "slot", "evaluator", "request", "reply", "eval_time")

    def __init__(self, task: GameTask):
        self.steps = game_steps(task)
        self.eval_time = [0.0, 0.0]     # まとめた評価の時間のうち, この試合の局面数の分
        self.reply = None

    def advance(self):
        """次の評価の要求まで進める. 試合が終われば GameResult (評価の時間を思考時間に足したもの), 続くなら None を返す"""
        try:
            if self.reply is None:
                self.slot, self.evaluator, self.request = next(self.steps)
            else:
                self.slot, self.evaluator, self.request = self.steps.send(self.reply)
        except StopIteration as stop:
            result = stop.value
            result.think_time = tuple(t + e for t, e in zip(result.think_time, self.eval_time))
            return result
        return None


def run_games_batched(tasks, concurrency: int):
    """tasks (GameTask) の試合を最大 concurrency 試合ずつ同時に進め, 終わった試合の GameResult を順に yield する.

    同時に進めている試合の評価の要求を評価器ごとにまとめ, 評価器を1回だけ呼ぶ. まとめた評価の時間は,
    要求した局面数に比例して各試合の要求したエージェントの思考時間に割り振る
    """
    import numpy as np
    tasks = iter(tasks)
    active = []
    exhausted = False
    while True:
        while not exhausted and len(active) < concurrency:
            task = next(tasks, None)
            if task is None:
                exhausted = True
                break
            game = _RunningGame(task)
            result = game.advance()
            if result is None:
                active.append(game)
            else:                       # 評価が1度も要らない試合 (ネットワークを使わないエージェント同士など)
                yield result
        if not active:
            return

        groups = {}
        for game in active:
            groups.setdefault(id(game.evaluator), (game.evaluator, []))[1].append(game)
        for evaluator, games in groups.values():
            sizes = [len(game.request[0]) for game in games]
            start = time.perf_counter()
            logits, values = evaluator(np.concatenate([game.request[0] for game in games]),
                                       np.concatenate([game.request[1] for game in games]))
            per_position = (time.perf_counter() - start) / sum(sizes)
            offset = 0
            for game, size in zip(games, sizes):
                game.reply = (logits[offset:offset + size], values[offset:offset + size])
                game.eval_time[game.slot] += per_position * size
                offset += size

        still = []
        for game in active:
            result = game.advance()
            if result is None:
                still.append(game)
            else:
                yield result
        active = still


def run_game_chunk(chunk: tuple) -> list:
    """chunk = (tasks, concurrency) の試合を run_games_batched で行い, 試合の番号順の GameResult のリストを返す
    (並列実行では別のプロセスで呼ばれる)"""
    tasks, concurrency = chunk
    return sorted(run_games_batched(tasks, concurrency), key=lambda result: result.index)


DEFAULT_BATCH = 32      # --batch を省略したときの, ネットワークを使うエージェントがいる場合の同時に進める試合数


def default_batch(*agents: Agent) -> int:
    """--batch を省略したときの同時に進める試合数: ジェネレータ版を持つ (ネットワークを使う) エージェントがいれば
    DEFAULT_BATCH, いなければ 1 (1試合ずつ行う. 1試合ごとに途中経過を表示できる)"""
    return DEFAULT_BATCH if any(agent.steps_func is not None for agent in agents) else 1


def make_chunks(tasks: list, jobs: int, batch: int) -> list:
    """--batch の試合を, 各プロセスに渡す塊 (tasks, 同時に進める試合数) に分ける.
    1つの塊は batch の 4 倍まで (終わった試合の代わりに次の試合を始めて, 同時に進める試合数を保つため).
    試合数が少なければ, 全てのプロセスに行き渡るように小さくする"""
    size = max(1, min(batch * 4, math.ceil(len(tasks) / max(jobs, 1))))
    return [(tasks[i:i + size], min(batch, size)) for i in range(0, len(tasks), size)]


def apply_cpu_affinity(spec: str | None) -> list | None:
    """CPU アフィニティ (このプロセスと子プロセスが使う論理プロセッサ) を設定し, 使う論理プロセッサの番号を返す.

    spec は16進数のマスク (例: "5555", "0x5555"). None や "none" なら何もしない.
    設定できない OS (macOS など) では警告を表示して無視する.
    """
    if not spec or spec.strip().lower() == "none":
        return None
    try:
        mask = int(spec.strip(), 16)
    except ValueError:
        raise SystemExit(f"CPU アフィニティは16進数のマスクで指定してください: {spec}")
    if mask <= 0:
        raise SystemExit(f"CPU アフィニティのマスクは0より大きい値を指定してください: {spec}")
    cpus = [i for i in range(mask.bit_length()) if mask >> i & 1]

    if sys.platform == "win32":
        # Windows では子プロセスが親プロセスのアフィニティを引き継ぐため, 並列実行のプロセスにも適用される
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        if not kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), mask):
            raise SystemExit(f"CPU アフィニティを設定できませんでした (マスク {spec}, エラー {ctypes.get_last_error()}). "
                             f"この PC に無い論理プロセッサを指定していないか確認してください")
    elif hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, cpus)
        except OSError as e:
            raise SystemExit(f"CPU アフィニティを設定できませんでした (マスク {spec}): {e}")
    else:
        print(f"この OS では CPU アフィニティを指定できないため, 指定 ({spec}) を無視します", file=sys.stderr)
        return None
    return cpus


def rate(wins: int, draws: int, games: int) -> str:
    return f"{(wins + 0.5 * draws) / games * 100:5.1f}%" if games else "   - "


def print_summary(agent1: Agent, agent2: Agent, games: int, total_moves: int, forced: int, elapsed: float):
    width = max(len(agent1.name), len(agent2.name), 8) + 2
    print(f"\n=== 結果 ({games} 試合, {elapsed:.1f} 秒) ===")
    print(f"{'':{width}} 勝ち  負け  引分  勝率 (引分は0.5勝)")
    for label, agent in (("1", agent1), ("2", agent2)):
        print(f"{label}: {agent.name:{width - 3}} {agent.wins:4d}  {agent.losses:4d}  {agent.draws:4d}  "
              f"{rate(agent.wins, agent.draws, games)}")

    print("\n先手番・後手番別の成績 (勝ち-負け-引分):")
    for label, agent in (("1", agent1), ("2", agent2)):
        f, s = agent.first_record, agent.second_record
        print(f"{label}: {agent.name:{width - 3}} 先手 {f[0]}-{f[1]}-{f[2]} ({rate(f[0], f[2], sum(f)).strip()})  "
              f"後手 {s[0]}-{s[1]}-{s[2]} ({rate(s[0], s[2], sum(s)).strip()})")

    print(f"\n平均手数: {total_moves / games:.1f}  /  両者連続パスによる強制終局: {forced} 試合")
    print("1手あたりの平均思考時間:")
    for label, agent in (("1", agent1), ("2", agent2)):
        average = agent.think_time / agent.move_count if agent.move_count else 0.0
        print(f"{label}: {agent.name:{width - 3}} {average * 1000:.2f} ms ({agent.move_count} 手)")


def main():
    parser = argparse.ArgumentParser(description="エージェント同士を指定回数対戦させる")
    parser.add_argument("games", type=int, help="試合数")
    parser.add_argument("agent1", help="エージェント1 (random, ab, mon, ismcts, root, dp, abdeck, beam, oracle, ismcts_eval, oracle_eval, azp, az, azb, または モジュール名:関数名. @引数名=値 で引数を指定)")
    parser.add_argument("agent2", help="エージェント2 (random, ab, mon, ismcts, root, dp, abdeck, beam, oracle, ismcts_eval, oracle_eval, azp, az, azb, または モジュール名:関数名. @引数名=値 で引数を指定)")
    parser.add_argument("--first", choices=["1", "2", "alt"], default="alt",
                        help="先手: 1 = エージェント1, 2 = エージェント2, alt = 交互 (既定, 1試合目はエージェント1が先手)")
    parser.add_argument("--seed", type=int, default=None, help="乱数シード (指定すると同じ対局を再現できる)")
    parser.add_argument("--interval", type=int, default=1,
                        help="途中経過を表示する間隔 (試合数). 既定は1 (1試合ごとに結果を表示), "
                             "2以上なら指定した試合数ごとに通算成績を表示する")
    parser.add_argument("--quiet", action="store_true", help="途中経過を表示しない")
    parser.add_argument("-j", "--jobs", type=int, default=1,
                        help="同時に行う試合数 (並列化数). 既定は1 (並列化しない), 0 で使える論理プロセッサの数")
    parser.add_argument("--affinity", default=os.environ.get("BL_AFFINITY"),
                        help="使う論理プロセッサを16進数のマスクで指定する (例: 5555). "
                             "省略時は環境変数 BL_AFFINITY の値. none で指定しない")
    parser.add_argument("--batch", type=int, default=0,
                        help="1プロセスで同時に進める試合数. 2以上なら, ネットワークを使うエージェントの評価を "
                             f"試合をまたいでまとめる. 0 (既定) なら, ネットワークを使うエージェントがいれば "
                             f"{DEFAULT_BATCH}, いなければ 1")
    args = parser.parse_args()

    if args.games <= 0:
        parser.error("試合数は1以上を指定してください")
    if args.jobs < 0:
        parser.error("並列化数は0以上を指定してください")
    if args.interval <= 0:
        parser.error("途中経過を表示する間隔は1以上を指定してください")
    if args.batch < 0:
        parser.error("同時に進める試合数は0以上を指定してください")
    # 並列実行のプロセスを作る前に設定する (子プロセスに引き継がれる)
    cpus = apply_cpu_affinity(args.affinity)
    if cpus is not None:
        print(f"CPU アフィニティ: 論理プロセッサ {', '.join(map(str, cpus))} を使用", flush=True)
    jobs = min(args.games, args.jobs or (len(cpus) if cpus else os.cpu_count()) or 1)

    # エージェントのモジュールをこのファイルと同じディレクトリから読み込めるようにする
    # (並列実行のプロセスにも sys.path が引き継がれる)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    agent1, agent2 = load_agent(args.agent1), load_agent(args.agent2)
    if agent1.name == agent2.name:
        agent1.name, agent2.name = f"{agent1.name}(1)", f"{agent2.name}(2)"
    batch = args.batch or default_batch(agent1, agent2)

    # 各試合の乱数のシードを先に決めておくことで, 並列化数によらず同じシードなら同じ結果になる
    master = random.Random(args.seed)
    tasks = []
    for game in range(args.games):
        state_seed = master.getrandbits(64)
        first_seed, second_seed = master.getrandbits(64), master.getrandbits(64)
        agent1_first = args.first == "1" or (args.first == "alt" and game % 2 == 0)
        tasks.append(GameTask(game, args.agent1, args.agent2, agent1_first, state_seed, first_seed, second_seed))

    if batch > 1:
        print(f"{jobs} プロセス × 同時 {batch} 試合で対戦させます (評価を試合をまたいでまとめる)", flush=True)
    elif jobs > 1:
        print(f"{jobs} 試合ずつ並列に対戦させます", flush=True)
    total_moves = forced = 0
    start = time.perf_counter()

    executor = ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else None
    try:
        # 試合の番号順に結果を受け取る (並列実行でも表示の順番は変わらない)
        if batch > 1:
            chunks = make_chunks(tasks, jobs, batch)
            batches = executor.map(run_game_chunk, chunks) if executor else map(run_game_chunk, chunks)
            results = (result for batch in batches for result in batch)
        else:
            results = executor.map(run_game, tasks) if executor else map(run_game, tasks)
        for result in results:
            total_moves += result.move_count
            forced += result.forced
            for slot, agent in ((1, agent1), (2, agent2)):
                outcome = 2 if result.winner == 0 else 0 if result.winner == slot else 1
                agent.record(outcome, is_first=result.agent1_first == (slot == 1))
                agent.think_time += result.think_time[slot - 1]
                agent.move_count += result.agent_moves[slot - 1]

            done = result.index + 1
            progress = f"{done:>{len(str(args.games))}}/{args.games}"
            if args.quiet:
                pass
            elif args.interval == 1:
                first_name = agent1.name if result.agent1_first else agent2.name
                winner = "引き分け" if result.winner == 0 else f"{(agent1, agent2)[result.winner - 1].name} の勝ち"
                print(f"{progress}  先手: {first_name:<12} {winner:<16} ({result.move_count} 手)", flush=True)
            elif done % args.interval == 0 or done == args.games:
                # 通算成績 (エージェント1から見た勝ち-負け-引分と勝率)
                print(f"{progress}  {agent1.name} {agent1.wins}勝 {agent1.losses}敗 {agent1.draws}分 "
                      f"({rate(agent1.wins, agent1.draws, done).strip()})  vs  {agent2.name}  "
                      f"[経過 {time.perf_counter() - start:.0f} 秒]", flush=True)
    finally:
        if executor:
            executor.shutdown(cancel_futures=True)

    print_summary(agent1, agent2, args.games, total_moves, forced, time.perf_counter() - start)


if __name__ == "__main__":
    main()
