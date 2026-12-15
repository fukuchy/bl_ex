#!/usr/bin/env python3
"""エージェント同士のバトルライン (戦術カード無し) の対局を, 目で追える速さで自動で進めて GUI (tkinter) で見る.

画面は play_gui.py と同じ (play_gui.App を継承). エージェント1 が画面の下 (青), エージェント2 が上 (赤).
観戦用なので, 両者の手札の表を見せる.

使い方:
    python watch_gui.py [エージェント1] [エージェント2] [--first {1,2,random}] [--seed N] [--delay 秒]

    python watch_gui.py abdeck ab
    python watch_gui.py azp@checkpoint=runs/az11/checkpoints/gen_0100.pt abdeck --delay 2

エージェントの指定は match.py と同じ (省略時はどちらも abdeck). --delay は 1 手ごとの間隔 (省略時は 1.5 秒).
エージェントが間隔より長く考えたときは, 考え終わりしだい次の手を表示する.
終局すると, 結果を 1 手分の間隔だけ表示してから, 同じエージェントで次の対局を自動で始める.
--seed N を指定したときは, 次の対局のシードを N+1, N+2, ... とする (同じ対局を繰り返さないため).

操作:
    「一時停止」/ スペース    自動で進めるのを止める / 再開する
    「1 手進める」/ →         一時停止して 1 手だけ進める (終局後なら次の対局を始める)
    「間隔」                  1 手ごとの間隔を変える (対局の途中でも変えられる)
    「新しい対局」の欄で, エージェント・先手・シードを変えて対局し直せる.

エージェントに渡す情報は play_gui.py と同じ (自分から見える情報だけ. 画面に表を出していても相手の手札は渡さない).
"""
import argparse
import random
import time
from pathlib import Path

from match import AGENTS, load_agent
from play_gui import AGENT, BG, DEFAULT_AGENT, INK, MUTED, YOU, App, Game, agent_label, create_root

FIRST_CHOICES = ("1", "2", "random")
FIRST_LABELS = {"random": "ランダム", "1": "1 (下)", "2": "2 (上)"}
DEFAULT_DELAY = 1.5
DELAYS = (0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0)        # 「間隔」の選択肢 (秒)


def agent_labels(spec1: str, spec2: str) -> tuple:
    """画面に出す 2 つのエージェントの名前. 同じ名前になるときは, 実行の名前 (runs/az11/... の az11) か番号で区別する"""
    labels = agent_label(spec1), agent_label(spec2)
    if labels[0] != labels[1]:
        return labels
    runs = [_run_name(spec) for spec in (spec1, spec2)]
    if all(runs) and runs[0] != runs[1]:
        return tuple(label.replace("(", f"({run} ", 1) for label, run in zip(labels, runs))
    return f"{labels[0]} [1]", f"{labels[1]} [2]"


def _run_name(spec: str) -> str:
    """checkpoint=runs/az11/checkpoints/gen_0100.pt の az11 (この形でなければ空)"""
    for item in spec.partition("@")[2].split(","):
        key, _, value = item.partition("=")
        parents = Path(value.strip()).parents
        if key.strip() == "checkpoint" and len(parents) >= 2 and parents[0].name == "checkpoints":
            return parents[1].name
    return ""


class WatchGame(Game):
    """エージェント同士の 1 局. 記録での "you" がエージェント1, "agent" がエージェント2"""

    def __init__(self, spec1: str, spec2: str, first: str = "random", seed: int | None = None):
        if first not in FIRST_CHOICES:
            raise ValueError(f"先手の指定が不正です: {first}")
        super().__init__(spec2, {"1": "you", "2": "agent"}.get(first, first), seed)
        try:
            agent1 = load_agent(spec1)
        except SystemExit as e:
            raise ValueError(str(e)) from None
        self.my_label, self.label = agent_labels(spec1, spec2)
        self.my_win_text = f"{self.my_label} の勝ちです"
        rng1 = random.Random(self.agent_rng.getrandbits(64))
        self.players = {"you": (agent1, rng1), "agent": (self.agent, self.agent_rng)}

    @property
    def my_turn(self) -> bool:          # 人間の手番は無い
        return False

    @property
    def agent_turn(self) -> bool:
        return bool(not self.state.is_terminal and self.error is None)

    def think(self) -> tuple:
        agent, rng = self.players[self.side]
        before = agent.think_time
        move = agent.choose(self.state.observe(self.state.side_to_move), rng, self.state.copy())
        return move, agent.think_time - before


class WatchApp(App):
    """エージェント同士の対局を見るウィンドウ. 手は裏で先に考えさせておき, 前の手から delay 秒たったら盤面に出す"""

    open_hands = True
    highlight = ("you", "agent")
    result_note = "続けて次の対局を始めます"

    def __init__(self, root, spec1: str, spec2: str, first: str = "random", seed: int | None = None,
                 delay: float = DEFAULT_DELAY):
        self.delay = delay
        self.paused = False
        self.step = False               # 一時停止中に 1 手だけ進める
        self.pending = None             # 考え終わって, まだ盤面に出していない手 (着手, 思考時間, エラー)
        self.shown_at = 0.0             # 直前の手を盤面に出した時刻
        super().__init__(root, spec1, spec2, first, seed)
        # 名前の長さや状態で右の欄の幅が変わらないようにする
        for label in (self.status, self.info):
            label.configure(wraplength=round(310 * self.scale))

    # --- 右の欄 -----------------------------------------------------------------

    def build_controls(self, side) -> None:
        tk, ttk = self.tk, self.ttk
        row = tk.Frame(side, bg=BG)
        row.pack(fill="x")
        self.pause_button = ttk.Button(row, text="一時停止", command=self.on_pause, takefocus=False)
        self.step_button = ttk.Button(row, text="1 手進める", command=self.on_step, takefocus=False)
        self.pause_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.step_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        row.grid_columnconfigure((0, 1), weight=1, uniform="buttons")
        speed = tk.Frame(side, bg=BG)
        speed.pack(fill="x", pady=(8, 0))
        tk.Label(speed, text="間隔", font=self.font_small, bg=BG, fg=MUTED).pack(side="left")
        self.delay_var = tk.StringVar(value=f"{self.delay:g} 秒")
        box = ttk.Combobox(speed, textvariable=self.delay_var, values=[f"{d:g} 秒" for d in DELAYS],
                           state="readonly", width=8, font=self.font)
        box.pack(side="left", padx=(6, 0))
        box.bind("<<ComboboxSelected>>", self.on_delay)

    def update_controls(self) -> None:
        state = "normal" if self.game.error is None else "disabled"
        self.pause_button.configure(text="再開" if self.paused else "一時停止", state=state)
        self.step_button.configure(state=state)

    def build_new_game(self, box, spec1: str, spec2: str, first: str, seed: int | None) -> None:
        tk, ttk = self.tk, self.ttk
        self.spec_vars = []
        for k, (text, color, spec) in enumerate((("エージェント1 (下)", YOU, spec1), ("エージェント2 (上)", AGENT, spec2))):
            var = tk.StringVar(value=spec)
            tk.Label(box, text=text, font=self.font_small, bg=BG, fg=color, anchor="w").grid(
                row=2 * k, column=0, columnspan=4, sticky="w")
            ttk.Combobox(box, textvariable=var, values=list(AGENTS), font=self.font).grid(
                row=2 * k + 1, column=0, columnspan=4, sticky="ew", pady=(0, 6))
            self.spec_vars.append(var)
        tk.Label(box, text="先手", font=self.font_small, bg=BG, fg=MUTED).grid(row=4, column=0, sticky="w")
        self.first_var = tk.StringVar(value=FIRST_LABELS[first])
        ttk.Combobox(box, textvariable=self.first_var, values=list(FIRST_LABELS.values()), state="readonly",
                     width=8, font=self.font).grid(row=4, column=1, sticky="w", padx=(4, 12))
        tk.Label(box, text="シード", font=self.font_small, bg=BG, fg=MUTED).grid(row=4, column=2, sticky="w")
        self.seed_var = tk.StringVar(value="" if seed is None else str(seed))
        ttk.Entry(box, textvariable=self.seed_var, width=10, font=self.font).grid(row=4, column=3, sticky="ew",
                                                                                  padx=(4, 0))
        box.grid_columnconfigure(3, weight=1)
        ttk.Button(box, text="対局を始める", command=self.on_new_game, takefocus=False).grid(
            row=5, column=0, columnspan=4, sticky="ew", pady=(8, 0))

    # --- 対局の進行 -------------------------------------------------------------

    def make_game(self, spec1: str, spec2: str, first: str, seed: int | None) -> WatchGame:
        return WatchGame(spec1, spec2, first, seed)

    def start(self, *args) -> bool:
        if not super().start(*args):    # 指定の誤り (前の対局はそのまま続く)
            return False
        self.game_args = args
        self.step = False
        self.pending = None
        self.redraw()
        return True

    def next_game(self) -> None:
        """同じエージェントで次の対局を始める (一時停止はそのまま)"""
        spec1, spec2, first, seed = self.game_args
        self.start(spec1, spec2, first, None if seed is None else seed + 1)

    def advance(self) -> None:
        self.shown_at = time.perf_counter()
        super().advance()

    def receive(self, move, elapsed: float | None, error: str | None) -> None:
        """考え終わった手を取っておく (盤面に出すのは _poll)"""
        self.pending = (move, elapsed, error)

    def _poll(self) -> None:
        super()._poll()
        if self.game is None or self.game.error is not None:
            return
        if self.pending is not None and (self.due() or self.pending[2] is not None):    # エラーはすぐに知らせる
            pending, self.pending, self.step = self.pending, None, False
            super().receive(*pending)
        elif self.game.state.is_terminal and self.due():
            self.next_game()
        else:
            self.update_status()

    def due(self) -> bool:
        """次の手 (終局後は次の対局) に進んでよいか"""
        return self.step or (not self.paused and time.perf_counter() - self.shown_at >= self.delay)

    # --- 入力 -------------------------------------------------------------------

    def on_pause(self) -> None:
        if self.game.error is None:
            self.paused = not self.paused
            self.step = False
            self.update_controls()
            self.update_status()

    def on_step(self) -> None:
        if self.game.error is None:
            self.paused = self.step = True
            self.update_controls()
            self.update_status()

    def on_delay(self, _event=None) -> None:
        self.delay = float(self.delay_var.get().split()[0])
        self.root.focus_set()           # スペースと → を, 選択欄ではなく対局の操作に使えるように戻す

    def on_key(self, event) -> None:
        if isinstance(event.widget, (self.tk.Entry, self.ttk.Entry)):
            return
        if event.keysym == "space":
            self.on_pause()
        elif event.keysym == "Right":
            self.on_step()

    def on_new_game(self) -> None:
        text = self.seed_var.get().strip()
        try:
            seed = int(text) if text else None
        except ValueError:
            self.message.configure(text="シードは整数で指定してください")
            return
        first = {label: key for key, label in FIRST_LABELS.items()}[self.first_var.get()]
        spec1, spec2 = (var.get().strip() or DEFAULT_AGENT for var in self.spec_vars)
        self.root.focus_set()
        if self.start(spec1, spec2, first, seed):
            self.paused = False
            self.update_controls()
            self.update_status()

    # --- 描画 -------------------------------------------------------------------

    def update_status(self) -> None:
        """1 行目に手番 (または結果), 2 行目に進み具合. 行数を変えず, 下の部品が上下に動かないようにする"""
        game = self.game
        color = INK
        now = time.perf_counter()
        wait = f"{max(0.0, self.delay - (now - self.shown_at)):.1f} 秒"
        if game.error:
            text = "エラーで止まりました\n"
        elif game.state.is_terminal:
            text = game.result_text().splitlines()[0] + "\n" + ("一時停止中" if self.paused else f"次の対局まで {wait}")
        else:
            if self.pending is None and self.thinking_since is not None:
                detail = f"考えています… {now - self.thinking_since:.1f} 秒"
            else:
                detail = f"次の手まで {wait}"
            text = f"{game.name(game.side)} の番\n" + ("一時停止中" if self.paused else detail)
            color = YOU if game.side == "you" else AGENT
        self.status.configure(text=text, fg=color)


def _delay(text: str) -> float:
    value = float(text)
    if not 0 <= value < float("inf"):
        raise argparse.ArgumentTypeError("0 以上の秒数を指定してください")
    return value


def main():
    parser = argparse.ArgumentParser(description="エージェント同士のバトルラインの対局を, 目で追える速さで GUI で見る")
    names = f"{', '.join(AGENTS)}, または モジュール名:関数名. @引数名=値 で引数を指定"
    parser.add_argument("agent1", nargs="?", default=DEFAULT_AGENT, help=f"エージェント1 (画面の下. {names})")
    parser.add_argument("agent2", nargs="?", default=DEFAULT_AGENT, help="エージェント2 (画面の上. 指定は同じ)")
    parser.add_argument("--first", choices=FIRST_CHOICES, default="random", help="先手 (既定はランダム)")
    parser.add_argument("--seed", type=int, default=None, help="乱数シード (配札とエージェントの乱数を固定する)")
    parser.add_argument("--delay", type=_delay, default=DEFAULT_DELAY,
                        help=f"1 手ごとの間隔 (秒. 既定は {DEFAULT_DELAY:g})")
    args = parser.parse_args()

    for spec in (args.agent1, args.agent2):     # ウィンドウを開く前に, 指定の誤りを知らせる (誤りなら SystemExit)
        load_agent(spec)
    root = create_root()
    WatchApp(root, args.agent1, args.agent2, args.first, args.seed, args.delay)
    root.mainloop()


if __name__ == "__main__":
    main()
