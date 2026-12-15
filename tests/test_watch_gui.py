"""watch_gui.py (エージェント同士の対局を見る GUI) のテスト. 画面のテストは tkinter と画面が使えるときだけ行う"""
import time

import pytest

import pybl
from test_play_gui import root, tk_root, wait_until  # noqa: F401  (root, tk_root は fixture)
from watch_gui import WatchGame, agent_labels


def play_out(game: WatchGame) -> None:
    while not game.state.is_terminal:
        who = game.side
        move, elapsed = game.think()
        game.play(move, who, elapsed)


@pytest.mark.parametrize("first", ["1", "2"])
def test_play_to_end(first):
    game = WatchGame("random", "ab@depth=1", first, seed=3)
    assert (game.state.first_player == game.me) == (first == "1")
    play_out(game)
    assert not game.my_turn and not game.agent_turn and len(game.log) == game.state.move_count
    assert game.log[0][1] == ("you" if first == "1" else "agent")
    moves = {who: sum(1 for entry in game.log if entry[1] == who) for who in ("you", "agent")}
    for who, (agent, _) in game.players.items():        # それぞれの手番は, 指定したエージェントが考えている
        assert agent.move_count == moves[who]
    winner = {game.me: "random", game.opp: "ab"}.get(game.state.winner)
    assert winner is None or game.result_text().startswith(f"{winner} の勝ちです")


def test_same_seed_same_game():
    logs = []
    for _ in range(2):
        game = WatchGame("random", "random", "random", seed=11)
        play_out(game)
        logs.append([(who, move) for _, who, move, *_ in game.log])
    assert logs[0] == logs[1]


def test_invalid_arguments():
    for args in (("no_such_agent", "random"), ("random", "no_such_agent"), ("random", "random", "you")):
        with pytest.raises(ValueError):
            WatchGame(*args)


def test_agent_labels():
    def net(run, gen):
        return f"azp@checkpoint=runs/{run}/checkpoints/gen_{gen}.pt,device=cpu"
    assert agent_labels("abdeck", "ab") == ("abdeck", "ab")
    assert agent_labels("abdeck", "abdeck@depth=3") == ("abdeck [1]", "abdeck [2]")
    assert agent_labels(net("az11", "0100"), net("az11", "0050")) == ("azp (gen_0100)", "azp (gen_0050)")
    assert agent_labels(net("az11", "0100"), net("az8", "0100")) == ("azp (az11 gen_0100)", "azp (az8 gen_0100)")


def test_app_plays_by_itself(root):  # noqa: F811
    """操作しなくても終局まで進み, 結果を間隔の分だけ出してから, 次の対局が始まる"""
    from watch_gui import WatchApp
    app = WatchApp(root, "random", "random", "1", 7, delay=0)
    monitor = []
    wait_until(root, lambda: monitor.append(len(app.game.log)) or app.game.state.is_terminal, timeout=60)
    app.delay = 0.5
    assert app.game.error is None and len(app.game.log) == app.game.state.move_count
    assert all(b - a <= 1 for a, b in zip(monitor, monitor[1:]))        # 1 手ずつ表示する
    assert app.status.cget("text").splitlines()[0] == app.game.result_text().splitlines()[0]
    old, start = app.game, time.perf_counter()
    wait_until(root, lambda: app.game is not old)
    assert 0.3 <= time.perf_counter() - start < 1.0
    assert app.game_args == ("random", "random", "1", 8)        # シードは 1 つ進める
    wait_until(root, lambda: len(app.game.log) >= 2)
    assert app.game.log[0][1] == "you"


def test_app_pause_after_game(root):  # noqa: F811
    """終局後に一時停止すると次の対局は始まらず, 1 手進めると, 一時停止したまま次の対局になる"""
    from watch_gui import WatchApp
    app = WatchApp(root, "random", "random", "random", None, delay=0)
    wait_until(root, lambda: app.game.state.is_terminal, timeout=60)
    app.on_pause()
    old, end = app.game, time.time() + 0.5
    wait_until(root, lambda: time.time() > end)
    assert app.game is old and "一時停止中" in app.status.cget("text")
    app.on_step()
    wait_until(root, lambda: app.game is not old)
    end = time.time() + 0.5
    wait_until(root, lambda: time.time() > end)
    assert app.paused and not app.game.log and app.game_args[3] is None
    app.on_pause()
    wait_until(root, lambda: len(app.game.log) >= 2)


def test_app_waits_between_moves(root):  # noqa: F811
    from watch_gui import WatchApp
    app = WatchApp(root, "random", "random", "1", 7, delay=0.5)
    times = [time.perf_counter()]
    for n in range(1, 5):
        wait_until(root, lambda: len(app.game.log) >= n)
        times.append(time.perf_counter())
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert all(0.4 <= gap < 1.0 for gap in gaps), gaps


def test_app_pause_step_and_new_game(root):  # noqa: F811
    from watch_gui import WatchApp

    def run_for(seconds):
        end = time.time() + seconds
        wait_until(root, lambda: time.time() > end)

    app = WatchApp(root, "random", "random", "1", 7, delay=0.1)
    wait_until(root, lambda: len(app.game.log) >= 2)
    app.on_pause()
    count = len(app.game.log)
    run_for(0.6)
    assert len(app.game.log) == count and "一時停止中" in app.status.cget("text")
    app.on_step()
    run_for(0.6)
    assert len(app.game.log) == count + 1 and app.paused
    app.on_pause()
    wait_until(root, lambda: len(app.game.log) >= count + 3)

    old = app.game
    app.spec_vars[0].set("no_such_agent")               # 指定の誤りでは, 前の対局が続く
    app.on_new_game()
    assert app.game is old and "no_such_agent" in app.message.cget("text")
    app.on_pause()
    app.spec_vars[0].set("ab@depth=1")
    app.first_var.set("2 (上)")
    app.on_new_game()
    assert app.game is not old and not app.paused and app.game.my_label == "ab"
    wait_until(root, lambda: len(app.game.log) >= 2)
    assert [entry[1] for entry in app.game.log[:2]] == ["agent", "you"]


def test_app_stops_on_illegal_move(root, monkeypatch, capsys):  # noqa: F811
    from watch_gui import WatchApp
    app = WatchApp(root, "random", "random", "1", 7, delay=0)
    monkeypatch.setattr(app.game, "think", lambda: (pybl.PASS_MOVE, 0.0))
    wait_until(root, lambda: app.game.error is not None)
    assert "非合法手" in app.message.cget("text") and "エラー" in app.status.cget("text")
    assert "非合法手" in capsys.readouterr().out


def test_app_shows_both_hands(root):  # noqa: F811
    from watch_gui import WatchApp
    app = WatchApp(root, "random", "random", "1", 7, delay=60)
    root.update()
    texts = [app.canvas.itemcget(i, "text") for i in app.canvas.find_all() if app.canvas.type(i) == "text"]
    state = app.game.state
    ranks = [pybl.card_to_str(c)[1:] for p in (app.game.me, app.game.opp) for c in pybl.CardIterator(state.get_hand(p))]
    flags = [str(i + 1) for i in range(pybl.NUM_FLAGS)]
    assert sorted(t for t in texts if t.isdigit()) == sorted(ranks + flags)
