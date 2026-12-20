"""AlphaZero 型の強化学習のループ (自己対戦 → 学習 → 評価) を繰り返す.

1世代の流れ:
    1. 自己対戦: 最も強いネットワーク (best) と ISMCTS で games 局を行い, data/gen_XXXX に保存する
    2. 学習: 最新のネットワークから, 直近 window 世代分の自己対戦のデータで学習し, checkpoints/gen_XXXX.pt に保存する
       (学習は別のプロセスで行う. 学習で使った GPU のメモリを, プロセスの終了とともに全て解放するため.
        同じプロセスで学習すると PyTorch が確保したメモリが残り, 次の自己対戦で GPU のメモリが足りなくなる)
    3. ゲーティング: 新しいネットワークと best を gate_games 試合対戦させ, 勝率が gate_threshold 以上なら best を更新する
       (gate_threshold が 0 なら対戦せずに常に更新する)
       best_patience 世代続けて best が更新されなければ, ゲーティングの結果によらず新しいネットワークを best にする
       (best が古いまま止まり, 自己対戦のデータが変わらなくなるのを防ぐ. 0 なら強制しない)
    4. 既存のエージェントとの比較: eval_every 世代ごとに, best を eval_agents と対戦させる
    5. (--fpu-auto のとき) fpu_reduction の調節: 自己対戦で「探索で選んだ手がネットワークの最善手と同じだった割合」
       (prior_agree) を測り, fpu_target ± fpu_band より大きければ fpu_reduction を fpu_step 下げ (探索を広げる),
       小さければ上げる (探索を絞る). 範囲は fpu_min〜fpu_max. 新しい値は次の世代の自己対戦・ゲーティング・評価から使う
    oracle guiding (--oracle-schedule, az14): 世代 g の自己対戦で, 1局の始めにカードを1枚ずつ確率 v(g) で公開する
       (公開されたカードの場所は両方のプレイヤーが知っている. selfplay.py). v(g) は oracle_generations 世代かけて 1 → 0 に
       下げ, それ以降は 0. ネットワークは最初に az.model.with_oracle で公開カードの入力を足す (0 で初期化).
       ゲーティングの対戦は公開なしで行うので, 自己対戦の条件と合わない. そのためゲーティングは行わない (常に更新).
       既存のエージェントとの比較は公開なしで行う
    ゲーティングと比較の対戦の az は, 自己対戦と同じ探索の設定 (c_puct, batch_size, fpu, fpu_reduction) を使う
    eval_agents には match.py と同じ指定を書ける (例: abdeck az@checkpoint=runs/az4/checkpoints/gen_0005.pt,c_puct=1.0)

    python -m az.loop --run runs/az1 --init checkpoints/pretrain.pt --iterations 20 --games 500

途中で止めても, 同じ --run を指定すれば続きから再開する (状態は runs/<名前>/state.json, 結果は log.csv).
CPU アフィニティは match.py と同じく, 環境変数 BL_AFFINITY (または --affinity) で指定できる.
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # bl_ex のディレクトリ

from az import selfplay  # noqa: E402
from az.evaluate import evaluate, format_result  # noqa: E402


def _log(run: Path, text: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
    print(line, flush=True)
    with open(run / "loop.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _gpu_memory() -> str | None:
    """nvidia-smi で GPU のメモリの使用量を調べる (このプロセスでは CUDA を使わない). 調べられなければ None"""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        used, total = out.stdout.strip().splitlines()[0].split(",")
        return f"{int(used)} / {int(total)} MiB"
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def _train(task: dict) -> dict:
    """1世代分の学習 (別のプロセスで呼ばれる). 学習したネットワークを task["out"] に保存し, 損失を返す"""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from az.model import load_checkpoint, with_hand_head, with_oracle
    from az.train import fit, load_dataset
    run = Path(task["run"])
    model, _ = load_checkpoint(task["init"], device="cpu")
    hand_weight = task.get("hand_weight", 0.0)
    if hand_weight > 0 and not model.config.get("hand_head"):
        _log(run, "相手の手札の補助の出力をネットワークに加える (0 で初期化. 方策と価値の出力は変わらない)")
        model = with_hand_head(model)
    if task.get("oracle") and not model.config.get("oracle"):
        _log(run, "oracle の入力 (公開カード) をネットワークに加える (0 で初期化. 出力は変わらない)")
        model = with_oracle(model)
    result = fit(model, load_dataset(task["data"]), out=task["out"], epochs=task["epochs"],
                 batch_size=task["batch_size"], lr=task["lr"], weight_decay=task["weight_decay"],
                 value_weight=task["value_weight"], q_weight=task["q_weight"], hand_weight=hand_weight,
                 device=task["device"],
                 amp=task.get("amp", False), seed=task["generation"], keep_best=False, log=lambda text: _log(run, text), kind="selfplay",
                 generation=task["generation"], data=task["data"])
    return {"train_loss": float(result["train_loss"]), "val": result["val"]}


def _train_in_subprocess(task: dict) -> dict:
    """_train を別のプロセスで実行する. プロセスが終わると, 学習で使った GPU のメモリが全て解放される"""
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as executor:
        return executor.submit(_train, task).result()


def _az_spec(checkpoint: Path, config: dict, simulations: int, device: str = "cpu") -> str:
    """対戦に使う az の指定. 探索の設定 (c_puct, batch_size, fpu, fpu_reduction) は自己対戦と同じにする
    (ノイズと温度は使わない)"""
    spec = (f"az@checkpoint={checkpoint},num_simulations={simulations},c_puct={config['c_puct']},"
            f"batch_size={config['batch_size']},fpu={config['fpu']},device={device}")
    if config.get("fpu_reduction") is not None:
        spec += f",fpu_reduction={config['fpu_reduction']}"
    return spec


def _append_csv(path: Path, row: dict) -> None:
    """row を CSV に追記する. 列が既存の見出しと違えば, 列を合わせて書き直す (無い値は空欄)"""
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            old_fields = list(reader.fieldnames or [])
            if old_fields != list(row):
                rows = list(reader)
                fields = list(row) + [k for k in old_fields if k not in row]
                with open(path, "w", newline="", encoding="utf-8") as out:
                    writer = csv.DictWriter(out, fieldnames=fields, restval="")
                    writer.writeheader()
                    writer.writerows(rows + [row])
                return
    exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def adjust_fpu_reduction(current: float, agree: float, target: float, band: float, step: float,
                         low: float, high: float) -> float:
    """自己対戦の prior_agree (探索で選んだ手がネットワークの最善手と同じ割合) から次の fpu_reduction を決める.

    探索がネットワークの手をなぞるだけ (agree が大きい) なら fpu_reduction を下げて未訪問の手を調べやすくし,
    探索がネットワークの手を覆しすぎる (agree が小さい) なら上げて事前確率の高い手に絞る
    """
    if agree > target + band:
        current -= step
    elif agree < target - band:
        current += step
    return round(min(max(current, low), high), 6)


ORACLE_SCHEDULES = ("off", "log", "log-late", "linear")


def oracle_visible(schedule: str, gen: int, generations: int) -> float:
    """oracle guiding の世代 gen (1 から) の見える割合 v. generations 世代目で 0 になり, それ以降も 0.

    log:      v = 1 - ln(g) / ln(G)        (最初に早く減り, 後半はほとんど見えない)
    log-late: v = ln(G + 1 - g) / ln(G)    (前半はほとんど見え, 最後に早く減る)
    linear:   v = (G - g) / (G - 1)
    off:      常に 0 (公開しない)
    """
    if schedule not in ORACLE_SCHEDULES:
        raise ValueError(f"schedule must be one of {ORACLE_SCHEDULES}: {schedule}")
    if schedule == "off" or gen >= generations or generations <= 1:
        return 0.0
    g, n = max(gen, 1), generations
    if schedule == "log":
        v = 1.0 - math.log(g) / math.log(n)
    elif schedule == "log-late":
        v = math.log(n + 1 - g) / math.log(n)
    else:
        v = (n - g) / (n - 1)
    return min(max(v, 0.0), 1.0)


def force_best(gen: int, best: int, accepted: bool, patience: int) -> bool:
    """ゲーティングで負けても, 新しいネットワーク (世代 gen) を強制的に best にするか.

    best (世代 best) のあとの patience 世代 (best+1〜best+patience) が全てゲーティングで負けたとき, 最後の世代を best にする.
    patience が 0 以下なら強制しない
    """
    return not accepted and patience > 0 and gen - best >= patience


def main():
    parser = argparse.ArgumentParser(description="AlphaZero 型の強化学習のループ")
    parser.add_argument("--run", required=True, help="実行の保存先のディレクトリ (例: runs/az1). 既にあれば続きから再開する")
    parser.add_argument("--init", default=None, help="最初のネットワーク (教師あり学習の結果など). 省略時はランダムな初期値")
    parser.add_argument("--iterations", type=int, default=10, help="この実行で進める世代数")
    parser.add_argument("--games", type=int, default=500, help="1世代あたりの自己対戦の局数")
    parser.add_argument("--window", type=int, default=4, help="学習に使う直近の世代数 (リプレイバッファ)")
    parser.add_argument("--epochs", type=int, default=2, help="1世代あたりの学習のエポック数")
    parser.add_argument("--train-batch-size", type=int, default=1024, help="学習のバッチの大きさ")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--value-weight", type=float, default=1.0)
    parser.add_argument("--q-weight", type=float, default=0.0, help="価値の正解に混ぜる探索の価値 q の割合")
    parser.add_argument("--hand-weight", type=float, default=0.0,
                        help="相手の手札を予測する補助の出力の損失の重み (正なら補助の出力を加えて学習する. "
                             "探索では使わず, 表現の学習を助ける)")
    parser.add_argument("--oracle-schedule", choices=ORACLE_SCHEDULES, default="off",
                        help="oracle guiding: 自己対戦でカードを公開する確率 v の下げ方 (off なら公開しない)")
    parser.add_argument("--oracle-generations", type=int, default=50,
                        help="oracle guiding: v が 0 になる世代 (この run の世代で数える)")
    parser.add_argument("--gate-games", type=int, default=200, help="ゲーティングの対戦数")
    parser.add_argument("--gate-threshold", type=float, default=0.55, help="best を更新する勝率 (0 なら常に更新)")
    parser.add_argument("--best-patience", type=int, default=10,
                        help="この世代数だけ続けて best が更新されなければ, 最新の世代を強制的に best にする (0 なら強制しない)")
    parser.add_argument("--eval-agents", nargs="*", default=["abdeck"], help="定期的に対戦させる既存のエージェント")
    parser.add_argument("--eval-every", type=int, default=5, help="既存のエージェントと対戦させる間隔 (世代数)")
    parser.add_argument("--eval-games", type=int, default=200)
    parser.add_argument("--eval-simulations", type=int, default=None, help="評価の対戦での az のシミュレーション回数")
    parser.add_argument("-j", "--jobs", type=int, default=0, help="自己対戦と対戦の並列化数")
    parser.add_argument("--affinity", default=os.environ.get("BL_AFFINITY"))
    parser.add_argument("--device", default=None, help="学習に使う装置 (cuda / cpu)")
    parser.add_argument("--amp", action="store_true", help="学習を混合精度 (bf16) で行う")
    parser.add_argument("--selfplay-device", default=None,
                        help="自己対戦の推論に使う装置 (cuda / cpu, 省略時は GPU があれば cuda)")
    parser.add_argument("--eval-device", default="cpu",
                        help="ゲーティングと評価の対戦で az の推論に使う装置 (cpu / cuda / auto)")
    parser.add_argument("--concurrency", type=int, default=0,
                        help="自己対戦の1プロセスで同時に進める局の数 (0 なら cuda で 32, cpu で 1)")
    parser.add_argument("--fpu-auto", action="store_true",
                        help="fpu_reduction を自己対戦の prior_agree から世代ごとに自動で調節する "
                             "(初期値は --fpu-reduction, 省略時は 0.2. 再開時は state.json の値)")
    parser.add_argument("--fpu-target", type=float, default=0.70, help="--fpu-auto: prior_agree の目標")
    parser.add_argument("--fpu-band", type=float, default=0.05, help="--fpu-auto: 目標から何だけずれたら調節するか")
    parser.add_argument("--fpu-step", type=float, default=0.05, help="--fpu-auto: 1世代で変える量")
    parser.add_argument("--fpu-min", type=float, default=0.0, help="--fpu-auto: fpu_reduction の下限")
    parser.add_argument("--fpu-max", type=float, default=0.4, help="--fpu-auto: fpu_reduction の上限")
    selfplay.add_config_arguments(parser)
    args = parser.parse_args()

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from match import apply_cpu_affinity
    from az.model import build_model, load_checkpoint, save_checkpoint, with_oracle

    run = Path(args.run).resolve()
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run / "data").mkdir(parents=True, exist_ok=True)
    state_path = run / "state.json"
    config = {key: getattr(args, key) for key in selfplay.DEFAULT_CONFIG}
    eval_sims = args.eval_simulations or config["num_simulations"]

    # アフィニティは最初に1回だけ設定する (以降に作る自己対戦・対戦のプロセスに引き継がれる)
    cpus = apply_cpu_affinity(args.affinity)
    jobs = args.jobs or (len(cpus) if cpus else os.cpu_count()) or 1

    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        _log(run, f"再開: 世代 {state['generation']} (best は世代 {state['best']})")
    else:
        first = run / "checkpoints" / "gen_0000.pt"
        if args.init:
            shutil.copy(args.init, first)
            _log(run, f"新規: 最初のネットワークとして {args.init} を使う")
            if args.oracle_schedule != "off":
                model, checkpoint_data = load_checkpoint(first)
                if not model.config.get("oracle"):
                    extra = {k: v for k, v in checkpoint_data.items() if k not in ("config", "state_dict")}
                    save_checkpoint(first, with_oracle(model), **extra)
                    _log(run, "oracle の入力 (公開カード) をネットワークに加えた (0 で初期化. 出力は変わらない)")
        else:
            config_new = {"arch": "token", "d_model": 128, "layers": 4, "heads": 4}
            if args.oracle_schedule != "off":
                config_new["oracle"] = True
            save_checkpoint(first, build_model(config_new))
            _log(run, "新規: ランダムな初期値のネットワークから始める")
        state = {"generation": 0, "best": 0}
        (run / "config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")
        state_path.write_text(json.dumps(state), encoding="utf-8")

    if args.fpu_auto:
        if "fpu_reduction" in state:
            config["fpu_reduction"] = state["fpu_reduction"]
        elif config["fpu_reduction"] is None:
            config["fpu_reduction"] = 0.2
        config["fpu_reduction"] = min(max(config["fpu_reduction"], args.fpu_min), args.fpu_max)
        _log(run, f"fpu_reduction を自動で調節する: 今の値 {config['fpu_reduction']}, prior_agree の目標 "
                  f"{args.fpu_target} ± {args.fpu_band}, 1世代で ±{args.fpu_step}, 範囲 {args.fpu_min}〜{args.fpu_max}")

    if args.oracle_schedule != "off":
        _log(run, f"oracle guiding: 自己対戦でカードを公開する確率を {args.oracle_schedule} で下げ, "
                  f"世代 {args.oracle_generations} で 0 にする")
        if args.gate_threshold > 0:
            _log(run, "oracle guiding ではゲーティングを行わない (ゲーティングの対戦は公開なしで, 自己対戦の条件と合わないため)")
            args.gate_threshold = 0.0

    checkpoint = lambda g: run / "checkpoints" / f"gen_{g:04d}.pt"
    data_dir = lambda g: run / "data" / f"gen_{g:04d}"

    for _ in range(args.iterations):
        gen = state["generation"] + 1
        best = state["best"]
        row = {"generation": gen, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        _log(run, f"===== 世代 {gen} (自己対戦は世代 {best} のネットワーク) =====")
        if args.oracle_schedule != "off":
            config["oracle_visible"] = oracle_visible(args.oracle_schedule, gen, args.oracle_generations)
            _log(run, f"oracle guiding: 見える割合 v = {config['oracle_visible']:.4f}")

        # 1. 自己対戦 (既にデータがあれば, 途中で止めた世代なので作り直す)
        memory = _gpu_memory()
        if memory:
            _log(run, f"GPU のメモリの使用量: {memory}")
        if data_dir(gen).exists():
            shutil.rmtree(data_dir(gen))
        stats = selfplay.generate(checkpoint(best), args.games, data_dir(gen), config, jobs=jobs, affinity=None,
                                  device=args.selfplay_device, concurrency=args.concurrency,
                                  log=lambda text: _log(run, text))
        row.update(selfplay_games=stats["games"], positions=stats["positions"], selfplay_seconds=round(stats["seconds"]),
                   fpu_reduction="" if config["fpu_reduction"] is None else config["fpu_reduction"],
                   prior_agree=round(stats["prior_agree"], 4), policy_entropy=round(stats["policy_entropy"], 4))
        if args.oracle_schedule != "off":
            row.update(oracle_visible=round(config["oracle_visible"], 4), revealed=round(stats["revealed"], 3))

        # 2. 学習 (最新のネットワークから, 直近 window 世代分のデータで)
        window = [data_dir(g) for g in range(max(1, gen - args.window + 1), gen + 1) if data_dir(g).exists()]
        start = time.perf_counter()
        fit_result = _train_in_subprocess({
            "run": str(run), "init": str(checkpoint(gen - 1)), "out": str(checkpoint(gen)),
            "data": [str(d) for d in window], "generation": gen, "epochs": args.epochs,
            "batch_size": args.train_batch_size, "lr": args.lr, "weight_decay": args.weight_decay,
            "value_weight": args.value_weight, "q_weight": args.q_weight, "hand_weight": args.hand_weight,
            "device": args.device, "amp": args.amp, "oracle": args.oracle_schedule != "off"})
        val = fit_result["val"] or {}
        row.update(train_seconds=round(time.perf_counter() - start), train_loss=round(fit_result["train_loss"], 4),
                   val_value_loss=round(val.get("value", float("nan")), 4),
                   val_policy_loss=round(val.get("policy", float("nan")), 4))
        if "hand" in val:
            row.update(val_hand_loss=round(val["hand"], 4), val_hand_uniform=round(val["hand_uniform"], 4))

        # 3. ゲーティング
        if args.gate_threshold > 0:
            result = evaluate(_az_spec(checkpoint(gen), config, eval_sims, args.eval_device),
                              _az_spec(checkpoint(best), config, eval_sims, args.eval_device),
                              args.gate_games, jobs=jobs, seed=gen)
            accepted = result["rate"] >= args.gate_threshold
            _log(run, f"ゲーティング 世代 {gen} 対 世代 {best}: {format_result(result)} → "
                      f"{'best を更新' if accepted else 'best はそのまま'}")
            row.update(gate_rate=round(result["rate"], 4))
            forced = force_best(gen, best, accepted, args.best_patience)
            if forced:
                accepted = True
                _log(run, f"best (世代 {best}) が {gen - best} 世代続けて更新されなかったので, "
                          f"世代 {gen} を強制的に best にする")
            row.update(best_forced=int(forced))
        else:
            accepted = True
            row.update(gate_rate="")
        if accepted:
            state["best"] = gen
        row.update(best=state["best"])

        # 4. 既存のエージェントとの比較
        for agent in args.eval_agents:
            key = f"vs_{agent.split('@')[0]}"
            if args.eval_every > 0 and gen % args.eval_every == 0:
                result = evaluate(_az_spec(checkpoint(state["best"]), config, eval_sims, args.eval_device), agent,
                                  args.eval_games, jobs=jobs, seed=10_000 + gen)
                _log(run, f"評価 世代 {state['best']} 対 {agent}: {format_result(result)}")
                row[key] = round(result["rate"], 4)
            else:
                row[key] = ""

        # 5. fpu_reduction の調節 (次の世代から使う)
        if args.fpu_auto:
            new = adjust_fpu_reduction(config["fpu_reduction"], stats["prior_agree"], args.fpu_target, args.fpu_band,
                                       args.fpu_step, args.fpu_min, args.fpu_max)
            if new != config["fpu_reduction"]:
                _log(run, f"fpu_reduction を {config['fpu_reduction']} → {new} に変える "
                          f"(prior_agree {stats['prior_agree'] * 100:.1f}%, 目標 {args.fpu_target * 100:.0f}%)")
            elif stats["prior_agree"] > args.fpu_target + args.fpu_band and new <= args.fpu_min:
                _log(run, f"fpu_reduction は下限 {args.fpu_min} のまま (prior_agree {stats['prior_agree'] * 100:.1f}% は"
                          f"目標より大きいが, これ以上は下げない)")
            config["fpu_reduction"] = new
            state["fpu_reduction"] = new

        state["generation"] = gen
        state_path.write_text(json.dumps(state), encoding="utf-8")
        _append_csv(run / "log.csv", row)

    _log(run, f"終了: 世代 {state['generation']} まで進めた (best は世代 {state['best']})")


if __name__ == "__main__":
    main()
