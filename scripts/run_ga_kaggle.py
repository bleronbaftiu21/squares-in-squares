"""Run the island GA (third_party/squares_ga) on our store. Needs CUDA GPUs and cupy (Kaggle T4 x2).

    python scripts/run_ga_kaggle.py --hours 0.75 --procs 6 --out /kaggle/working

Several GA processes per GPU each take a puzzle from a list ranked by the gap to the best known side;
a CPU worker polishes every find with an exact LP. At the end each find is refined with our SLP and
offered to the store, so only certified gains count.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from sqpack.core.packing import Packing  # noqa: E402
from sqpack.experiments.registry import git_commit, log_run, new_exp_id  # noqa: E402
from sqpack.store.best_store import BestStore  # noqa: E402

PKG = ROOT / "third_party" / "squares_ga"
# relative move rates from the notebook; 14-16 are join 4, block rotate, arm extend
MOVES = {8: 4.56, 9: 3.98, 1: 3.07, 6: 2.33, 2: 2.08, 4: 0.87, 11: 0.84, 3: 0.78, 13: 0.65, 12: 0.20,
         14: 0.5, 15: 1.0, 16: 2.0}


def leaders(store: BestStore) -> dict[int, float]:
    """Best known side per puzzle: competition file if attached, otherwise docs/gap_targets.csv."""
    best = {n: store.side(n) for n in range(1, 1001)}
    files = glob.glob("/kaggle/input/**/best_puzzle_scores.csv", recursive=True)
    if files:
        for r in csv.DictReader(open(files[0])):
            best[int(r["n"])] = float(r["L"])
    else:
        for r in csv.DictReader(open(ROOT / "docs" / "gap_targets.csv")):
            best[int(r["n"])] = min(best[int(r["n"])], float(r["best_known_side"]))
    print("leaders from", files[0] if files else "docs/gap_targets.csv", flush=True)
    return best


def prepare(run: Path, store: BestStore, puzzles: str) -> dict[int, float]:
    for d in ("runs/starts", "runs/cand", "runs/live", "runs/ga_state", "runs/ga_claims", "data", "logs"):
        (run / d).mkdir(parents=True, exist_ok=True)
    start, index = {}, {}
    for n in range(1, 1001):
        p = store.packing(n)
        if p is None:
            continue
        p = p.canonical()
        start[n] = p.side()
        np.save(run / "runs/starts" / f"n{n:04d}.npy", np.stack([p.x, p.y, p.theta], 1))
        index[str(n)] = {"L": start[n], "src": "store"}
    (run / "runs/starts/index.json").write_text(json.dumps(index))
    best = leaders(store)
    with open(run / "data/leaders.csv", "w", newline="") as f, \
            open(run / "data/local_leaderboard.csv", "w", newline="") as g:
        a, b = csv.writer(f), csv.writer(g)
        a.writerow(["n", "L", "team"])
        b.writerow(["n", "best_L", "delta_score"])
        for n, side in start.items():
            a.writerow([n, repr(best[n]), ""])
            b.writerow([n, best[n], (side - best[n]) / math.sqrt(n)])
    if puzzles:
        (run / "runs/ns_fixed.txt").write_text("\n".join(puzzles.split(",")) + "\n")
    return start


def skip_claimed(run: Path, k: str) -> None:
    """Record the puzzle a stopped worker held as visited, so it is not tried again right away."""
    try:
        n = int((run / f"runs/ga_claims/_k{k}.txt").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return
    with open(run / "runs/live/ga.jsonl", "a") as f:
        f.write(json.dumps({"n": n, "gens": 0, "found": 0, "stopped": True, "t": time.time()}) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=0.75)
    ap.add_argument("--procs", type=int, default=4, help="GA processes per GPU")
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--n", default="", help="fixed puzzle list; default: ranked by gap and size")
    ap.add_argument("--min-gens", type=int, default=50)
    ap.add_argument("--run", default="/tmp/ga_run")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()

    t0 = time.time()
    exp_id = new_exp_id()
    store = BestStore()
    before = store.total_score()
    run = Path(args.run)
    start = prepare(run, store, args.n)
    env = dict(os.environ, GA_ROOT=str(run), PYTHONUNBUFFERED="1", RANK_TOP="0", RANK_SPEED="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env["CUPY_GPU_MEMORY_LIMIT"] = f"{88 // args.procs}%"  # cached blocks are freed at the limit
    procs, jobs, restarts = {}, {}, {}

    def spawn(name, cmd, **extra):
        jobs[name] = (cmd, extra)
        log = open(run / "logs" / f"{name}.log", "a")
        procs[name] = subprocess.Popen([sys.executable, "-u", *cmd], cwd=run, env=dict(env, **extra),
                                       stdout=log, stderr=subprocess.STDOUT)

    spawn("rank", [str(PKG / "rank.py")])
    for _ in range(120):
        if (run / "runs/ns.txt").exists():
            break
        time.sleep(1)
    print("first puzzles:", (run / "runs/ns.txt").read_text().split()[:24], flush=True)
    spawn("polish", [str(PKG / "polish.py")])
    total = args.gpus * args.procs
    for k in range(total):
        gpu = k % args.gpus
        cmd = [str(PKG / "ga.py"), "--ns-file", "runs/ns.txt", "--keep-order", "--top", "400",
               "--part", f"{k}/{total}", "--seed-dirs", "", "--minutes-per-puzzle", "0", "--sym-kind", "mirror",
               "--max-minutes", "120", "--gens", "3000", "--pop-cap", "3000", "--steps", "1000", "--soft", "1e-10",
               "--cross", "0.05", "--moves-off", ",".join(str(m) for m in range(17) if m not in MOVES and m != 10),
               "--move-weights", ",".join(f"{m}:{w}" for m, w in MOVES.items()),
               "--rand-frac", "0", "--prune-gap", "1e-3", "--prune-age", "100", "--eprune-mult", "1000",
               "--eprune-age", "200", "--birth-screen", "1e4", "--birth-tries", "4", "--offspring", "960",
               "--state-tag", f"_k{k}", "--res-p", "0.8", "--release-p", "0.5", "--cool-miss", "2.0",
               "--cool-hit", "0.5", "--min-gens", str(args.min_gens), "--extend-min", "3"]
        cmd += ["--sym-frac", "0.25", "--sq-moves", "1"] if gpu == 0 else ["--sym-frac", "0.5", "--div", "0.9"]
        spawn(f"ga_{k}", cmd, CUDA_VISIBLE_DEVICES=str(gpu))

    imp = run / "runs/improvements.csv"
    seen = 0
    while time.time() - t0 < args.hours * 3600:
        time.sleep(60)
        rows = list(csv.DictReader(open(imp))) if imp.exists() else []
        for r in rows[seen:]:
            print("IMPROVED", dict(r), flush=True)
        seen = len(rows)
        dead = [k for k, p in procs.items() if p.poll() is not None]
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip().replace("\n", " | ")
        if int(time.time() - t0) % 300 < 62:
            print(f"{(time.time() - t0) / 60:.0f} min, finds {seen}, dead {dead}, gpu {gpu}", flush=True)
        for name in dead:  # e.g. out of GPU memory; the island state on disk is resumed
            restarts[name] = restarts.get(name, 0) + 1
            if name.startswith("ga_") and restarts[name] <= 200:
                skip_claimed(run, name[3:])
            if restarts[name] <= 200:
                print(f"restart {name} (exit code {procs[name].returncode})", flush=True)
                spawn(name, jobs[name][0], **jobs[name][1])
        if all(restarts.get(f"ga_{k}", 0) > 200 for k in range(total)):
            print("all GA workers keep stopping", flush=True)
            break
    (run / "runs/stop").touch()
    time.sleep(20)
    (run / "runs/polish_stop").touch()
    for p in procs.values():
        try:
            p.wait(timeout=240)
        except subprocess.TimeoutExpired:
            p.terminate()

    from sqpack.polish.slp import slp_polish

    index = json.loads((run / "runs/starts/index.json").read_text())
    gains = []
    for key, val in index.items():
        n = int(key)
        if val["L"] >= start[n] - 1e-12:
            continue
        z = np.load(run / "runs/starts" / f"n{n:04d}.npy")
        p = Packing(z[:, 0], z[:, 1], z[:, 2]).canonical()
        refined, _ = slp_polish(p, iters=60, radius=1e-4)
        ok = [store.offer(q, exp_id=exp_id, source="squares_ga").accepted for q in (p, refined)]
        print(f"n={n}: {start[n]:.9f} -> {store.side(n):.9f} accepted {ok}", flush=True)
        if any(ok):
            gains.append(n)
    after = store.total_score()
    log_run({
        "exp_id": exp_id, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)),
        "algorithm": "island GA with GPU relaxation (third_party/squares_ga) + SLP", "n_range": args.n or "ranked",
        "params": json.dumps({"procs_per_gpu": args.procs, "gpus": args.gpus, "min_gens": args.min_gens}),
        "runtime_s": round(time.time() - t0, 1), "n_improved": len(gains),
        "score_before": f"{before:.10f}", "score_after": f"{after:.10f}",
        "delta": f"{after - before:.10f}", "git_commit": git_commit(), "notes": json.dumps(gains),
    })
    print(f"done: {before:.10f} -> {after:.10f}, improved {gains}", flush=True)
    logs = Path(args.out) / "ga_logs"
    shutil.copytree(run / "logs", logs, dirs_exist_ok=True)
    for name in ("runs/improvements.csv", "runs/live/ga.jsonl", "runs/rank.json"):
        if (run / name).exists():
            shutil.copy(run / name, logs)
    shutil.make_archive(str(logs), "zip", logs)
    shutil.rmtree(logs)


if __name__ == "__main__":
    main()
