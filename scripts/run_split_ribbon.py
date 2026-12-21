"""Sweep split ribbons on the two target puzzles and polish the best with SLP."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from threading import Timer

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "experiments/log_codex.csv"
sys.path.insert(0, str(ROOT / "src"))
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from sqpack.construct.diagonal_band import lattice_fill
from sqpack.construct.split_ribbon import GAP, Ribbon, build
from sqpack.core.packing import Packing
from sqpack.experiments.registry import log_run
from sqpack.polish.slp import slp_polish
from sqpack.store.best_store import BestStore
from sqpack.validate.certify import certify, certify_rows

# [joint x/y offsets, angle/width/u/v/slope for each arm, upright lane bits and phases, row staggers]
SCALE = np.array([0.85, 0.65, 0.13, 0.9, 0.27, 0.27, 0.21,
                  0.13, 0.9, 0.27, 0.27, 0.21, 1, 1, 0.35, 0.35, 0.20, 0.20])
LOW = np.array([-4, -4, 0.20, 0.9, 0, 0, 0.25, 0.20, 0.9, 0, 0, 0.25, 0, 0, 0, 0, -0.5, -0.5])
HIGH = np.array([4, 4, 0.79, 8, 1, 1, 1.90, 0.79, 8, 1, 1, 1.90, 1, 1, 1, 1, 0.5, 0.5])
PHASES = [4, 5, 9, 10]


def _fresh(rng, trial):
    state = rng.uniform(LOW, HIGH)
    state[0:2] *= 0.5
    state[[3, 8]] = rng.uniform(1.1, 5.5, 2)
    state[[6, 11]] = rng.uniform(0.7, 1.35, 2)
    if trial % 2 == 0:
        state[[2, 7]] = rng.uniform(0.69, 0.79, 2)
        state[[6, 11]] = rng.uniform(0.91, 1.09, 2)
        state[0:2] *= 0.6
    state[12:16] = rng.integers(0, 2, 4)
    return state


def _aligned(rng, side, sweep_index):
    # Register a 45-degree lattice row against the staircase of an upright corner.
    # A small change of angle or slope then gives the two arms distinct geometry.
    rows = 1 + sweep_index % 5
    root2 = math.sqrt(2)
    t = round(side - 2 - rows / root2) + rng.integers(-2, 3)
    offset = 2 - side + t + rows / root2 + rng.uniform(0.005, 0.115)
    dx = rng.uniform(-2.4, 2.4)
    dy = dx + offset
    phase_u = (-(dx + dy) / root2 + rng.choice([0.0, 0.5]) + rng.normal(0, 0.05)) % 1
    phase_v = 0.5 if rows % 2 == 0 else 0.0
    state = np.array([dx, dy, np.pi / 4, rows * root2 - 0.1, phase_u, phase_v, 1.0,
                      np.pi / 4 + rng.choice([-1, 1]) * rng.uniform(0.001, 0.012),
                      rows * root2 - 0.1, phase_u, phase_v, 1.0,
                      *rng.integers(0, 2, 2), 0.0, 0.0, 0.0, 0.0])
    return np.clip(state, LOW, HIGH)


def _mutate(state, rng, size):
    idx = rng.choice(len(state), size, replace=False)
    new = state.copy()
    scale = rng.choice([0.12, 0.4, 1.0], p=[0.25, 0.35, 0.4])
    new[idx] += rng.normal(size=size) * SCALE[idx] * scale
    bits = idx[(idx == 12) | (idx == 13)]
    new[bits] = 1.0 - np.round(state[bits])
    new[PHASES] %= 1.0
    return np.clip(new, LOW, HIGH)


def _construct(side, state, stagger):
    angle1, angle2 = state[2], state[7]
    if abs(angle1 - angle2) < 0.0005 and abs(state[6] - state[11]) < 0.035:
        return None
    stagger1, stagger2 = state[16:18] if stagger else (0.0, 0.0)
    packing = build(side, side / 2 + state[0], side / 2 + state[1],
                    Ribbon(*state[2:7], stagger1), Ribbon(*state[7:12], stagger2),
                    tuple(state[12:14] >= 0.5), tuple(state[14:16]))
    if min(np.count_nonzero(packing.theta == angle) for angle in (angle1, angle2)) < 5:
        return None
    return packing


def _trim_uprights(packing, n):
    upright = np.flatnonzero(packing.theta == 0)
    reach = np.maximum(packing.x[upright], packing.y[upright])
    delete = upright[np.argsort(reach, kind="stable")[len(upright) - (packing.n - n):]]
    keep = np.ones(packing.n, dtype=bool)
    keep[delete] = False
    return packing.subset(keep)


def _candidate(result, stored):
    path = ROOT / "data/candidates" / f"n_{result.n:04d}.csv"
    if result.side >= stored:
        return False
    if path.exists():
        with path.open(newline="") as f:
            rows = [(r["x"], r["y"], r["angle"]) for r in csv.DictReader(f)]
        previous = certify_rows(result.n, rows)
        if previous.ok and previous.side <= result.side:
            return True
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["square_id", "x", "y", "angle"])
        writer.writerows((i, *row) for i, row in enumerate(result.rows))
    temporary.replace(path)
    return True


def _logged_seed(n, exp_ids):
    if not exp_ids:
        return None
    with LOG.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["exp_id"] in exp_ids and row["n_range"] == str(n):
                state = json.loads(row["notes"]).get("state")
                if state is not None and len(state) == len(SCALE):
                    return np.array(state)
    return None


def _sweep(n, args):
    start = time.monotonic()
    stored = BestStore(ROOT / "data/store/best").side(n)
    # A broad ceiling also ensures that adverse comparisons are measured on full packings.
    sides = sorted(set([stored + offset for offset in args.offsets] + [math.ceil(stored) + 0.035]))
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, n]))
    best_counts = [0] * len(sides)
    best_states = [None] * len(sides)
    warm = _logged_seed(n, args.warm_start)
    current = [None] * len(sides)
    counts = [0] * len(sides)
    finalists = {}
    end_fill_pool = {}

    def retain(level, side, state, packing, end_filled=False):
        retained = _trim_uprights(packing, n)
        rank = retained.side()
        # Keep different angle/width regimes among the finalists.
        key = (level, int(state[2] * 16), int(state[7] * 16),
               int(state[3]), int(state[8]))
        if key not in finalists or rank < finalists[key][0]:
            finalists[key] = (rank, side, state, retained, end_filled)

    trials = 0
    for trial in range(args.trials):
        if time.monotonic() - start >= args.seconds * 0.64:
            break
        trials += 1
        level = trial % len(sides)
        side = sides[level]
        cycle = trial // len(sides) % 125
        if current[level] is None or cycle == 0:
            neighbor = level + 1 if level + 1 < len(sides) else level - 1
            prior = best_states[neighbor] if trial // len(sides) % 2 else best_states[level]
            restart = trial // len(sides) // 125
            if warm is not None and restart % 3 == 0:
                state = warm if restart == 0 else _mutate(warm, rng, 3)
            elif args.aligned and restart % 3 != 2:
                state = _aligned(rng, side, restart)
            elif prior is None or rng.random() < 0.4:
                state = _fresh(rng, trial)
            else:
                state = _mutate(prior, rng, 5)
            counts[level] = 0
            current[level] = None
        else:
            state = _mutate(current[level], rng, int(rng.choice([1, 2, 3, 5])))
        packing = _construct(side, state, args.stagger)
        if packing is None:
            continue
        count = packing.n
        if count > best_counts[level]:
            best_counts[level], best_states[level] = count, state
        temperature = 0.25 + 1.45 * (1 - cycle / 124)
        if count >= counts[level] or rng.random() < np.exp((count - counts[level]) / temperature):
            current[level], counts[level] = state, count
        if count >= n:
            retain(level, side, state, packing)
        elif args.end_fill and count >= n - 8:
            key = (level, int(state[2] * 16), int(state[7] * 16),
                   int(state[3]), int(state[8]))
            if key not in end_fill_pool or count > end_fill_pool[key][2].n:
                end_fill_pool[key] = (side, state, packing)

    patched_counts = best_counts.copy()
    near_misses = sorted(end_fill_pool.items(), key=lambda entry: (-entry[1][2].n, entry[0]))
    for key, (side, state, packing) in near_misses[:160]:
        # Mirror into the anti-diagonal convention of the existing four-corner fill.
        mirrored = Packing(side - packing.x, packing.y, -packing.theta)
        filled = lattice_fill(mirrored, side, GAP)
        level = key[0]
        patched_counts[level] = max(patched_counts[level], filled.n)
        if filled.n >= n:
            recovered = Packing(side - filled.x, filled.y, -filled.theta)
            retain(level, side, state, recovered, end_filled=True)

    report = {"n": n, "stored": stored, "trials": trials, "counts": list(zip(sides, best_counts)),
              "polished": 0, "best": None, "candidate": False}
    if args.end_fill:
        report["end_fill_counts"] = list(zip(sides, patched_counts))
    print(json.dumps(report), flush=True)
    ordered = sorted(finalists.values(), key=lambda item: item[0])
    for rank, side, state, packing, end_filled in ordered[:args.polish]:
        if report["polished"] and time.monotonic() - start > args.seconds * 0.81:
            break
        polished, _ = slp_polish(packing, iters=args.iters, radius=0.005)
        report["polished"] += 1
        result = certify(polished)
        if not result.ok:
            result = certify(packing)
        if result.ok and (report["best"] is None or result.side < report["best"]):
            report.update(best=result.side, initial=rank, box=side, state=state.tolist(),
                          end_filled=end_filled, tilted=int(np.count_nonzero(packing.theta)),
                          candidate=_candidate(result, stored))
        print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, choices=[371, 414], nargs="+", default=[371, 414])
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--trials", type=int, default=40000, help="maximum trials per puzzle")
    parser.add_argument("--seconds", type=int, default=360, choices=range(30, 1141), metavar="30..1140",
                        help="hard timeout per puzzle including interpreter startup")
    parser.add_argument("--polish", type=int, default=3)
    parser.add_argument("--iters", type=int, default=35)
    parser.add_argument("--offsets", type=float, nargs="+", default=[-0.012, 0, 0.035, 0.075, 0.125])
    parser.add_argument("--aligned", action="store_true", help="seed phases at upright staircases")
    parser.add_argument("--stagger", action="store_true", help="vary alternate tilted row offsets")
    parser.add_argument("--end-fill", action="store_true", help="refill corner pockets on near misses")
    parser.add_argument("--warm-start", nargs="+", default=[], help="Codex experiment IDs to seed from")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.trials < 1 or args.iters < 1 or args.polish < 1:
        parser.error("trials, iters and polish must be positive")
    if args.worker:
        # The Windows venv launcher starts the interpreter as a separate process.
        # Also enforce the deadline in that interpreter so no worker outlives the launcher.
        watchdog = Timer(args.seconds - 8, os._exit, args=(124,))
        watchdog.daemon = True
        watchdog.start()
        try:
            _sweep(args.n[0], args)
        finally:
            watchdog.cancel()
        return

    started = datetime.now().astimezone()
    prefix = started.strftime("CDX-%Y%m%d-")
    previous = []
    if LOG.exists():
        with LOG.open(newline="") as f:
            previous = [int(r["exp_id"].split("-")[-1]) for r in csv.DictReader(f)
                        if r["exp_id"].startswith(prefix)]
    sequence = max(previous, default=0)
    commit = subprocess.run(["git", "-c", f"safe.directory={ROOT.as_posix()}",
                             "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()

    def run(n):
        t0 = time.monotonic()
        cmd = [sys.executable, __file__, "--worker", "--n", str(n), "--seed", str(args.seed),
               "--trials", str(args.trials), "--seconds", str(args.seconds),
               "--polish", str(args.polish), "--iters", str(args.iters),
               "--offsets", *map(str, args.offsets)]
        if args.warm_start:
            cmd.extend(["--warm-start", *args.warm_start])
        if args.end_fill:
            cmd.append("--end-fill")
        if args.aligned:
            cmd.append("--aligned")
        if args.stagger:
            cmd.append("--stagger")
        try:
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=args.seconds)
            lines = proc.stdout.splitlines()
            report = json.loads(lines[-1]) if lines else {}
            if proc.returncode == 124:
                report["error"] = "worker reached its deadline"
            elif proc.returncode:
                report["error"] = proc.stderr.strip() or f"worker exit code {proc.returncode}"
        except subprocess.TimeoutExpired as exc:
            lines = (exc.stdout or b"").decode().splitlines()
            report = json.loads(lines[-1]) if lines else {}
            report["error"] = f"worker reached the {args.seconds}-second time limit"
        if report.get("best") is not None:
            report["side_delta"] = report["best"] - report["stored"]
        return n, round(time.monotonic() - t0, 1), report

    store = BestStore(ROOT / "data/store/best")
    score_before = store.total_score()
    with ThreadPoolExecutor(max_workers=2) as executor:
        for n, runtime, report in executor.map(run, sorted(set(args.n))):
            sequence += 1
            exp_id = f"{prefix}{sequence:02d}"
            gained = bool(report.get("candidate"))
            delta = (report["best"] - store.side(n)) / math.sqrt(n) if gained else 0.0
            log_run({"exp_id": exp_id, "started_at": started.isoformat(timespec="seconds"),
                     "algorithm": "split tilted lattice ribbons + staggered upright lanes + SLP",
                     "n_range": n, "params": json.dumps({k: v for k, v in vars(args).items()
                                                         if k not in ("worker", "n")}),
                     "runtime_s": runtime, "n_improved": int(gained),
                     "score_before": f"{score_before:.10f}", "score_after": f"{score_before + delta:.10f}",
                     "delta": f"{delta:.12g}", "git_commit": commit, "notes": json.dumps(report)}, LOG)
            print(exp_id, f"n={n}", f"{runtime}s", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
