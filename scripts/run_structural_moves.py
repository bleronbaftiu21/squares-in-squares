"""Chain certified improvements from structural moves and log per-move outcomes."""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from run_hopper import parse_list

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from sqpack.core.packing import Packing
from sqpack.experiments.registry import git_commit, log_run, new_exp_id
from sqpack.search.structural_moves import ALL_MOVES, DEFAULT_MOVES, structural_trial
from sqpack.store.best_store import BestStore
from sqpack.store.candidate import save_candidate
from sqpack.validate.certify import certify

TARGETS = "110,229,295,303,371,414,456,585"
LOG_PATH = "experiments/log_codex.csv"
STATUSES = ("unavailable", "repair_failed", "same_repair", "descended", "dropped", "error")


def _initialize_worker():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def _work(packing, side, store_side, move, seed, slack, descent_seconds, two_stage):
    start = time.monotonic()
    try:
        trial = structural_trial(packing, side, move, np.random.default_rng(seed),
                                 slack=slack, descent_seconds=descent_seconds, two_stage=two_stage,
                                 store_side=store_side)
    # Keep individual trial or certification failures from stopping a long run.
    except Exception as exc:  # noqa: BLE001
        return "error", False, None, time.monotonic() - start, repr(exc)
    cert = None
    detail = ""
    if trial.packing is not None:
        try:
            cert = certify(trial.packing)
            if not cert.ok:
                detail = cert.reason
        except Exception as exc:  # noqa: BLE001
            detail = repr(exc)
    return trial.status, trial.new_arrangement, cert, time.monotonic() - start, detail


def _counts():
    return dict.fromkeys((*STATUSES, "new_arrangement", "certified", "rejected"), 0) | {
        "best_gap": None, "worker_seconds": 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sizes = ap.add_mutually_exclusive_group()
    sizes.add_argument("--n", help="comma-separated sizes or inclusive ranges")
    sizes.add_argument("--top-gaps", type=int, help="select this many largest score gaps")
    ap.add_argument("--hours", type=float, default=1.0, help="stop scheduling trials after this many hours")
    ap.add_argument("--workers", type=int, default=3, help="1 to 3 workers plus the coordinator")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--moves", default=",".join(DEFAULT_MOVES), help="comma-separated move names")
    ap.add_argument("--rounds", type=int, help="optional cap on trials per size and move")
    ap.add_argument("--slacks", default="0.015,0.025,0.04", help="extra box sides sampled uniformly")
    ap.add_argument("--descent-seconds", type=float, default=45.0, help="descent time budget per trial")
    ap.add_argument("--descent", choices=("exact", "two-stage"), default="two-stage")
    args = ap.parse_args()
    if args.workers not in range(1, 4):
        ap.error("--workers must be between 1 and 3")
    if any(not math.isfinite(x) or x <= 0 for x in (args.hours, args.descent_seconds)):
        ap.error("--hours and --descent-seconds must be finite and positive")
    if args.rounds is not None and args.rounds < 1:
        ap.error("--rounds must be positive")
    if args.top_gaps is not None and args.top_gaps < 1:
        ap.error("--top-gaps must be positive")
    if args.seed < 0:
        ap.error("--seed must be nonnegative")

    moves = list(dict.fromkeys(args.moves.split(",")))
    if any(move not in ALL_MOVES for move in moves):
        ap.error("choose --moves from " + ", ".join(ALL_MOVES))
    try:
        if args.top_gaps is not None:
            with Path("docs/gap_targets.csv").open(newline="") as source:
                ranked = sorted(csv.DictReader(source), key=lambda row: float(row["score_gap"]), reverse=True)
            if args.top_gaps > len(ranked):
                ap.error("fewer sizes than requested in docs/gap_targets.csv")
            targets = [int(row["n"]) for row in ranked[:args.top_gaps]]
        else:
            targets = list(dict.fromkeys(parse_list(args.n or TARGETS)))
        slacks = tuple(map(float, args.slacks.split(",")))
    except ValueError as exc:
        ap.error(str(exc))
    if any(not math.isfinite(slack) or slack <= 0 for slack in slacks):
        ap.error("--slacks must contain finite positive values")
    store_root = Path("data/store/best")
    if not (store_root / "index.csv").is_file():
        ap.error("run from the repository root with its store index present")
    store = BestStore(store_root)
    originals = {n: store.packing(n) for n in targets}
    if not targets or any(p is None or n < 2 for n, p in originals.items()):
        ap.error("--n must name stored packings of at least two squares")
    sides = {n: store.side(n) for n in targets}
    chain = dict(originals)
    chain_sides = dict(sides)

    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    exp_id = new_exp_id(LOG_PATH, namespace="CDX")
    started = datetime.now().astimezone()
    start = time.monotonic()
    deadline = start + args.hours * 3600
    jobs = [(moves[(offset + i) % len(moves)], n)
            for offset in range(len(moves)) for i, n in enumerate(targets)]
    cap = len(jobs) * args.rounds if args.rounds is not None else math.inf
    rng = np.random.default_rng(args.seed)
    per_move = {move: _counts() for move in moves}
    per_size = {n: {move: _counts() for move in moves} for n in targets}
    scheduled = 0
    completed = 0
    worker_seconds = 0.0
    print(f"{exp_id}: {targets}, {moves}, {args.descent} descent, "
          f"{args.workers} workers, seed {args.seed}", flush=True)

    def submit():
        nonlocal scheduled
        while len(pending) < args.workers and scheduled < cap and time.monotonic() < deadline:
            move, n = jobs[scheduled % len(jobs)]
            slack = float(rng.choice(slacks))
            seed = int(rng.integers(2**63))
            result = pool.apply_async(_work, (chain[n], chain_sides[n], sides[n], move, seed, slack,
                                             args.descent_seconds, args.descent == "two-stage"))
            pending[result] = n, move, seed, slack
            scheduled += 1

    def collect(result):
        nonlocal completed, worker_seconds
        n, move, seed, slack = pending.pop(result)
        status, new, cert, elapsed, detail = result.get()
        completed += 1
        worker_seconds += elapsed
        gap = cert.side - sides[n] if cert is not None and cert.ok else None
        for counts in (per_move[move], per_size[n][move]):
            counts[status] += 1
            counts["new_arrangement"] += new and gap is not None
            counts["worker_seconds"] += elapsed
            if status == "descended":
                counts["certified" if gap is not None else "rejected"] += 1
            if gap is not None and (counts["best_gap"] is None or gap < counts["best_gap"]):
                counts["best_gap"] = gap
        if gap is not None and cert.side < chain_sides[n]:
            saved = save_candidate(cert, sides[n], min_gain=0.0)
            chain[n] = Packing.from_strings(cert.rows)
            chain_sides[n] = cert.side
            detail += " candidate saved" if saved else " improved chain"
        gap_text = f" gap={gap:+.8g}" if gap is not None else ""
        print(f"n={n} {move} seed={seed} slack={slack:g} {status} new={int(new)}"
              f"{gap_text} ({elapsed:.1f}s) {detail}", flush=True)

    interrupted = False
    try:
        with mp.get_context("spawn").Pool(args.workers, initializer=_initialize_worker) as pool:
            pending = {}
            submit()
            while pending:
                for result in [r for r in pending if r.ready()]:
                    collect(result)
                submit()
                if pending:
                    time.sleep(0.1)
    except KeyboardInterrupt:
        interrupted = True

    for move, counts in per_move.items():
        attempts = sum(counts[s] for s in STATUSES)
        repaired = counts["same_repair"] + counts["descended"] + counts["dropped"]
        gap = counts["best_gap"]
        gap_text = f"{gap:+.8g}" if gap is not None else "-"
        print(f"{move}: repaired {repaired}/{attempts}, new {counts['new_arrangement']}/{repaired}, "
              f"dropped {counts['dropped']}, certified {counts['certified']}, best gap {gap_text}", flush=True)
    for counts in [*per_move.values(), *(counts for row in per_size.values() for counts in row.values())]:
        counts["worker_seconds"] = round(counts["worker_seconds"], 1)

    before = store.total_score()
    gains = {n: chain_sides[n] - sides[n] for n in targets if chain_sides[n] < sides[n]}
    delta = sum(gap / math.sqrt(n) for n, gap in gains.items())
    log_run({
        "exp_id": exp_id, "started_at": started.isoformat(timespec="seconds"),
        "algorithm": f"structural moves -> local patch repair -> {args.descent} descent",
        "n_range": ",".join(map(str, targets)),
        "params": json.dumps(vars(args) | {"trials": completed, "scheduled": scheduled,
                                           "interrupted": interrupted}),
        "runtime_s": round(time.monotonic() - start, 1), "n_improved": len(gains),
        "score_before": f"{before:.10f}", "score_after": f"{before + delta:.10f}",
        "delta": f"{delta:.10f}", "git_commit": git_commit(),
        "notes": json.dumps({"per_move": per_move, "per_size": per_size, "gains": gains,
                             "worker_seconds": round(worker_seconds, 1)}),
    }, log_path=LOG_PATH)
    print(f"{exp_id}: {completed}/{scheduled} trials completed, gains {gains}, "
          f"score change {delta:+.10f}", flush=True)
    return 130 if interrupted else 0


if __name__ == "__main__":
    raise SystemExit(main())
