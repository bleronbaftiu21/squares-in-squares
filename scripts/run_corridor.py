"""Experiment: corridor insertion — pack n squares by inserting one into the best (n-1) packing.

    python scripts/run_corridor.py --n 2-200 --walkers 128 --seeds 2 [--device cpu]

Processes n in ascending order so that every success becomes the donor for n + 1. A puzzle is
attempted only when the donor's side is smaller than the current side for n (otherwise
insertion cannot help). Every result is certified by the store.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqpack.experiments.registry import git_commit, log_run, new_exp_id  # noqa: E402
from sqpack.search.corridor import insert_one, select_free  # noqa: E402
from sqpack.store.best_store import BestStore  # noqa: E402


def parse_range(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default="2-200")
    ap.add_argument("--walkers", type=int, default=128)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--radius", type=float, default=2.5)
    ap.add_argument("--wall-band", type=float, default=2.2)
    ap.add_argument("--noise", type=float, default=0.25)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--hours", type=float, default=0.0)
    ap.add_argument("--store", default="data/store/best")
    ap.add_argument("--device", default="cpu", help="cuda works best on GPUs with fast float64 (P100)")
    ap.add_argument("--steps", type=int, default=500, help="Adam steps per penalty level")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    exp_id = new_exp_id()
    store = BestStore(args.store)
    before = store.total_score()
    t0 = time.time()
    improved: list[int] = []
    ns = parse_range(args.n)
    print(f"{exp_id}: corridor insertion over {len(ns)} puzzles", flush=True)
    for n in ns:
        if args.hours and time.time() - t0 > args.hours * 3600:
            print("time budget reached", flush=True)
            break
        if n < 2 or store.side(n - 1) >= store.side(n) - 1e-9:
            continue
        donor = store.packing(n - 1)
        if donor is None:  # donor is the plain grid: nothing tilted to rearrange
            continue
        donor = donor.canonical()
        mask = select_free(donor, donor.side(), radius=args.radius, wall_band=args.wall_band)
        tn = time.time()
        best_msg = "no feasible insertion"
        for seed in range(args.seeds):
            p = insert_one(donor, walkers=args.walkers, noise=args.noise, seed=seed, free_mask=mask,
                           polish_top=8, device=args.device, steps_per_mu=args.steps)
            if p is None:
                continue
            r = store.offer(p, exp_id=exp_id, source=f"corridor_insert(donor={n - 1},seed={seed})")
            if r.accepted:
                improved.append(n)
                best_msg = f"{r.old_side:.6f} -> {r.new_side:.6f}"
            elif best_msg == "no feasible insertion":
                best_msg = f"found {p.side():.6f}, not better"
        print(f"  n={n:4d} donor={store.side(n - 1):.5f} free={int(mask.sum())}/{n - 1}: {best_msg} "
              f"({time.time() - tn:.0f}s)", flush=True)

    after = store.total_score()
    log_run({
        "exp_id": exp_id, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "algorithm": "corridor insertion: donor n-1 + 1 square, free band/near-wall squares, joint side min",
        "n_range": args.n,
        "params": json.dumps({"walkers": args.walkers, "seeds": args.seeds, "radius": args.radius,
                              "wall_band": args.wall_band, "noise": args.noise, "steps": args.steps}),
        "runtime_s": round(time.time() - t0, 1), "n_improved": len(set(improved)),
        "score_before": f"{before:.10f}", "score_after": f"{after:.10f}",
        "delta": f"{after - before:.10f}", "git_commit": git_commit(),
    })
    print(f"done: {before:.10f} -> {after:.10f}  ({len(set(improved))} improved, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
