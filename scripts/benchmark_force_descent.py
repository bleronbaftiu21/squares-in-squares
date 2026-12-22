"""Time the force hopper on fixed store packings and certify the final sides."""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from sqpack.search import lp_hopper
from sqpack.search.local_repair import repair_disc
from sqpack.store.best_store import BestStore
from sqpack.store.candidate import save_candidate
from sqpack.validate.certify import certify


def repair_sweep(args, store):
    """Measure local repair for every combination, reusing force weights per puzzle."""
    with args.output.open("x", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["n", "seed", "slack", "sigma", "radius", "force_s", "repair_s", "success"])
        for n in args.n:
            packing, side = store.packing(n), store.side(n)
            started = time.perf_counter()
            weights = lp_hopper._force_weights(packing)
            force_s = time.perf_counter() - started
            for slack, sigma, radius in itertools.product(args.slacks, args.sigmas, args.sweep_radii):
                for seed in args.seeds:
                    z, _, distances, _ = lp_hopper._force_kick(
                        packing, side, np.random.default_rng(seed), (slack,), (sigma,),
                        (radius, radius), weights,
                    )
                    started = time.perf_counter()
                    repaired = repair_disc(z, side + slack, distances, radius)
                    writer.writerow([n, seed, slack, sigma, radius, round(force_s, 6),
                                     round(time.perf_counter() - started, 6), repaired is not None])
                output.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, nargs="+", default=[415, 582, 738, 850])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--compare", action="store_true", help="time both descents from each identical repair")
    parser.add_argument("--slacks", type=float, nargs="+", default=[2e-3, 5e-3, 1e-2])
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.01, 0.03, 0.08])
    parser.add_argument("--radius", type=float, nargs=2, default=[1.5, 3.5])
    parser.add_argument("--local-repair", action="store_true")
    parser.add_argument("--sweep-radii", type=float, nargs="+",
                        help="run a repair-only grid with these fixed radii and every slack and sigma")
    args = parser.parse_args()
    torch.set_num_threads(1)
    store = BestStore()
    for n in args.n:
        if store.packing(n) is None:
            parser.error(f"missing store packing for n={n}")
    if args.sweep_radii:
        return repair_sweep(args, store)
    with args.output.open("x", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["n", "seed", "mode", "store_side", "descent_s", "trial_s", "float_side",
                         "certified_side", "status", "repair_s", "repair_cpu_s", "descent_cpu_s"])
        output.flush()
        for n in args.n:
            packing = store.packing(n)
            for seed in args.seeds:
                print(f"n={n} seed={seed}: preparing force kick", flush=True)
                started = time.perf_counter()
                cpu_start = time.process_time()
                repaired, slack = lp_hopper._prepare_force_trial(
                    packing, store.side(n), np.random.default_rng(seed), args.slacks, args.sigmas,
                    args.radius, local=args.local_repair,
                )
                repair_s = time.perf_counter() - started
                repair_cpu_s = time.process_time() - cpu_start
                for fast in (False, True) if args.compare else (args.fast,):
                    mode = "fast" if fast else "baseline"
                    if repaired is not None:
                        print(f"n={n} seed={seed}: {mode} descent after {repair_s:.1f}s repair", flush=True)
                    descent_start = time.perf_counter()
                    cpu_start = time.process_time()
                    result, side = (None, float("inf")) if repaired is None else lp_hopper._descend_force_trial(
                        repaired, store.side(n), slack, fast=fast
                    )
                    descent_s = time.perf_counter() - descent_start if repaired is not None else 0.0
                    descent_cpu_s = time.process_time() - cpu_start if repaired is not None else 0.0
                    cert = certify(result) if result is not None else None
                    row = [n, seed, mode, store.side(n), round(descent_s, 6),
                           round(repair_s + descent_s, 6), side, cert.side_text if cert and cert.ok else "",
                           cert.reason if cert else "repair failed",
                           round(repair_s, 6), round(repair_cpu_s, 6), round(descent_cpu_s, 6)]
                    writer.writerow(row)
                    output.flush()
                    print(*row, flush=True)
                    if cert is not None:
                        save_candidate(cert, store.side(n))


if __name__ == "__main__":
    main()
