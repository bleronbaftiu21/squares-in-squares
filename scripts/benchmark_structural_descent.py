"""Save and replay six fixed-seed structural repairs against the current store."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from sqpack.core.packing import Packing
from sqpack.polish.slp import slp_polish
from sqpack.search.structural_moves import propose_move, repair_move, same_centres
from sqpack.store.best_store import BestStore
from sqpack.validate.certify import certify

CASES = (
    (371, "row_slide", 0), (371, "band_reangle", 1),
    (462, "band_reangle", 2), (738, "row_slide", 3),
    (738, "band_reangle", 4), (914, "row_slide", 5),
)
SLACK = 0.025


def replay(job):
    folder, case, mode = job
    import torch

    torch.set_num_threads(1)
    n, move, seed = case
    name = f"{n}_{move}"
    seed_path = folder / f"{name}.npz"
    if mode == "baseline" and not seed_path.exists():
        store = BestStore("data/store/best")
        packing = store.packing(n).canonical()
        side = store.side(n)
        while True:
            edit = propose_move(packing, move, np.random.default_rng(seed))
            if edit is not None:
                reference, repaired = repair_move(packing, edit, side, SLACK)
                if repaired is not None and not same_centres(reference, repaired):
                    np.savez(seed_path, z=np.column_stack((repaired.x, repaired.y, repaired.theta)),
                             side=side, seed=seed)
                    break
            seed += len(CASES)
            if seed >= 120:
                raise RuntimeError(f"no repaired seed for {name}")
    with np.load(seed_path) as saved:
        p = Packing(*saved["z"].T)
        side, seed = float(saved["side"]), int(saved["seed"])
    print(f"{mode} {name} seed={seed} start_gap={p.side() - side:+.9g}", flush=True)

    with (folder / f"{name}_{mode}_trace.csv").open("w", buffering=1) as trace:
        trace.write("seconds,side,radius,iteration\n")
        start = time.monotonic()
        times = {str(tol): None for tol in (1e-5, 1e-6)}

        def record(current, radius, iteration=0):
            seconds = time.monotonic() - start
            trace.write(f"{seconds},{current},{radius},{iteration}\n")
            for tol in times:
                if times[tol] is None and current <= side + float(tol):
                    times[tol] = seconds

        record(p.side(), 0.0)
        if mode == "baseline":
            q, final = slp_polish(p, iters=380, radius=0.003, on_accept=record)
            dropped = False
        else:
            from sqpack.polish.structural_descent import structural_descent

            q, final, dropped = structural_descent(
                p, side, radius=0.003, on_accept=record, early_stop=(mode == "fast"),
            )
        elapsed = time.monotonic() - start
    cert = certify(q)
    result = dict(n=n, move=move, seed=seed, store_side=side, final_side=final,
                  certified_side=cert.side, certification=cert.reason, seconds=elapsed,
                  dropped=dropped, timings=times)
    (folder / f"{name}_{mode}.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez(folder / f"{name}_{mode}.npz", z=np.column_stack((q.x, q.y, q.theta)))
    print(mode, result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "fast", "fast-full"))
    parser.add_argument("--folder", type=Path, default=Path("experiments/structural_descent"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--n", type=int, nargs="+", default=(371, 462, 738, 914))
    parser.add_argument("--moves", nargs="+", choices=sorted({case[1] for case in CASES}),
                        default=sorted({case[1] for case in CASES}))
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    jobs = [(args.folder, case, args.mode) for case in CASES if case[0] in args.n and case[1] in args.moves]
    # Start the largest sizes first so the longest solves can overlap.
    jobs.sort(key=lambda job: -job[1][0])
    if args.workers == 1:
        for job in jobs:
            replay(job)
    else:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            pool.map(replay, jobs, chunksize=1)


if __name__ == "__main__":
    main()
