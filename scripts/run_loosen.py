"""Experiment: loosen-then-squeeze search (own method) on targeted puzzles, many seeds in parallel.

    python scripts/run_loosen.py --n 155,199,209 --workers 8 --hours 8

Each job: dilate by delta, perturb all squares by sigma (16 torch walkers), joint continuation,
repair, exact SLP squeeze (search/loosen_squeeze.py). Improvements are certified by the store.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from sqpack.store.best_store import BestStore  # noqa: E402

DELTAS = (0.05, 0.1, 0.2)
SIGMAS = (0.03, 0.05, 0.1, 0.15)


def _work(job):
    n, p, side0, delta, sigma, seed = job
    warnings.filterwarnings("ignore")
    import torch

    torch.set_num_threads(1)
    from sqpack.search.loosen_squeeze import loosen_squeeze

    t0 = time.time()
    try:
        res = loosen_squeeze(p, side0, delta, sigma, walkers=16, seed=seed)
    except Exception as exc:
        return n, delta, sigma, seed, None, float("inf"), time.time() - t0, repr(exc)
    best = min(res, key=lambda r: r[1])
    return n, delta, sigma, seed, best[0], best[1], time.time() - t0, ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default="155,199,209")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count()))
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--store", default="data/store/best")
    args = ap.parse_args()
    store = BestStore(args.store)
    targets = [int(v) for v in args.n.split(",")]
    rng = np.random.default_rng(args.seed)
    deadline = time.time() + args.hours * 3600
    closest = {n: float("inf") for n in targets}
    k = 0

    def job():
        nonlocal k
        n = targets[k % len(targets)]
        k += 1
        return (n, store.packing(n), store.side(n), float(rng.choice(DELTAS)), float(rng.choice(SIGMAS)),
                int(rng.integers(2**31)))

    print(f"loosen-squeeze on {targets}, {args.workers} workers", flush=True)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        pending = [pool.apply_async(_work, (job(),)) for _ in range(args.workers)]
        while pending:
            time.sleep(1)
            for r in [r for r in pending if r.ready()]:
                pending.remove(r)
                n, d, s, sd, q, side, dt, err = r.get()
                gap = side - store.side(n)
                closest[n] = min(closest[n], gap)
                msg = f"n={n} delta={d} sigma={s} seed={sd}: side {side:.10f} gap {gap:+.3e} ({dt:.0f}s) {err}"
                if q is not None and gap < 0:
                    res = store.offer(q, exp_id="loosen", source=f"loosen_squeeze(d={d},s={s},seed={sd})")
                    msg += f" -> {'ACCEPTED' if res.accepted else res.reason}"
                print(msg, flush=True)
                if time.time() < deadline:
                    pending.append(pool.apply_async(_work, (job(),)))
    print("closest approach:", {n: f"{g:+.2e}" for n, g in closest.items()}, flush=True)


if __name__ == "__main__":
    main()
