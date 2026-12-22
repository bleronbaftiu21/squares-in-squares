"""Experiment: LP basin hopping on targeted puzzles (dilate -> kick -> repair -> SLP descent).

    python scripts/run_hopper.py --n 206,269,155,199 --hours 11 --workers 4 --seed 0

Round-robin over the targets; each trial kicks the current best packing with a kick size drawn from
--sigmas (the slack grows with the kick, so the repair can succeed). Workers only compute; the main
process offers every improvement to the store, which certifies it with the official metric. When a
puzzle improves, later trials start from the new best (a chain), so gains can accumulate.

Use a different --seed in every parallel notebook so the runs explore different kicks.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from sqpack.experiments.registry import git_commit, log_run, new_exp_id  # noqa: E402
from sqpack.store.best_store import BestStore  # noqa: E402

DEFAULT_TARGETS = "206,269,155,199,234,261,240,209,303,273,295"


def parse_list(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def _work(job):
    n, packing, side0, sigma, seed = job
    warnings.filterwarnings("ignore")
    import torch

    torch.set_num_threads(1)
    from sqpack.search.lp_hopper import force_trial, trial

    rng = np.random.default_rng(seed)
    t0 = time.time()
    try:
        if sigma == "force":
            q, side = force_trial(packing, side0, rng)
        else:
            slack = max(1e-2, 5.0 * sigma)
            iters = min(800, int(400 * max(1.0, slack / 1e-2)))
            q, side = trial(packing, side0, rng, slack=slack, pos_sigma=sigma, slp_iters=iters)
    except Exception as exc:  # a numerical failure in one trial must not stop the run
        return n, sigma, None, float("inf"), time.time() - t0, repr(exc)
    return n, sigma, q, side, time.time() - t0, ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default=DEFAULT_TARGETS)
    ap.add_argument("--sigmas", default="0.003,0.006,0.01",
                    help="kick sizes; 'force' kicks around squares with high contact force")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count()))
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0, help="use a different seed per parallel run")
    ap.add_argument("--store", default="data/store/best")
    args = ap.parse_args()

    exp_id = new_exp_id()
    store = BestStore(args.store)
    targets = [n for n in parse_list(args.n) if store.packing(n) is not None]
    sigmas = [s if s == "force" else float(s) for s in args.sigmas.split(",")]
    before = store.total_score()
    t0 = time.time()
    deadline = t0 + args.hours * 3600
    print(f"{exp_id}: hopper on {targets}, sigmas {sigmas}, {args.workers} workers, seed {args.seed}",
          flush=True)

    rng = np.random.default_rng(args.seed)
    counter = 0
    best_gap = {n: float("inf") for n in targets}  # closest approach (side - store side) per n
    improved: list[int] = []

    def next_job():
        nonlocal counter
        n = targets[counter % len(targets)]
        sigma = sigmas[(counter // len(targets)) % len(sigmas)]
        counter += 1
        return (n, store.packing(n), store.side(n), sigma, int(rng.integers(2**63)))

    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers) as pool:
        pending = [pool.apply_async(_work, (next_job(),)) for _ in range(args.workers)]
        while pending:
            time.sleep(0.5)
            for res in [r for r in pending if r.ready()]:
                pending.remove(res)
                n, sigma, q, side, dt, err = res.get()
                gap = side - store.side(n)
                best_gap[n] = min(best_gap[n], gap)
                msg = f"n={n} sigma={sigma} side={side:.10f} gap={gap:+.2e} ({dt:.0f}s)"
                if err:
                    msg += f" error {err}"
                if q is not None and gap < 0:
                    r = store.offer(q, exp_id=exp_id, source=f"lp_hopper(sigma={sigma},seed={args.seed})")
                    msg += f" -> {'ACCEPTED ' + format(r.new_side, '.12f') if r.accepted else r.reason}"
                    if r.accepted:
                        improved.append(n)
                print(msg, flush=True)
                if time.time() < deadline:
                    pending.append(pool.apply_async(_work, (next_job(),)))

    after = store.total_score()
    print("closest approach per n:", {n: f"{g:+.1e}" for n, g in best_gap.items()}, flush=True)
    print(f"done: {counter} trials, improved {sorted(set(improved))}, total {before:.10f} -> {after:.10f}",
          flush=True)
    log_run({
        "exp_id": exp_id, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)),
        "algorithm": "lp_hopper: dilate -> kick -> torch repair -> SLP descent (chain on best)",
        "n_range": args.n,
        "params": json.dumps({"sigmas": args.sigmas, "seed": args.seed, "workers": args.workers,
                              "trials": counter}),
        "runtime_s": round(time.time() - t0, 1), "n_improved": len(set(improved)),
        "score_before": f"{before:.10f}", "score_after": f"{after:.10f}",
        "delta": f"{after - before:.10f}", "git_commit": git_commit(),
        "notes": json.dumps({n: f"{g:+.1e}" for n, g in best_gap.items() if g < 1}),
    })

if __name__ == "__main__":
    main()
