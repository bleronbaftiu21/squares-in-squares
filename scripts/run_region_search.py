"""Experiment: region refill search (GPU repair of re-randomised discs, CPU SLP finish).

    python scripts/run_region_search.py --n 738,456,914 --hours 10 --walkers 64 --seed 1

The GPU (or CPU, if no CUDA) keeps producing candidates: for a target n it cuts a random disc
(radius --rmin..--rmax) out of the stored packing dilated by --slack, re-places the disc's squares
at random in --walkers walkers, repairs them, and keeps the feasible walkers whose arrangement is new
(see ``novel``). Up to four new arrangements per round go to a CPU worker for the exact float64 repair and
SLP descent; improvements are offered to the store (official certification) and later rounds start
from them. Use a different --seed per notebook.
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


def parse_list(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def _finish(job):
    n, zc, side = job
    warnings.filterwarnings("ignore")
    import torch

    torch.set_num_threads(1)
    from sqpack.polish.slp import slp_polish
    from sqpack.search.torch_engine import polish_to_packing

    t0 = time.time()
    try:
        rep = polish_to_packing(zc, side)
        if rep is None:
            return n, None, float("inf"), time.time() - t0
        best, bs = rep, rep.canonical().side()
        for r in (2e-3, 5e-4, 1e-4, 2e-5):
            best, bs = slp_polish(best, iters=60, radius=r)
    except Exception:  # one numerical failure must not stop the run
        return n, None, float("inf"), time.time() - t0
    return n, best, bs, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", required=True)
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--walkers", type=int, default=2048)
    ap.add_argument("--rmin", type=float, default=1.4)
    ap.add_argument("--rmax", type=float, default=2.6)
    ap.add_argument("--slack", type=float, default=0.004)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--store", default="data/store/best")
    args = ap.parse_args()

    import torch

    from sqpack.search.lp_hopper import dilate
    from sqpack.search.region_refill import novel, refill

    device = "cuda" if torch.cuda.is_available() else "cpu"
    exp_id = new_exp_id()
    store = BestStore(args.store)
    targets = [n for n in parse_list(args.n) if store.packing(n) is not None]
    before = store.total_score()
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    t0 = time.time()
    deadline = t0 + args.hours * 3600
    print(f"{exp_id}: region refill on {len(targets)} puzzles, device {device}, {args.workers} CPU workers",
          flush=True)
    improved: dict[int, float] = {}
    diffs: list[float] = []  # finished side minus stored side, shows how close the new structures get
    rounds = feasible = fresh = finished = 0
    ctx = mp.get_context("spawn")
    pending = []
    with ctx.Pool(args.workers) as pool:
        while time.time() < deadline:
            # collect finished CPU jobs
            still = []
            for res in pending:
                if not res.ready():
                    still.append(res)
                    continue
                n, q, side, dt = res.get()
                finished += 1
                diffs.append(side - store.side(n))
                print(f"  finish n={n}: {side - store.side(n):+.3e} ({dt:.0f}s)", flush=True)
                if q is not None and side < store.side(n) - 1e-12:
                    r = store.offer(q, exp_id, source=f"region_refill:{exp_id}")
                    if r.accepted:
                        improved[n] = store.side(n)
                        print(f"  n={n}: {side:.10f} accepted ({dt:.0f}s)", flush=True)
            pending = still
            if len(pending) >= 2 * args.workers:
                time.sleep(1.0)
                continue
            n = targets[rounds % len(targets)]
            rounds += 1
            p = store.packing(n).canonical()
            side0 = store.side(n)
            q = dilate(p, side0, side0 + args.slack)
            quarter = np.mod(q.theta, np.pi / 2)
            tilted = np.nonzero(np.minimum(quarter, np.pi / 2 - quarter) > 1e-3)[0]
            c = int(rng.choice(tilted)) if tilted.size else int(rng.integers(q.n))
            centre = (float(q.x[c]), float(q.y[c]))
            radius = float(rng.uniform(args.rmin, args.rmax))
            z, ok, free = refill(q, side0 + args.slack, centre, radius, args.walkers, gen, device, steps=args.steps)
            new = novel(z, ok, free, np.stack([q.x, q.y, q.theta], 1))
            feasible += int(ok.sum())
            for w in new[:4]:
                fresh += 1
                zc = z[w].detach().cpu().numpy().astype(np.float64)
                pending.append(pool.apply_async(_finish, ((n, zc, side0 + args.slack),)))
            if rounds % 20 == 0:
                print(f"  round {rounds}: feasible {feasible}, novel {fresh}, finished {finished}, improved {len(improved)}, "
                      f"{(time.time() - t0) / 60:.0f} min", flush=True)
        for res in pending:  # let the last jobs finish briefly
            try:
                n, q, side, _ = res.get(timeout=600)
            except Exception:
                continue
            if q is not None and side < store.side(n) - 1e-12 and store.offer(q, exp_id, source=f"region_refill:{exp_id}").accepted:
                improved[n] = store.side(n)
    after = store.total_score()
    print(f"done: {before:.10f} -> {after:.10f}  ({len(improved)} improved, {rounds} rounds)", flush=True)
    log_run({
        "exp_id": exp_id, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)),
        "algorithm": "region refill: random disc re-placement, batched GPU repair, CPU SLP finish",
        "n_range": args.n,
        "params": json.dumps({"walkers": args.walkers, "r": [args.rmin, args.rmax], "slack": args.slack,
                              "seed": args.seed, "device": device}),
        "runtime_s": round(time.time() - t0, 1), "n_improved": len(improved),
        "score_before": f"{before:.10f}", "score_after": f"{after:.10f}",
        "delta": f"{after - before:.10f}", "git_commit": git_commit(),
        "notes": (f"rounds {rounds}, feasible {feasible}, novel {fresh}, finished {finished}, "
                  f"best diff {min(diffs, default=float('inf')):+.2e}"),
    })


if __name__ == "__main__":
    main()
