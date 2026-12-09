"""Experiment: random-start joint (side + positions) minimisation with PyTorch, many walkers.

    python scripts/run_torch_search.py --n 2-120 --walkers 128 --seeds 1 [--device cuda]

For every n (skipping perfect squares and n = k^2 - 1, where the grid is proven optimal), run
``joint_minimize`` from random starts, polish the best walkers in float64 and offer them to the
store (certification happens there). Seeded starts from constructions did not help in tests
(the constructions are rigid), so this script uses random starts only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqpack.experiments.registry import git_commit, log_run, new_exp_id  # noqa: E402
from sqpack.search.torch_engine import PackingSearch, joint_minimize, polish_to_packing  # noqa: E402
from sqpack.store.best_store import BestStore  # noqa: E402


def parse_range(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def grid_is_proven(n: int) -> bool:
    k = math.ceil(math.sqrt(n))
    return n in (k * k, k * k - 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default="2-120")
    ap.add_argument("--walkers", type=int, default=128)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--steps", type=int, default=600, help="Adam steps per mu level")
    ap.add_argument("--polish", type=int, default=8, help="best walkers to polish per run")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--dtype", choices=["float32", "float64"], default="float64",
                    help="search precision; feasibility is always decided by the float64 polish. "
                         "Use float32 on GPUs with slow float64 (e.g. Kaggle T4)")
    ap.add_argument("--hours", type=float, default=0.0, help="stop cleanly after this many hours")
    ap.add_argument("--store", default="data/store/best")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    exp_id = new_exp_id()
    store = BestStore(args.store)
    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    before = store.total_score()
    t0 = time.time()
    improved = []
    ns = [n for n in parse_range(args.n) if not grid_is_proven(n)]
    print(f"{exp_id}: {len(ns)} puzzles, {args.walkers} walkers x {args.seeds} seeds on {args.device}")
    for idx, n in enumerate(ns):
        if args.hours and time.time() - t0 > args.hours * 3600:
            print(f"time budget reached after {idx} puzzles", flush=True)
            break
        tn = time.time()
        eng = PackingSearch(n, device=args.device, dtype=dtype)
        start = store.side(n) + 0.3
        for seed in range(args.seeds):
            gen = torch.Generator(device=eng.device).manual_seed(1000 * n + seed)
            z = eng.random_init(start, args.walkers, gen)
            z, sides, _ = joint_minimize(eng, z, start, steps_per_mu=args.steps)
            for k in torch.argsort(sides)[: args.polish].tolist():
                if float(sides[k]) >= store.side(n) - 1e-9:
                    break
                p = polish_to_packing(z[k].cpu().double().numpy(), float(sides[k]))
                if p is None:
                    continue
                r = store.offer(p, exp_id=exp_id, source=f"torch_joint(seed={seed})")
                if r.accepted:
                    improved.append(n)
                    print(f"  n={n:4d}  {r.old_side:.6f} -> {r.new_side:.6f}", flush=True)
                    break
        print(f"  [{idx + 1}/{len(ns)}] n={n} best walker side={float(sides.min()):.5f} "
              f"store={store.side(n):.5f} ({time.time() - tn:.0f}s)", flush=True)
    after = store.total_score()
    log_run({
        "exp_id": exp_id, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "algorithm": "torch joint side+position minimisation, random starts, float64 polish",
        "n_range": args.n,
        "params": json.dumps({"walkers": args.walkers, "seeds": args.seeds, "steps_per_mu": args.steps,
                              "device": args.device, "dtype": args.dtype}),
        "runtime_s": round(time.time() - t0, 1), "n_improved": len(set(improved)),
        "score_before": f"{before:.10f}", "score_after": f"{after:.10f}",
        "delta": f"{after - before:.10f}", "git_commit": git_commit(),
    })
    print(f"done: {before:.10f} -> {after:.10f}  ({len(set(improved))} improved, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
