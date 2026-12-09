"""Experiment: exact SLP polish sweep over stored packings (find tiny but real certified gains).

    python scripts/run_polish.py --n 2-1000 --workers 4 --hours 2

Public frontier packings are KKT-tight to first order almost everywhere, but not everywhere: an
SLP with exact kink handling and a properly scaled LP (see polish/slp.py) can still find small
descent directions. Every candidate is offered to the store, which certifies it with the official
metric; any accepted gain, however small, is a genuine improvement over the public frontier.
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

from sqpack.experiments.registry import git_commit, log_run, new_exp_id  # noqa: E402
from sqpack.store.best_store import BestStore  # noqa: E402

RADII = (1e-5, 1e-7, 1e-9)


def parse_list(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def _work(job):
    n, packing, iters = job
    warnings.filterwarnings("ignore")
    import torch

    torch.set_num_threads(1)
    from sqpack.polish.slp import slp_polish

    t0 = time.time()
    best_q, best_side = None, packing.side()
    start = packing
    try:
        for r in RADII:
            q, side = slp_polish(start, iters=iters, radius=r)
            if side < best_side:
                best_q, best_side, start = q, side, q
    except Exception as exc:  # one numerical failure must not stop the sweep
        return n, None, float("inf"), time.time() - t0, repr(exc)
    return n, best_q, best_side, time.time() - t0, ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default="2-1000")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count()))
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--store", default="data/store/best")
    ap.add_argument("--iters", type=int, default=40, help="SLP iterations per trust radius")
    ap.add_argument("--rounds", type=int, default=1, help="repeat the sweep while it keeps improving")
    args = ap.parse_args()

    exp_id = new_exp_id()
    store = BestStore(args.store)
    ns = [n for n in parse_list(args.n) if store.packing(n) is not None]
    before = store.total_score()
    before_side = {n: store.side(n) for n in ns}
    t0 = time.time()
    deadline = t0 + args.hours * 3600
    print(f"{exp_id}: SLP polish sweep over {len(ns)} puzzles, {args.workers} workers", flush=True)
    improved, moved = [], []
    ctx = mp.get_context("spawn")
    for rnd in range(args.rounds):
      gained_this_round = len(improved)
      with ctx.Pool(args.workers) as pool:
        it = iter(ns)
        pending = []
        for _ in range(args.workers):
            n = next(it, None)
            if n is not None:
                pending.append(pool.apply_async(_work, ((n, store.packing(n), args.iters),)))
        while pending:
            time.sleep(0.2)
            for res in [r for r in pending if r.ready()]:
                pending.remove(res)
                n, q, side, dt, err = res.get()
                old = store.side(n)
                gap = side - old
                if err:
                    print(f"n={n} error {err}", flush=True)
                elif q is not None and gap < 0:
                    moved.append(n)
                    r = store.offer(q, exp_id=exp_id, source="slp_polish_sweep")
                    if not r.accepted and "not better" in r.reason:
                        # float gate is 1e-13; offer exact strings with any certified gain
                        r = store.offer_rows(n, q.to_strings(), exp_id=exp_id, source="slp_polish_sweep",
                                             min_improvement=0.0)
                    print(f"n={n} slp gap {gap:+.2e} ({dt:.0f}s) -> "
                          f"{'ACCEPTED ' + format(r.new_side, '.13f') if r.accepted else r.reason}", flush=True)
                    if r.accepted:
                        improved.append(n)
                if time.time() < deadline:
                    n = next(it, None)
                    if n is not None:
                        pending.append(pool.apply_async(_work, ((n, store.packing(n), args.iters),)))
      print(f"round {rnd + 1}: {len(improved) - gained_this_round} improved", flush=True)
      if len(improved) == gained_this_round or time.time() >= deadline:
          break
    after = store.total_score()
    big = [n for n in improved if before_side[n] - store.side(n) > 1e-11]
    print(f"real descents (> 1e-11 in side): {[(n, f'{before_side[n] - store.side(n):.2e}') for n in big]}", flush=True)
    print(f"done: moved {len(moved)}, improved {len(improved)}, total {before:.10f} -> {after:.10f} "
          f"({time.time() - t0:.0f}s)", flush=True)
    log_run({
        "exp_id": exp_id, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)),
        "algorithm": "slp polish sweep (radii 1e-5,1e-7,1e-9)", "n_range": args.n,
        "params": json.dumps({"workers": args.workers, "hours": args.hours}),
        "runtime_s": round(time.time() - t0, 1), "n_improved": len(improved),
        "score_before": f"{before:.10f}", "score_after": f"{after:.10f}",
        "delta": f"{after - before:.10f}", "git_commit": git_commit(),
        "notes": json.dumps({"moved": moved}),
    })


if __name__ == "__main__":
    main()
