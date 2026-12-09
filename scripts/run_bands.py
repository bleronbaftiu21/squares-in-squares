"""Experiment: 45-degree diagonal band family (Goebel-type) for all n <= 1000.

    python scripts/run_bands.py [--workers 2]

1. Enumerate (t_lo <= t_hi, m, trim) with side <= 32 in parallel and keep, for every n, the
   smallest side found (float estimate).
2. Rebuild the winner for each n and offer it to the store (certification happens there).
3. Re-run the L-extension / deletion closure on the updated store.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqpack.construct import diagonal_band as db  # noqa: E402
from sqpack.construct.basic import delete_squares, grid, l_extension  # noqa: E402
from sqpack.experiments.registry import git_commit, log_run, new_exp_id  # noqa: E402
from sqpack.store.best_store import BestStore  # noqa: E402

MAX_N = 1000
MAX_SIDE = 32.0
TRIMS = (0, 1, 2, 3)


def _greedy_layer_trims(t_lo: int, t_hi: int, m: int, start: int, count: int) -> tuple[int, list[int]]:
    """Greedy passes over layers: per-layer trim in TRIMS, keep any change that adds squares."""
    trims = [start] * m
    best = count
    for _pass in range(3):  # repeat while a pass still adds squares
        before = best
        for k in range(m):
            for tr in TRIMS:
                if tr == trims[k]:
                    continue
                cand = list(trims)
                cand[k] = tr
                c = db.build(t_lo, t_hi, m, trim=cand).n
                if c > best:
                    best, trims = c, cand
        if best == before:
            break
    return best, trims


def scan_t_lo(t_lo: int, per_layer: bool = False, sides: list[float] | None = None) -> dict[int, tuple[float, tuple]]:
    """Best side per n over all (t_hi >= t_lo, m, trim) for one t_lo.

    With ``per_layer``, configurations whose side would beat the stored side of n+1 also get a
    greedy per-layer trim pass (it can add a square at the same side).
    """
    best: dict[int, tuple[float, tuple]] = {}
    for t_hi in range(max(t_lo, -1), 64):
        for m in range(1, 64):
            side, _ = db.band_side(t_lo, t_hi, m)
            if side > MAX_SIDE:
                break
            top_n, top_trim, top_side = 0, 0, side
            for trim in TRIMS:
                p = db.build(t_lo, t_hi, m, trim=trim)
                if p.n == 0 or p.n > MAX_N:
                    continue
                s = p.side()
                if p.n > top_n:
                    top_n, top_trim, top_side = p.n, trim, s
                if s < math.ceil(math.sqrt(p.n)) - 1e-9 and s < best.get(p.n, (math.inf,))[0]:
                    best[p.n] = (s, (t_lo, t_hi, m, trim))
            if per_layer and sides and 0 < top_n < MAX_N and top_side < sides[top_n + 1] - 1e-9:
                c, trims = _greedy_layer_trims(t_lo, t_hi, m, top_trim, top_n)
                if c > top_n and c <= MAX_N:
                    p = db.build(t_lo, t_hi, m, trim=trims)
                    s = p.side()
                    if s < math.ceil(math.sqrt(p.n)) - 1e-9 and s < best.get(p.n, (math.inf,))[0]:
                        best[p.n] = (s, (t_lo, t_hi, m, trims))
    return best


def closure(store: BestStore, offer) -> None:
    while True:
        changed = False
        for n in range(1, MAX_N + 1):
            base = store.packing(n) or grid(n)
            changed |= offer(l_extension(base), f"l_ext<-{n}")
        for n in range(MAX_N - 1, 0, -1):
            if store.side(n + 1) < store.side(n) - 1e-13:
                donor = store.packing(n + 1)
                if donor is not None:
                    changed |= offer(delete_squares(donor, n), f"delete<-{n + 1}")
        print(f"  closure round: total={store.total_score():.10f}")
        if not changed:
            return


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--per-layer", action="store_true", help="greedy per-layer trims where they can help")
    args = ap.parse_args()

    exp_id = new_exp_id()
    t0 = time.time()
    store = BestStore()
    before = store.total_score()
    improved: set[int] = set()

    def offer(p, tag):
        if p.n > MAX_N:
            return False
        r = store.offer(p, exp_id=exp_id, source=tag)
        if r.accepted:
            improved.add(p.n)
        return r.accepted

    print(f"{exp_id}: scanning band parameters with {args.workers} workers")
    best: dict[int, tuple[float, tuple]] = {}
    sides = [math.inf] + [store.side(n) for n in range(1, MAX_N + 2)]
    t_values = list(range(-1, 64))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for part in ex.map(scan_t_lo, t_values, [args.per_layer] * len(t_values), [sides] * len(t_values)):
            for n, (s, prm) in part.items():
                if s < best.get(n, (math.inf,))[0]:
                    best[n] = (s, prm)
    print(f"  scan done in {time.time() - t0:.0f}s: {len(best)} puzzles beat the grid")

    for n in sorted(best):
        s, (t_lo, t_hi, m, trim) = best[n]
        if s < store.side(n) - 1e-13:
            p = db.build(t_lo, t_hi, m, trim=trim)
            offer(p, p.meta["source"])
    print(f"  after band offers: total={store.total_score():.10f}  improved={len(improved)}")

    closure(store, offer)
    after = store.total_score()
    log_run({
        "exp_id": exp_id, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "algorithm": "45-degree diagonal band (Goebel-type) + corner lattice fill + closure"
                     + (" + per-layer trims" if args.per_layer else ""),
        "n_range": f"1-{MAX_N}",
        "params": json.dumps({"t_lo": "-1..63", "t_hi": ">=t_lo", "m": "1..63", "trim": list(TRIMS),
                              "per_layer": args.per_layer, "max_side": MAX_SIDE, "gap": db.DEFAULT_GAP}),
        "runtime_s": round(time.time() - t0, 1), "n_improved": len(improved),
        "score_before": f"{before:.10f}", "score_after": f"{after:.10f}",
        "delta": f"{after - before:.10f}", "git_commit": git_commit(),
    })
    print(f"done: {before:.10f} -> {after:.10f}  ({len(improved)} puzzles improved, "
          f"{time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
