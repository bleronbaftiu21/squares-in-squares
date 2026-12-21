"""Rank store-to-target lattice edits, then repair, polish and certify the best."""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from decimal import Decimal, localcontext
from functools import lru_cache
from itertools import count
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from sqpack.compose.block_transfer import (
    apply_disjoint_seams,
    apply_seam,
    apply_upright_seam_rows,
    decompose,
    geometry_cost,
    lattice_seams,
    linear_repair,
    repair,
    signed_angle,
    stitched_strip,
    tighten_orientation,
    trim_conflicts,
    whole_seams,
)
from sqpack.experiments.registry import log_run
from sqpack.store.best_store import BestStore
from sqpack.validate.certify import certify, certify_rows

FIELDS = (
    "n", "store_side", "best_known_side", "certified_side", "delta_store", "delta_best_known",
    "source", "move", "closest_geometry_side", "geometry_overlap", "geometry_source",
    "geometry_move", "ranked", "repaired", "polished", "status",
)
REPORT = ROOT / "docs/block_transfer_results.csv"
STORE_PATH = ROOT / "data/store/best"


@lru_cache(maxsize=1)
def inputs():
    store = BestStore(STORE_PATH)
    targets = {}
    with (ROOT / "docs/gap_targets.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            targets[int(row["n"])] = float(row["best_known_side"])
    return store, targets, sorted(set(store.index) - targets.keys())


@lru_cache(maxsize=24)
def donor(n):
    p = inputs()[0].packing(n).canonical()
    blocks, _ = decompose(p)
    seams = {
        sign: [[*lattice_seams(block, sign)] for block in blocks]
        for sign in (-1, 1)
    }
    return p, blocks, seams


def signature(p):
    angles = np.abs(signed_angle(p.theta))
    tilt = angles > 0.07
    if not tilt.any():
        return 0.0, 0.0
    angle = float(np.median(angles[tilt]))
    band = tilt & (np.abs(angles - angle) <= 0.10)
    xy = np.column_stack((p.x[band], p.y[band]))
    if not len(xy):
        return angle, 0.0
    xy -= xy.mean(axis=0)
    # The minor principal spread is a cheap width proxy even for sheared rows.
    width = math.sqrt(max(0, np.linalg.eigvalsh(xy.T @ xy / len(xy))[0]))
    return angle, width


@lru_cache(maxsize=1000)
def stored_signature(n):
    store, _, _ = inputs()
    p = store.packing(n)
    return signature(p) if p is not None else (0.0, 0.0)


def source_order(n, side, breadth):
    store, _, trusted = inputs()
    target = stored_signature(n)
    pool = [m for m in trusted if m != n + 1]

    def key(m):
        size = store.side(m)
        return abs(size - side) + 0.12 * abs((size - side + 0.5) % 1 - 0.5)

    # Include larger donors for shrinkage and smaller ones for growth even when one
    # side of the target has many more neighbors in the store.
    def fit(m):
        tilt, width = stored_signature(m)
        return key(m) + 0.2 * abs(tilt - target[0]) + 0.012 * abs(width - target[1])

    chosen = set()
    for condition in (lambda m: m < n, lambda m: m > n):
        nearby = sorted((m for m in pool if condition(m)), key=key)[:breadth + 3]
        chosen.update(sorted(nearby, key=fit)[:breadth])
    # Also test fractional-side matches about one board unit away. These are the
    # natural candidates for paired whole-board seams.
    for change in (-1, 1):
        family = [m for m in pool if (n - m) * change > 0 and abs(store.side(m) + change - side) < 0.32]
        chosen.update(sorted(family, key=lambda m: abs(store.side(m) + change - side))[:2])

    return sorted(sorted(chosen), key=fit)


def seam_options(p, blocks, local_seams, n, depth, whole_only=False, anchors=False):
    """Generate edits with exactly the requested number of squares."""
    change = n - p.n
    sign = 1 if change > 0 else -1
    options = []
    for group, seams in enumerate(local_seams[sign]):
        seen = set()
        for seam in seams:
            if seam.change * sign > abs(change) + (8 if sign > 0 or anchors else 0):
                continue
            key = (tuple(seam.removed), tuple(seam.shifted), tuple(seam.copied), tuple(seam.direction))
            if key in seen:
                continue
            seen.add(key)
            options.append((group, seam))
    if not whole_only:
        # Try exact one-block edits first, then insert a full layer and exchange
        # surplus cells against the obstructing part of the donor.
        matches = [(group, s) for group, s in options if s.change == change]
        exchanges = [(group, s) for group, s in options if sign > 0 and s.change > change]
        for candidates, limit in ((matches, depth * 4), (exchanges, depth * 3)):
            candidates.sort(key=lambda x: (abs(x[1].change - change), not x[1].edge, x[0]))
            for group, s in candidates[:limit]:
                q = apply_seam(p, s)
                if anchors and not s.edge:
                    xyz = np.column_stack((q.x, q.y))
                    keep = np.ones(p.n, dtype=bool)
                    keep[s.removed] = False
                    indices = np.concatenate((np.flatnonzero(np.isin(np.flatnonzero(keep),
                                                                     blocks[group].indices)),
                                              np.arange(keep.sum(), q.n)))
                    xyz[indices] -= 0.5 * s.step * s.direction
                    anchored = type(p)(xyz[:, 0], xyz[:, 1], q.theta)
                    if anchored.n > n:
                        anchored = trim_conflicts(anchored, anchored.n - n, len(s.copied))
                    yield anchored, s.family + "+centered"
                if q.n > n:
                    q = trim_conflicts(q, q.n - n, len(s.copied))
                yield q, s.family + ("+exchange" if s.change != change else "")

        # Independent block edits commute. Generate geometry for compatible
        # counts without renumbering the original donor indices between edits.
        pairs = []
        by_change = {}
        for group, s in options:
            if abs(s.change) < abs(change):
                by_change.setdefault(s.change, []).append((group, s))
        for group, s in options:
            if abs(s.change) >= abs(change):
                continue
            for other, t in by_change.get(change - s.change, ()):
                if group >= other:
                    continue
                pairs.append((s, t))
                if len(pairs) >= depth * 4:
                    break
            if len(pairs) >= depth * 4:
                break
        for s, t in pairs:
            yield apply_disjoint_seams(p, (s, t)), s.family + "+" + t.family

        if anchors:
            # Grow one lattice into the space made by shortening a different
            # lattice. Keep their edited cross sections near each other.
            opposite = {}
            for group, seams in enumerate(local_seams[-sign]):
                for s in seams:
                    if abs(s.change) <= 10 and s.edge:
                        opposite.setdefault(s.change, []).append((group, s))
            xy = np.column_stack((p.x, p.y))
            swaps = []
            for group, s in options:
                if not s.edge or (change - s.change) not in opposite:
                    continue
                edited = s.copied if sign > 0 else s.removed
                center = xy[edited].mean(axis=0)
                if sign > 0:
                    center += s.step * s.direction
                for other, t in opposite[change - s.change]:
                    if group == other:
                        continue
                    other_edited = t.removed if sign > 0 else t.copied
                    other_center = xy[other_edited].mean(axis=0)
                    if sign < 0:
                        other_center += t.step * t.direction
                    distance = np.linalg.norm(center - other_center)
                    if distance < 2.5:
                        swaps.append((distance, s, t))
            for _, s, t in sorted(swaps, key=lambda item: item[0])[:depth * 3]:
                yield apply_disjoint_seams(p, (s, t)), "opposed_" + s.family + "+" + t.family

    # Whole-board seams can be oblique. Paired seams are sequenced so the second
    # strip sees any cells added or removed in the first strip.
    if abs(change) > 3:
        for width in (1, 2) if whole_only else (1,):
            whole = list(whole_seams(p, blocks, sign, width))
            matches = [s for s in whole if s.change == change]
            for s in matches[::max(1, math.ceil(len(matches) / (depth * 2)))]:
                yield apply_seam(p, s), "whole_strip"
            if abs(change) < 0.8 * p.side():
                continue
            half = [s for s in whole if 0.25 < s.change / change < 0.75]
            # Sample cuts across the board within each frame and axis.
            directions = {}
            for s in half:
                directions.setdefault(tuple(s.direction), []).append(s)
            for group in directions.values():
                for s in group[::max(1, math.ceil(len(group) / 3))]:
                    q = apply_seam(p, s)
                    matches = list(whole_seams(q, blocks, sign, width, layer_count=abs(n - q.n),
                                              perpendicular_to=s.direction,
                                              tilted_only=sign < 0 and abs(s.angle) <= 0.035))
                    for t in matches[::max(1, math.ceil(len(matches) / 2))]:
                        yield apply_seam(q, t), "whole_strip_pair"


def stitched_options(p, blocks, n, target_side, depth):
    change = n - p.n
    sign = 1 if change > 0 else -1
    amount = abs(change)
    side = p.side()
    if abs(side + sign - target_side) > 0.36:
        return
    if not 0.6 * side <= amount <= 2.4 * side:
        return
    # Sample both axis orders. Try a nearly balanced split, plus its neighbors.
    parts = {max(1, amount // 2 + offset) for offset in (-2, 0, 2)}
    cuts = np.linspace(0.24, 0.76, max(2, min(depth, 5)))
    for axis in (0, 1):
        for fraction in cuts:
            for first, q in stitched_strip(p, blocks, axis, side * fraction, sign, parts).items():
                q = q.canonical()
                fitted, _ = decompose(q)
                for other_fraction in cuts:
                    pair = stitched_strip(q, fitted, 1 - axis, side * other_fraction, sign, {amount - first})
                    if pair:
                        yield pair[amount - first], "stitched_strip_pair"


def rank(n, side, breadth, depth, whole_only, stitch, anchors):
    heap = []
    serial = count()
    ranked = 0
    for m in source_order(n, side, breadth):
        p, blocks, seams = donor(m)
        buckets = {}
        seeds = (stitched_options(p, blocks, n, side, depth) if stitch
                 else seam_options(p, blocks, seams, n, depth, whole_only, anchors))
        for q, move in seeds:
            length, peak, rms = geometry_cost(q)
            merit = length - side + 0.75 * peak + 0.35 * rms
            ranked += 1
            entry = (-merit, next(serial), q, m, move, length, peak)
            bucket = buckets.setdefault(move, [])
            if len(bucket) < 3:
                heapq.heappush(bucket, entry)
            else:
                heapq.heappushpop(bucket, entry)
        heap.extend(entry for bucket in buckets.values() for entry in bucket)
    return sorted(heap, reverse=True), ranked


def precision_transfer(n, side, stored, breadth, deadline):
    """Retain donor decimals for cardinal insertions whose float side is already competitive."""
    store, _, _ = inputs()
    plans = []
    serial = count()
    for m in source_order(n, side, breadth):
        if not 0 < n - m <= 2.4 * side or abs(store.side(m) + 1 - side) > 0.10:
            continue
        p, _, _ = donor(m)
        for first in whole_seams(p, [], 1):
            if time.monotonic() >= deadline:
                break
            remainder = n - m - first.change
            if not 0.3 * side < remainder < 1.6 * side:
                continue
            q = apply_seam(p, first)
            for second in whole_seams(q, [], 1, layer_count=remainder,
                                      perpendicular_to=first.direction):
                length, peak, _ = geometry_cost(apply_seam(q, second))
                if length <= float(stored) + 2e-10 and peak < 2e-12:
                    entry = (length + peak, next(serial), m, first, second)
                    plans.append(entry)
    if not plans:
        return None, None
    plans.sort()
    best = source = None
    gaps = ("5e-15", "8e-15", "3e-15", "1.2e-14", "0")
    shifts = (0, -math.floor(side / 2))
    for _, _, m, first, second in plans[:8]:
        raw = store.rows(m)
        for pitch in gaps:
            gap = Decimal(pitch)
            after_first = apply_upright_seam_rows(raw, first, gap)
            after_second = apply_upright_seam_rows(after_first, second, gap)
            for shift in shifts:
                if time.monotonic() >= deadline:
                    return best, source
                with localcontext(prec=110):
                    rows = [(str(Decimal(x) + shift), str(Decimal(y) + shift), a)
                            for x, y, a in after_second] if shift else after_second
                result = certify_rows(n, rows)
                if result.ok and (best is None or Decimal(result.side_text) < Decimal(best.side_text)):
                    best, source = result, m
                    if Decimal(result.side_text) < stored:
                        return best, source
    return best, source


def search(n, args, deadline):
    store, targets, _ = inputs()
    target, current = targets[n], store.side(n)
    stored = Decimal(store.index.get(n, {}).get("side", str(current)))
    ranked, num_ranked = rank(n, target, args.breadth, args.depth, args.whole_only, args.stitch, args.anchors)
    row = {"n": n, "store_side": current, "best_known_side": target, "ranked": num_ranked,
           "repaired": 0, "polished": 0, "status": "no_geometry"}
    if not ranked:
        return row, None
    _, _, _, source, move, length, peak = ranked[0]
    row.update(closest_geometry_side=length, geometry_overlap=peak, geometry_source=source,
               geometry_move=move, status="no_certified_transfer")
    bank = []
    for index, (_, _, q, m, move, length, peak) in enumerate(ranked[:args.repair]):
        if time.monotonic() >= deadline:
            break
        if args.anchors or args.stitch:
            rotated = tighten_orientation(q)
            if rotated.side() < length - 1e-8:
                q, length = rotated, rotated.side()
        # Start from the best-known side when the donor geometry is close. Give
        # harder seams room to move, then let SLP reclaim the slack.
        floor = max(target, length - min(0.12, peak))
        if index < args.linear and time.monotonic() < deadline - 5:
            repaired = linear_repair(q, radius=min(0.35, 0.15 + peak * 0.30), seconds=2)
            if repaired is not None:
                bank.append((repaired.side(), repaired, m, move + "+linear"))
        for side in (floor, max(floor + 0.045, length + 0.015), length + 0.14):
            repaired = repair(q, side, steps=args.steps, dilation=0.13)
            if repaired is not None:
                bank.append((repaired.side(), repaired, m, move))
                break
    row["repaired"] = len(bank)
    bank.sort(key=lambda item: item[0])
    best = None
    best_source = best_move = None
    if args.precision > 0:
        best, best_source = precision_transfer(n, target, stored, args.breadth,
                                               min(deadline, time.monotonic() + args.precision))
        if best is not None:
            best_move = "whole_strip_pair+decimal"
    for _, _, q, m, move, length, peak in ranked[:3]:
        if length <= current + 1e-8 and peak <= 1e-12 and time.monotonic() < deadline:
            result = certify(q)
            if result.ok and (best is None or Decimal(result.side_text) < Decimal(best.side_text)):
                best, best_source, best_move = result, m, move
    for _, q, m, move in bank:
        if time.monotonic() >= deadline:
            break
        if best is not None and q.side() > best.side + 1e-12:
            break
        result = certify(q)
        if result.ok and (best is None or Decimal(result.side_text) < Decimal(best.side_text)):
            best, best_source, best_move = result, m, move
            break

    polished_variants = set()
    for length, q, m, move in bank:
        if (row["polished"] >= args.polish or time.monotonic() >= deadline - 15
                or length - current > args.polish_gap):
            break
        if (m, move) in polished_variants:
            continue
        polished_variants.add((m, move))
        from sqpack.polish.slp import slp_polish

        polished, _ = slp_polish(q, iters=args.iters, radius=args.radius,
                                 seconds=min(args.slp_seconds, deadline - time.monotonic()))
        row["polished"] += 1
        if best is None or polished.side() < best.side:
            result = certify(polished)
            if result.ok and (best is None or Decimal(result.side_text) < Decimal(best.side_text)):
                best, best_source, best_move = result, m, move

    if best is None:
        return row, None
    difference = Decimal(best.side_text) - stored
    row.update(certified_side=best.side_text, source=best_source, move=best_move,
               delta_store=float(difference), delta_best_known=best.side - target,
               status="gain" if difference < 0 else "above_store")
    return row, best if difference < 0 else None


def save_candidate(result):
    path = ROOT / "data/candidates" / f"n_{result.n:04d}.csv"
    if path.exists():
        with path.open(newline="") as f:
            existing = [(r["x"], r["y"], r["angle"]) for r in csv.DictReader(f)]
        previous = certify_rows(result.n, existing)
        if previous.ok and Decimal(previous.side_text) <= Decimal(result.side_text):
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("square_id", "x", "y", "angle"))
        writer.writerows((i, *row) for i, row in enumerate(result.rows))
    tmp.replace(path)


def save_report(rows):
    previous = {}
    if REPORT.exists():
        with REPORT.open(newline="") as f:
            previous = {int(r["n"]): r for r in csv.DictReader(f)}
    for row in rows:
        n = row["n"]
        old = previous.get(n, {})
        ranked = int(old.get("ranked", 0)) + row["ranked"]
        repaired = int(old.get("repaired", 0)) + row["repaired"]
        polished = int(old.get("polished", 0)) + row["polished"]
        if old.get("certified_side") and (not row.get("certified_side")
                or Decimal(old["certified_side"]) < Decimal(row["certified_side"])):
            row = old
        elif not row.get("certified_side") and old.get("closest_geometry_side"):
            old_merit = float(old["closest_geometry_side"]) + float(old["geometry_overlap"])
            new_merit = row.get("closest_geometry_side", math.inf) + row.get("geometry_overlap", 0)
            if old_merit < new_merit:
                row = old
        previous[n] = dict(row, ranked=ranked, repaired=repaired, polished=polished)
    write_report(REPORT, (previous[n] for n in sorted(previous)))


def write_report(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", required=True)
    parser.add_argument("--targets", nargs="+", type=int)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 5))
    parser.add_argument("--seconds", type=int, default=1050, choices=range(1, 1141), metavar="1..1140")
    parser.add_argument("--breadth", type=int, default=4, help="near donors per direction")
    parser.add_argument("--depth", type=int, default=5, help="seam samples per donor")
    parser.add_argument("--repair", type=int, default=8, help="ranked seeds repaired per target")
    parser.add_argument("--steps", type=int, default=180, help="contact projection iterations")
    parser.add_argument("--polish", type=int, default=1, help="distinct SLP seeds per target")
    parser.add_argument("--iters", type=int, default=16)
    parser.add_argument("--slp-seconds", type=float, default=8)
    parser.add_argument("--radius", type=float, default=0.002)
    parser.add_argument("--polish-gap", type=float, default=0.10)
    parser.add_argument("--whole-only", action="store_true")
    parser.add_argument("--stitch", action="store_true", help="search paired strips fitted to each block")
    parser.add_argument("--anchors", action="store_true", help="also center edited blocks across the seam")
    parser.add_argument("--linear", type=int, default=0, help="fixed-angle LP repairs per target")
    parser.add_argument("--precision", type=float, default=0, help="seconds for decimal cardinal seams")
    args = parser.parse_args()
    if not re.fullmatch(r"CDX-\d{8}-\d{2}", args.exp):
        parser.error("--exp must be a CDX-YYYYMMDD-NN id")
    start = time.monotonic()
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    store, targets, _ = inputs()
    order = sorted(args.targets or [n for n in targets if args.first <= n <= args.last])
    if not order or set(order) - targets.keys() or len(set(order)) != len(order):
        parser.error("select distinct targets from docs/gap_targets.csv")
    rows = []
    pending = iter(order)
    deadline = start + args.seconds
    run_report = ROOT / "experiments" / (args.exp + "_block_transfer.csv")

    def collect(row, candidate):
        rows.append(row)
        if candidate is not None:
            save_candidate(candidate)
        if len(rows) % 10 == 0 or len(order) <= 10 or candidate is not None:
            write_report(run_report, sorted(rows, key=lambda r: r["n"]))
            print(f"{len(rows)}/{len(order)} n={row['n']} {row['status']} "
                  f"delta={row.get('delta_store')} ranked={row['ranked']} "
                  f"polished={row['polished']} elapsed={time.monotonic() - start:.1f}s", flush=True)

    if args.workers == 1:
        for n in order:
            if time.monotonic() >= deadline - 20:
                break
            collect(*search(n, args, deadline))
    else:
        from concurrent.futures import FIRST_COMPLETED, wait

        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            active = {executor.submit(search, n, args, deadline)
                      for n in (next(pending, None) for _ in range(args.workers)) if n is not None}
            while active:
                done, active = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    collect(*future.result())
                    n = next(pending, None)
                    if n is not None and time.monotonic() < deadline - 20:
                        active.add(executor.submit(search, n, args, deadline))

    write_report(run_report, sorted(rows, key=lambda r: r["n"]))
    save_report(rows)
    gain = [r for r in rows if r["status"] == "gain"]
    delta = sum(r["delta_store"] / math.sqrt(r["n"]) for r in gain)
    base = store.total_score()
    git = subprocess.run(["git", "-c", f"safe.directory={ROOT.as_posix()}", "rev-parse", "--short", "HEAD"],
                         cwd=ROOT, capture_output=True, text=True, check=False)
    totals = {field: sum(r[field] for r in rows) for field in ("ranked", "repaired", "polished")}
    notes = dict(coverage=[len(rows), len(order)], status=dict(Counter(r["status"] for r in rows)),
                 **totals, gains={r["n"]: r["delta_store"] for r in gain}, report=str(REPORT.relative_to(ROOT)))
    elapsed = time.monotonic() - start
    log_run({
        "exp_id": args.exp, "started_at": started_at, "algorithm": "lattice block transfer + SAT repair + SLP",
        "n_range": f"{min(order)}-{max(order)} ({len(order)})", "params": json.dumps(vars(args)),
        "runtime_s": round(elapsed, 2), "n_improved": len(gain), "score_before": base,
        "score_after": base + delta, "delta": delta, "git_commit": git.stdout.strip(), "notes": json.dumps(notes),
    }, ROOT / "experiments/log_codex.csv")
    print(f"{elapsed:.1f}s {notes}", flush=True)


if __name__ == "__main__":
    main()
