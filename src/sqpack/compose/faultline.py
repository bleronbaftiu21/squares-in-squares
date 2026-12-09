"""Fault-line composition: reuse parts of donor packings and refill the rest with upright rows.

A *fault line* of a packing in [0, S]^2 is a horizontal line y = c that no square crosses (every
square lies entirely below or above it). It cuts the packing into a bottom part (S x c) and a top
part (S x (S - c)). Vertical lines give left/right parts the same way after a 90-degree turn.

Every part is stored as a full-width block: width S_d (donor side), height h, count k, plus how
to recover its squares. A new packing of side L >= S_d is then

    block at the bottom (height h, width S_d)
  + a grid strip to its right:  floor((L - S_d) / step) columns  x  floor(h / step) rows
  + full-width grid rows above: floor((L - h) / step) rows of floor(L / step) squares,

with step = 1 + gap so neighbouring squares keep a clearance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sqpack.core.packing import Packing

GAP = 1e-12
STEP = 1.0 + GAP
TOL = 1e-9


@dataclass
class Block:
    donor_n: int
    donor_side: float
    orient: str  # "bottom" | "top" | "left" | "right"
    cut: float  # fault-line coordinate in the donor's own frame
    height: float  # block height after orienting the part to the bottom
    count: int


def _oriented(p: Packing, orient: str, side: float) -> Packing:
    """Map the donor so that the requested part sits at the bottom of the box."""
    if orient == "bottom":
        return p
    if orient == "top":  # flip vertically
        return Packing(p.x, side - p.y, -p.theta)
    if orient == "left":  # transpose: x <-> y
        return Packing(p.y, p.x, -p.theta)
    if orient == "right":  # transpose then flip
        return Packing(p.y, side - p.x, p.theta)
    raise ValueError(orient)


def find_blocks(p: Packing, donor_n: int) -> list[Block]:
    """All bottom-part blocks for the 4 orientations of a canonical packing."""
    q = p.canonical()
    side = q.side()
    out: list[Block] = []
    for orient in ("bottom", "top", "left", "right"):
        r = _oriented(q, orient, side)
        c = r.corners()
        lo, hi = c[..., 1].min(axis=1), c[..., 1].max(axis=1)
        order = np.argsort(hi)
        hi_sorted = hi[order]
        lo_max_prefix = None  # not needed; we test crossings directly
        for cut in np.unique(np.round(hi_sorted, 12)):
            if cut <= TOL or cut >= side - TOL:
                continue
            crossing = np.any((lo < cut - TOL) & (hi > cut + TOL))
            if crossing:
                continue
            count = int(np.count_nonzero(hi <= cut + TOL))
            out.append(Block(donor_n, side, orient, float(cut), float(cut), count))
        del lo_max_prefix
    return out


def grid_count(width: float, height: float) -> int:
    if width < 1.0 or height < 1.0:
        return 0
    return (math.floor((width + GAP) / STEP + 1e-12)) * (math.floor((height + GAP) / STEP + 1e-12))


def compose_count(block: Block, side: float) -> int:
    """Number of squares in the composed packing of the given side (0 if it does not fit)."""
    if side < block.donor_side - 1e-15:
        return 0
    right = grid_count(side - block.donor_side - GAP, block.height)
    above = grid_count(side, side - block.height - GAP)
    return block.count + right + above


def best_sides(block: Block, n_max: int = 1000) -> dict[int, float]:
    """For each count reachable by this block, the smallest side (candidate sides are where a grid
    row/column of the refill becomes available)."""
    res: dict[int, float] = {}
    base = block.donor_side
    cands = {base}
    for j in range(40):
        cands.add(block.height + GAP + j * STEP)  # rows above
        cands.add(base + GAP + j * STEP)  # columns to the right
        cands.add(float(j) * STEP - GAP if j else 0.0)  # full-width rows of j squares
    for s in sorted(c for c in cands if c >= base and c <= 33.0):
        k = compose_count(block, s)
        if 0 < k <= n_max and s < res.get(k, math.inf):
            res[k] = s
    return res


def build(block: Block, donor: Packing, side: float) -> Packing:
    q = donor.canonical()
    r = _oriented(q, block.orient, q.side())
    c = r.corners()
    keep = c[..., 1].max(axis=1) <= block.cut + TOL
    part = r.subset(keep)
    parts = [part]
    # right strip
    cols = math.floor((side - block.donor_side - GAP + GAP) / STEP + 1e-12)
    rows = math.floor((block.height + GAP) / STEP + 1e-12)
    if cols > 0 and rows > 0:
        i, j = np.meshgrid(np.arange(cols), np.arange(rows), indexing="ij")
        x = block.donor_side + GAP + 0.5 + i.ravel() * STEP
        y = 0.5 + j.ravel() * STEP
        parts.append(Packing(x, y, np.zeros(x.shape[0])))
    # rows above
    cols = math.floor((side + GAP) / STEP + 1e-12)
    rows = math.floor((side - block.height - GAP + GAP) / STEP + 1e-12)
    if cols > 0 and rows > 0:
        i, j = np.meshgrid(np.arange(cols), np.arange(rows), indexing="ij")
        x = 0.5 + i.ravel() * STEP
        y = block.height + GAP + 0.5 + j.ravel() * STEP
        parts.append(Packing(x, y, np.zeros(x.shape[0])))
    out = Packing.concat(parts)
    out.meta = {"source": f"faultline(donor={block.donor_n},{block.orient},cut={block.cut:.6f})"}
    return out
