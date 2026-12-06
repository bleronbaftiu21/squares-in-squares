"""Band of squares tilted by an arbitrary angle alpha, with greedy corner-lattice fill.

Generalises ``diagonal_band`` (alpha = 45 deg). With normal n = (cos a, sin a) and band direction
d = (sin a, -cos a), the band is the strip  n.p in [c, c + m(1+gap) - gap]  of m layers of squares
whose sides are parallel to n and d (rotation angle a). The strip is placed so its centre line
passes through the container centre plus an ``offset`` along n. Remaining space is filled with
axis-aligned unit squares from the four corner lattices, each restricted to its own side.
"""

from __future__ import annotations

import math

import numpy as np

from sqpack.construct.diagonal_band import _corner_lattice
from sqpack.core import geometry
from sqpack.core.packing import Packing

DEFAULT_GAP = 1e-12
_CORNERS = np.array([[0.5, 0.5], [0.5, -0.5], [-0.5, 0.5], [-0.5, -0.5]])  # (along d, along n)


def _centre_interval(alpha: float, side: float, b: float, gap: float) -> tuple[float, float]:
    """Interval of centre positions a (along d) for a square at n-offset b inside [0, side]^2."""
    nx, ny = math.cos(alpha), math.sin(alpha)
    dx, dy = math.sin(alpha), -math.cos(alpha)
    lo, hi = -math.inf, math.inf
    for ca, cb in _CORNERS:
        # corner = (a + ca) d + (b + cb) n ; need gap <= x <= side - gap and same for y
        for comp_d, comp_n in ((dx, nx), (dy, ny)):
            base = ca * comp_d + (b + cb) * comp_n
            # gap <= a*comp_d + base <= side - gap
            if abs(comp_d) < 1e-15:
                if not (gap <= base <= side - gap):
                    return 0.0, -1.0
                continue
            a1 = (gap - base) / comp_d
            a2 = (side - gap - base) / comp_d
            lo = max(lo, min(a1, a2))
            hi = min(hi, max(a1, a2))
    return lo, hi


def band(alpha: float, side: float, m: int, offset: float = 0.0, gap: float = DEFAULT_GAP,
         trim: int = 0, anchor: str = "centre") -> Packing:
    step = 1.0 + gap
    nx, ny = math.cos(alpha), math.sin(alpha)
    dx, dy = math.sin(alpha), -math.cos(alpha)
    centre_level = side / 2.0 * (nx + ny) + offset
    c0 = centre_level - (m * step - gap) / 2.0
    xs, ys = [], []
    for k in range(m):
        b = c0 + k * step + 0.5
        lo, hi = _centre_interval(alpha, side, b, gap)
        if hi < lo:
            continue
        count = math.floor((hi - lo) / step + 1e-12) + 1 - trim
        if count <= 0:
            continue
        if anchor == "low":  # first square touches the low end of the chord
            a = lo + step * np.arange(count)
        elif anchor == "high":
            a = hi - step * np.arange(count)[::-1]
        else:
            mid = (lo + hi) / 2.0
            a = mid + step * (np.arange(count) - (count - 1) / 2.0)
        xs.append(a * dx + b * nx)
        ys.append(a * dy + b * ny)
    if not xs:
        return Packing(np.empty(0), np.empty(0), np.empty(0))
    x, y = np.concatenate(xs), np.concatenate(ys)
    return Packing(x, y, np.full(x.shape[0], alpha))


def fill(base: Packing, side: float, alpha: float, gap: float = DEFAULT_GAP, offset: float = 0.0) -> Packing:
    nx, ny = math.cos(alpha), math.sin(alpha)
    dx, dy = math.sin(alpha), -math.cos(alpha)
    centre_level = side / 2.0 * (nx + ny) + offset
    placed = base
    for corner in ("BL", "TR", "TL", "BR"):
        cand = _corner_lattice(side, corner, gap)
        lv = cand.x * nx + cand.y * ny
        ad = (cand.x - side / 2) * dx + (cand.y - side / 2) * dy
        mask = {"BL": lv < centre_level, "TR": lv > centre_level, "TL": ad < 0, "BR": ad > 0}[corner]
        cand = cand.subset(mask)
        if cand.n == 0:
            continue
        allp = Packing.concat([placed, cand])
        c = allp.corners()
        pairs = geometry.candidate_pairs(c, pad=gap)
        ok = np.ones(cand.n, dtype=bool)
        if pairs.shape[0]:
            ov = geometry.pair_min_overlap(c, allp.theta, pairs)
            nb = placed.n
            for a, b in pairs[ov > -gap / 2.0]:
                if b >= nb:
                    ok[b - nb] = False
                if a >= nb:
                    ok[a - nb] = False
        placed = Packing.concat([placed, cand.subset(ok)])
    return placed


def build(alpha: float, side: float, m: int, offset: float = 0.0, trim: int = 0,
          gap: float = DEFAULT_GAP, anchor: str = "centre") -> Packing:
    p = fill(band(alpha, side, m, offset, gap, trim, anchor), side, alpha, gap, offset)
    p.meta = {"source": f"tilted_band(a={math.degrees(alpha):.4f},L={side:.6f},m={m},"
                        f"off={offset:g},trim={trim},anchor={anchor})"}
    return p


def min_side_for(n: int, alpha: float, m: int, lo: float, hi: float, offset: float = 0.0, trim: int = 0,
                 tol: float = 1e-6, anchor: str = "centre") -> tuple[float, Packing] | None:
    """Smallest side in [lo, hi] (by bisection) whose construction holds >= n squares."""
    p_hi = build(alpha, hi, m, offset, trim, anchor=anchor)
    if p_hi.n < n:
        return None
    while hi - lo > tol:
        mid = (lo + hi) / 2.0
        p = build(alpha, mid, m, offset, trim, anchor=anchor)
        if p.n >= n:
            hi, p_hi = mid, p
        else:
            lo = mid
    return hi, p_hi
