"""Tilted-core construction: a block of a rotated square lattice inside the container, the rest
filled with upright corner lattices.

This is the structure of the best public packings for n = k^2 + 1 (a lattice rotated by ~21.8
degrees, slope 2/5, in the middle; upright squares around it). The construction is parametrised so
that a search can maximise the number of squares that fit in a fixed side L:

    theta        rotation of the core lattice
    ox, oy       lattice origin (fractional shift of the rotated lattice)
    x0, x1, y0, y1   the axis-aligned box the core squares must lie in

Upright squares are added by ``diagonal_band.lattice_fill`` (corner lattices, clearance-checked).
"""

from __future__ import annotations

import numpy as np

from sqpack.construct.diagonal_band import lattice_fill
from sqpack.core.packing import Packing

GAP = 1e-9


def core_squares(side: float, theta: float, ox: float, oy: float, box: tuple[float, float, float, float],
                 gap: float = GAP) -> Packing:
    x0, x1, y0, y1 = box
    c, s = np.cos(theta), np.sin(theta)
    step = 1.0 + gap
    e = 0.5 * (abs(c) + abs(s))  # half-extent of a rotated unit square
    r = int(np.ceil(1.5 * side)) + 2
    i, j = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1), indexing="ij")
    u = (i.ravel() + ox) * step
    v = (j.ravel() + oy) * step
    x = side / 2 + u * c - v * s
    y = side / 2 + u * s + v * c
    keep = (x - e >= max(x0, 0.0) + gap) & (x + e <= min(x1, side) - gap) & \
           (y - e >= max(y0, 0.0) + gap) & (y + e <= min(y1, side) - gap)
    return Packing(x[keep], y[keep], np.full(int(keep.sum()), theta % (np.pi / 2)))


def build(side: float, theta: float, ox: float, oy: float, box: tuple[float, float, float, float],
          gap: float = GAP, order=("BL", "TR", "TL", "BR")) -> Packing:
    core = core_squares(side, theta, ox, oy, box, gap)
    return lattice_fill(core, side, gap, order=order)


def random_params(rng: np.random.Generator, side: float, theta_range=(0.33, 0.43)):
    theta = rng.uniform(*theta_range)
    ox, oy = rng.uniform(0, 1, 2)
    w = rng.uniform(0.3, 0.75) * side
    h = rng.uniform(0.5, 1.0) * side
    x0 = rng.uniform(0, side - w)
    y0 = rng.uniform(0, side - h)
    return theta, ox, oy, (x0, x0 + w, y0, y0 + h)


def _free_intervals(lo: float, hi: float, blocked: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out, cur = [], lo
    for a, b in sorted(blocked):
        if a > cur:
            out.append((cur, min(a, hi)))
        cur = max(cur, b)
        if cur >= hi:
            break
    if cur < hi:
        out.append((cur, hi))
    return [(a, b) for a, b in out if b - a > 0]


def column_fill(core: Packing, side: float, split: float, gap: float = GAP) -> Packing:
    """Upright columns anchored to the left wall (x < split) and the right wall (x > split).

    In every column, each free vertical interval (between core squares) is filled with as many
    stacked unit squares as fit, so every column gets its own vertical offset.
    """
    c = core.corners()  # (n, 4, 2)
    cxmin, cxmax = c[:, :, 0].min(1), c[:, :, 0].max(1)
    cymin, cymax = c[:, :, 1].min(1), c[:, :, 1].max(1)
    xs, ys = [], []
    step = 1.0 + gap

    def do_column(xl: float) -> None:
        xr = xl + 1.0
        hit = (cxmax > xl - gap) & (cxmin < xr + gap)
        # exact blocking would need the polygon; the AABB of a tilted square is conservative
        blocked = [(cymin[i] - gap, cymax[i] + gap) for i in np.nonzero(hit)[0]]
        for a, b in _free_intervals(0.0, side, blocked):
            m = int(np.floor((b - a + gap) / step))
            for t in range(m):
                xs.append(xl + 0.5)
                ys.append(a + 0.5 + t * step)

    xl = 0.0
    while xl + 1.0 <= split + 1e-12:
        do_column(xl)
        xl += step
    xr = side
    while xr - 1.0 >= split - 1e-12 and xr - 1.0 >= xl - 1e-12:
        do_column(xr - 1.0)
        xr -= step
    up = Packing(np.array(xs), np.array(ys), np.zeros(len(xs)))
    return Packing.concat([core, up])


def build_columns(side: float, theta: float, ox: float, oy: float, box: tuple[float, float, float, float],
                  split: float, gap: float = GAP) -> Packing:
    core = core_squares(side, theta, ox, oy, box, gap)
    return column_fill(core, side, split, gap)


def core_parallelogram(side: float, theta: float, cx: float, cy: float, a: int, b: int,
                       gap: float = GAP) -> Packing:
    """a x b block of the lattice rotated by theta, centred at (cx, cy), clipped to the container."""
    c, s = np.cos(theta), np.sin(theta)
    step = 1.0 + gap
    i, j = np.meshgrid(np.arange(a) - (a - 1) / 2, np.arange(b) - (b - 1) / 2, indexing="ij")
    u, v = i.ravel() * step, j.ravel() * step
    x = cx + u * c - v * s
    y = cy + u * s + v * c
    e = 0.5 * (abs(c) + abs(s))
    keep = (x - e >= gap) & (x + e <= side - gap) & (y - e >= gap) & (y + e <= side - gap)
    return Packing(x[keep], y[keep], np.full(int(keep.sum()), theta % (np.pi / 2)))


def _strip_yrange(poly: np.ndarray, xl: float, xr: float):
    """y-range of the part of a convex polygon (k, 2) inside the vertical strip xl <= x <= xr."""
    ys = [p[1] for p in poly if xl <= p[0] <= xr]
    k = len(poly)
    for t in range(k):
        p, q = poly[t], poly[(t + 1) % k]
        for xv in (xl, xr):
            if (p[0] - xv) * (q[0] - xv) < 0:
                w = (xv - p[0]) / (q[0] - p[0])
                ys.append(p[1] + w * (q[1] - p[1]))
    if not ys:
        return None
    return min(ys), max(ys)


def column_fill_exact(core: Packing, side: float, split: float, gap: float = GAP) -> Packing:
    corners = core.corners()
    cxmin, cxmax = corners[:, :, 0].min(1), corners[:, :, 0].max(1)
    xs, ys = [], []
    step = 1.0 + gap

    def do_column(xl: float) -> None:
        xr = xl + 1.0
        blocked = []
        for i in np.nonzero((cxmax > xl - gap) & (cxmin < xr + gap))[0]:
            r = _strip_yrange(corners[i], xl - gap, xr + gap)
            if r is not None:
                blocked.append((r[0] - gap, r[1] + gap))
        for lo, hi in _free_intervals(0.0, side, blocked):
            m = int(np.floor((hi - lo + gap) / step))
            for t in range(m):
                xs.append(xl + 0.5)
                ys.append(lo + 0.5 + t * step)

    xl = 0.0
    while xl + 1.0 <= split + 1e-12:
        do_column(xl)
        xl += step
    xr = side
    while xr - 1.0 >= split - 1e-12 and xr - 1.0 >= xl - 1e-12:
        do_column(xr - 1.0)
        xr -= step
    return Packing.concat([core, Packing(np.array(xs), np.array(ys), np.zeros(len(xs)))])
