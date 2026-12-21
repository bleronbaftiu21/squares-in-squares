"""Two tilted lattice ribbons joined between independently staggered upright regions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

from sqpack.core import geometry
from sqpack.core.packing import Packing

GAP = 1e-8


@dataclass(frozen=True)
class Ribbon:
    """Lattice angle in radians and centerline slope in container coordinates.

    Width is measured vertically and phases are measured in lattice units.
    Stagger slides every other lattice row along its own direction.
    """

    angle: float
    width: float
    phase_u: float
    phase_v: float
    slope: float = 1.0
    stagger: float = 0.0


def _join(a: Packing, b: Packing, gap: float) -> Packing:
    """Largest compatible subset of two internally feasible sets (bipartite vertex cover)."""
    if not a.n or not b.n:
        return a if a.n else b
    both = Packing.concat([a, b])
    corners = both.corners()
    pairs = geometry.candidate_pairs(corners, pad=gap)
    pairs = pairs[(pairs[:, 0] < a.n) & (pairs[:, 1] >= a.n)]
    pairs = pairs[geometry.pair_min_overlap(corners, both.theta, pairs) > -gap / 2]
    if len(pairs) == 0:
        return both

    source, sink = both.n, both.n + 1
    left = np.arange(a.n)
    right = np.arange(a.n, both.n)
    rows = np.r_[np.full(a.n, source), pairs[:, 0], right]
    cols = np.r_[left, pairs[:, 1], np.full(b.n, sink)]
    capacity = csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)),
                          shape=(both.n + 2, both.n + 2))
    residual = (capacity - maximum_flow(capacity, source, sink).flow).tocsr()
    reached = np.zeros(both.n + 2, dtype=bool)
    reached[source] = True
    queue = [source]
    for node in queue:
        for edge in range(residual.indptr[node], residual.indptr[node + 1]):
            dest = residual.indices[edge]
            if residual.data[edge] > 0 and not reached[dest]:
                reached[dest] = True
                queue.append(dest)
    return both.subset(np.r_[reached[:a.n], ~reached[a.n:both.n]])


def _ribbon(side, joint_x, joint_y, ribbon, first, gap):
    c, s = np.cos(ribbon.angle), np.sin(ribbon.angle)
    step = 1 + gap
    r = int(np.ceil(side * np.sqrt(2))) + 2
    i = np.arange(-r, r + 1)[:, None]
    j = np.arange(-r, r + 1)[None, :]
    # Sliding alternate rows along their own direction preserves lattice clearance.
    u = (i + ribbon.phase_u % 1 + (j % 2) * ribbon.stagger) * step
    v = (j + ribbon.phase_v % 1) * step
    dx, dy = c * u - s * v, s * u + c * v
    x, y = joint_x + dx, joint_y + dy
    extent = (abs(c) + abs(s)) / 2
    keep = ((abs(dy - ribbon.slope * dx) <= ribbon.width / 2)
            & (x >= extent + gap) & (x <= side - extent - gap)
            & (y >= extent + gap) & (y <= side - extent - gap))
    # Overlap the two selections at the joint so the compatibility solve can pick the seam.
    keep &= (dx <= 0.55) if first else (dx >= -0.55)
    return Packing(x[keep], y[keep], np.full(keep.sum(), ribbon.angle))


@njit(cache=True)
def _uprights(side, corners, xmin, xmax, limits, origin, gap):
    """Tile each vertical lane's free intervals, using polygon/strip intersections."""
    step = 1 + gap
    size = int(side / step) + 1
    xs = np.empty(size * size)
    ys = np.empty_like(xs)
    count = 0
    for i in range(len(limits)):
        xl = origin + i * step
        xr = xl + 1
        blocked = []
        for j in range(len(corners)):
            if xmax[j] <= xl - gap or xmin[j] >= xr + gap:
                continue
            p = corners[j]
            lo, hi = np.inf, -np.inf
            for k in range(4):
                px, py = p[k]
                qx, qy = p[(k + 1) % 4]
                if xl - gap <= px <= xr + gap:
                    lo, hi = min(lo, py), max(hi, py)
                for edge in (xl - gap, xr + gap):
                    if (px < edge < qx) or (qx < edge < px):
                        y = py + (qy - py) * (edge - px) / (qx - px)
                        lo, hi = min(lo, y), max(hi, y)
            if lo <= hi:
                blocked.append((lo - gap, hi + gap))
        blocked.sort()
        cursor = max(gap, limits[i] - 0.5)
        # Reverse from the top of each interval to keep wall-facing blocks anchored.
        blocked.append((side - gap, side))
        for lo, hi in blocked:
            top = min(lo, side - gap)
            while top - 1 >= cursor:
                xs[count], ys[count] = xl + 0.5, top - 0.5
                count += 1
                top -= step
            cursor = max(cursor, hi)
    return xs[:count], ys[:count]


def _fill(side, core, joint_x, joint_y, ribbons, low, horizontal, phase, gap):
    corners = core.corners()
    # Reflect into a vertical lane problem above an increasing piecewise-linear seam.
    reverse = low != horizontal
    if horizontal:
        corners = corners[..., ::-1]
    if reverse:
        corners = side - corners
    n_lanes = int(np.floor((side - gap) / (1 + gap)))
    slack = side - gap - n_lanes * (1 + gap)
    origin = gap + slack * phase
    lane = origin + 0.5 + (1 + gap) * np.arange(n_lanes)
    axis = side - lane if reverse else lane
    if horizontal:
        slope = np.where(axis < joint_y, ribbons[0].slope, ribbons[1].slope)
        limits = joint_x + (axis - joint_y) / slope
    else:
        slope = np.where(axis < joint_x, ribbons[0].slope, ribbons[1].slope)
        limits = joint_y + slope * (axis - joint_x)
    if reverse:
        limits = side - limits
    # Permit competition along the seam, especially where it meets the walls.
    xmin = corners[..., 0].min(axis=1)
    xmax = corners[..., 0].max(axis=1)
    x, y = _uprights(side, corners, xmin, xmax, limits - 1.25, origin, gap)
    if reverse:
        x, y = side - x, side - y
    if horizontal:
        x, y = y, x
    return Packing(x, y, np.zeros(len(x)))


def build(side: float, joint_x: float, joint_y: float, first: Ribbon, second: Ribbon,
          horizontal: tuple[bool, bool] = (False, True),
          phases: tuple[float, float] = (0.0, 0.0), gap: float = GAP) -> Packing:
    """Join two tilted ribbons, then fit the upper and lower upright regions.

    The ribbons follow a piecewise linear centerline through the joint. The two
    upright regions independently choose horizontal or vertical lanes and a
    lateral phase in [0, 1] between the wall-aligned extremes.
    """
    if side < 1 + 2 * gap or gap <= 0:
        raise ValueError("side must hold a unit square with clearance")
    if not all(r.slope > 0 and r.width > 0 for r in (first, second)):
        raise ValueError("ribbon slopes and widths must be positive")
    if not all(0 <= phase <= 1 for phase in phases):
        raise ValueError("upright phases must be in [0, 1]")
    core = _join(_ribbon(side, joint_x, joint_y, first, True, gap),
                 _ribbon(side, joint_x, joint_y, second, False, gap), gap)
    upper, lower = (
        _fill(side, core, joint_x, joint_y, (first, second), low, axis, phase, gap)
        for low, axis, phase in zip((False, True), horizontal, phases)
    )
    return Packing.concat([core, _join(upper, lower, gap)],
                          {"source": "split_ribbon", "tilted": core.n})
