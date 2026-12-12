"""MILP refill of upright squares around a fixed set of (tilted) squares.

Upright unit squares are placed on a grid of candidate centres with step 1/m, anchored to the
container (x = 0.5 + i/m, y = 0.5 + j/m, up to side - 0.5). Two upright squares overlap iff both
|dx| < 1 and |dy| < 1, i.e. two candidates whose grid indices differ by less than m in both
coordinates. The classic clique cover: for every grid cell (i, j), at most one chosen candidate
lies in the window [i-m+1, i] x [j-m+1, j]. Candidates that overlap a fixed square (exact SAT test)
are removed. HiGHS maximises the number of upright squares.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from sqpack.core.packing import Packing


def _blocked(cx: np.ndarray, cy: np.ndarray, fixed: Packing, gap: float) -> np.ndarray:
    """True where an upright unit square at (cx, cy) overlaps any fixed square (SAT)."""
    out = np.zeros(cx.size, bool)
    for x, y, t in zip(fixed.x, fixed.y, fixed.theta):
        near = (np.abs(cx - x) < 1.3) & (np.abs(cy - y) < 1.3)
        if not near.any():
            continue
        dx, dy = cx[near] - x, cy[near] - y
        c, s = np.cos(t), np.sin(t)
        g = abs(c) + abs(s)
        # axes of the upright square
        a1 = np.abs(dx) - 0.5 * (1 + g)
        a2 = np.abs(dy) - 0.5 * (1 + g)
        # axes of the fixed square
        a3 = np.abs(dx * c + dy * s) - 0.5 * (1 + g)
        a4 = np.abs(-dx * s + dy * c) - 0.5 * (1 + g)
        sep = np.maximum.reduce([a1, a2, a3, a4])
        out[np.nonzero(near)[0][sep < gap]] = True
    return out


def refill(fixed: Packing, side: float, m: int = 4, gap: float = 1e-9, time_limit: float = 120.0,
           need: int | None = None):
    """Max number of upright squares on the 1/m grid that fit with ``fixed`` in side ``side``.

    Returns (Packing of fixed + uprights, number of uprights, solver status message).
    """
    # step >= 1/m and both walls on the grid: candidates m steps apart are >= 1 apart
    span = side - 1.0 - 2 * gap
    nsteps = max(1, int(np.floor(m * span)))
    step = span / nsteps
    nx = nsteps + 1
    xs = 0.5 + gap + step * np.arange(nx)
    gx, gy = np.meshgrid(np.arange(nx), np.arange(nx), indexing="ij")
    gx, gy = gx.ravel(), gy.ravel()
    cx, cy = xs[gx], xs[gy]
    ok = ~_blocked(cx, cy, fixed, gap)
    idx = -np.ones(gx.size, int)
    idx[ok] = np.arange(ok.sum())
    nv = int(ok.sum())
    # clique constraints: for each cell (i, j) sum of candidates with i-m+1 <= gi <= i, same for j <= 1.
    # The step is (1+tiny)/m so that candidates exactly m apart (touching) are allowed.
    rows, cols = [], []
    r = 0
    grid_id = -np.ones((nx, nx), int)
    grid_id[gx[ok], gy[ok]] = idx[ok]
    for i in range(nx):
        for j in range(nx):
            win = grid_id[max(0, i - m + 1): i + 1, max(0, j - m + 1): j + 1]
            v = win[win >= 0]
            if v.size >= 2:
                rows.extend([r] * v.size)
                cols.extend(v.tolist())
                r += 1
    a = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(r, nv)).tocsr()
    c = -np.ones(nv)
    cons = [LinearConstraint(a, -np.inf, 1.0)] if r else []
    opts = {"time_limit": time_limit, "disp": False}
    res = milp(c, constraints=cons, integrality=np.ones(nv), bounds=Bounds(0, 1), options=opts)
    if res.x is None:
        return None, 0, res.message
    sel = np.nonzero(res.x > 0.5)[0]
    pos = np.nonzero(ok)[0][sel]
    up = Packing(cx[pos], cy[pos], np.zeros(pos.size))
    return Packing.concat([fixed, up]), int(pos.size), res.message
