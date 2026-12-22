"""Geometry, I/O and certification helpers for unit squares in a square.

A packing is an (n, 3) float64 array of (x, y, theta) with theta in radians.
"""
from __future__ import annotations

import math
import os
import numpy as np
import numba as nb

SQRT2 = math.sqrt(2.0)


# ----------------------------------------------------------------------------- geometry
def half_extent(theta):
    return 0.5 * (np.abs(np.cos(theta)) + np.abs(np.sin(theta)))


def bbox(p):
    h = half_extent(p[:, 2])
    return (p[:, 0] - h).min(), (p[:, 1] - h).min(), (p[:, 0] + h).max(), (p[:, 1] + h).max()


def side(p):
    x0, y0, x1, y1 = bbox(p)
    return max(x1 - x0, y1 - y0)


def normalize(p):
    """Translate so the bounding box starts at (0, 0) and centre the shorter axis."""
    p = p.copy()
    x0, y0, x1, y1 = bbox(p)
    L = max(x1 - x0, y1 - y0)
    p[:, 0] += -x0 + 0.5 * (L - (x1 - x0))
    p[:, 1] += -y0 + 0.5 * (L - (y1 - y0))
    return p


def canonical_angles(p):
    """Map angles to (-pi/4, pi/4]; a unit square is invariant under quarter turns."""
    p = p.copy()
    t = np.mod(p[:, 2] + math.pi / 4, math.pi / 2) - math.pi / 4
    t[np.abs(t) < 1e-15] = 0.0
    p[:, 2] = t
    return p


@nb.njit(cache=True)
def _pair_list(x, y, cutoff):
    n = x.shape[0]
    xmin = x.min(); ymin = y.min()
    cs = cutoff
    nx = int((x.max() - xmin) / cs) + 1
    ny = int((y.max() - ymin) / cs) + 1
    head = -np.ones(nx * ny, np.int64)
    nxt = -np.ones(n, np.int64)
    cx = np.empty(n, np.int64); cy = np.empty(n, np.int64)
    for i in range(n):
        cx[i] = int((x[i] - xmin) / cs); cy[i] = int((y[i] - ymin) / cs)
        k = cy[i] * nx + cx[i]
        nxt[i] = head[k]; head[k] = i
    out_i = []
    out_j = []
    c2 = cutoff * cutoff
    for i in range(n):
        for yy in range(max(0, cy[i] - 1), min(ny, cy[i] + 2)):
            for xx in range(max(0, cx[i] - 1), min(nx, cx[i] + 2)):
                j = head[yy * nx + xx]
                while j >= 0:
                    if j > i:
                        dx = x[j] - x[i]; dy = y[j] - y[i]
                        if dx * dx + dy * dy <= c2:
                            out_i.append(i); out_j.append(j)
                    j = nxt[j]
    return np.array(out_i, np.int64), np.array(out_j, np.int64)


def pair_list(p, cutoff=1.5):
    if len(p) < 2:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return _pair_list(np.ascontiguousarray(p[:, 0]), np.ascontiguousarray(p[:, 1]), cutoff)


def pair_sep(p, I, J):
    """Exact SAT separation for unit-square pairs: max_k |d.u_k| - rad.  >0 means disjoint.

    Returns (sep, axis_index, signed z on that axis, ux, uy, rad)."""
    ci, si = np.cos(p[I, 2]), np.sin(p[I, 2])
    cj, sj = np.cos(p[J, 2]), np.sin(p[J, 2])
    dx = p[J, 0] - p[I, 0]
    dy = p[J, 1] - p[I, 1]
    ux = np.stack([ci, -si, cj, -sj], 1)
    uy = np.stack([si, ci, sj, cj], 1)
    z = dx[:, None] * ux + dy[:, None] * uy
    cd = ci * cj + si * sj
    sd = ci * sj - si * cj
    rad = 0.5 * (1 + np.abs(cd) + np.abs(sd))
    a = np.argmax(np.abs(z), 1)
    r = np.arange(len(I))
    za = z[r, a]
    return np.abs(za) - rad, a, z, ux, uy, rad


def min_gap(p, cutoff=1.5):
    I, J = pair_list(p, cutoff)
    if len(I) == 0:
        return np.inf
    sep = pair_sep(p, I, J)[0]
    return float(sep.min())


def repair(p, clearance=1e-10, max_factor=1.001):
    """Dilate centres about the bbox centre so every pair has SAT gap >= clearance.

    Returns (p_new, factor) or (None, factor) if the needed factor exceeds max_factor."""
    I, J = pair_list(p, 1.5)
    if len(I) == 0:
        return p.copy(), 1.0
    sep, a, z, ux, uy, rad = pair_sep(p, I, J)
    za = np.abs(z).max(1)
    need = (rad + clearance) / np.maximum(za, 1e-300)
    f = max(1.0, float(need.max()))
    if f > max_factor:
        return None, f
    x0, y0, x1, y1 = bbox(p)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    q = p.copy()
    q[:, 0] = cx + (p[:, 0] - cx) * f
    q[:, 1] = cy + (p[:, 1] - cy) * f
    # dilation is exact in reals; guard against rounding by one more check
    if min_gap(q) < 0.5 * clearance:
        q2, f2 = repair(q, clearance, max_factor)
        return q2, f * f2
    return q, f


def grid_packing(n):
    k = math.ceil(math.sqrt(n))
    i = np.arange(n)
    return np.stack([(i % k) + 0.5, (i // k) + 0.5, np.zeros(n)], 1)


def grid_L(n):
    return float(math.ceil(math.sqrt(n)))


def score_n(n, L):
    return L / math.sqrt(n) - 1.0


# ----------------------------------------------------------------------------- strings
def fmt(v):
    v = float(v)
    if v == 0.0:
        return "0"
    s = repr(v)
    if "inf" in s or "nan" in s:
        raise ValueError(s)
    return s


def to_rows(p):
    """Rows of decimal strings for the metric (float64-exact literals)."""
    rows = []
    for i, (x, y, t) in enumerate(p):
        rows.append({"square_id": str(i), "x": fmt(x), "y": fmt(y), "angle": fmt(t)})
    return rows


def rows_to_array(rows):
    rows = sorted(rows, key=lambda r: int(r["square_id"]))
    return np.array([[float(r["x"]), float(r["y"]), float(r["angle"])] for r in rows], np.float64)


def certify(n, p, clearance=1e-10, max_factor=1.001):
    """Repair + official-metric check (on float64 literals, which equal their own round trip).

    Returns dict(ok, L, L_str, p, rows, reason)."""
    # Default off outside the farm entrypoints. The reference metric stays
    # available for differential checks and explicit SQ_METRIC_CACHE=0 runs.
    if os.environ.get("SQ_METRIC_CACHE", "0") == "1":
        from . import metric_cached as M
    else:
        from . import metric as M

    p = np.asarray(p, np.float64)
    if p.shape != (n, 3) or not np.isfinite(p).all():
        return dict(ok=False, reason="bad shape/finite")
    p = canonical_angles(normalize(p))
    q, f = repair(p, clearance, max_factor)
    if q is None:
        return dict(ok=False, reason=f"repair factor {f:.3g}")
    q = normalize(q)
    rows = to_rows(q)
    # float64 round trip: the literals are repr() of doubles, so parsing them gives q exactly
    q_rt = rows_to_array(rows)
    if not np.array_equal(q_rt, q):
        return dict(ok=False, reason="round trip mismatch")
    nn, sc, L_str, reason = M.evaluate_single_puzzle(n, rows)
    if reason != "ok":
        return dict(ok=False, reason=reason)
    return dict(ok=True, L=float(L_str), L_str=L_str, p=q, rows=rows, reason="ok", score=sc)