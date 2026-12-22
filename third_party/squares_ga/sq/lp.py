"""CPU LP polish: fixed-angle contact LP ("reclose") minimizing the container side.

Variables are displacements (dx, dy) per square plus dL (box is [0, L0+dL]^2, origin fixed).
For each pair within reach we freeze one currently-separating SAT axis u (sign s):
    s*u.(c_j - c_i) >= rad + eps   ->  linear in displacements.
The current point is feasible, so the LP never makes things worse; iterate with re-chosen axes.
"""
from __future__ import annotations

import math
import numpy as np
import scipy.sparse as sp
# Preserve the instrumentation hook used by CPU polish/profile scripts.
from .runtime import linprog_highs as linprog

from .core import normalize, pair_list, pair_sep, half_extent, side, canonical_angles

SQRT2 = math.sqrt(2.0)


def _choose_tied_axes(ok, fallback, rng):
    """Choose uniformly among eligible axes, preserving scalar-choice RNG order."""
    counts = ok.sum(axis=1)
    # A high bound of one consumes no randomness, just like choice of a
    # singleton. Empty rows also consume none and use the original best axis.
    ranks = rng.integers(np.maximum(counts, 1))
    return np.where(counts > 0, (ok.cumsum(axis=1) > ranks[:, None]).argmax(axis=1), fallback)


def reclose(p, trust=0.25, rounds=8, eps=1e-9, tie=0.0, rng=None, time_limit=20.0, tol_gain=1e-11,
            grow=0.0, L_ref=None):
    """Returns (p_new, L_new).  p must be (nearly) feasible.

    grow > 0 repairs overlapping proposals: the LP may grow the box by up to `grow` to make
    the configuration feasible again, and the outcome is judged against `L_ref` (the
    incumbent) instead of the input's own side.  Default grow=0 reproduces the original
    monotone behaviour exactly.
    """
    rng = np.random.default_rng() if rng is None else rng
    p = canonical_angles(normalize(np.asarray(p, np.float64)))
    n = len(p)
    L = side(p)
    target = L if L_ref is None else float(L_ref)
    best_p = None
    best_L = math.inf
    stall = 0
    h = half_extent(p[:, 2])
    for _ in range(rounds):
        I, J = pair_list(p, SQRT2 + 2 * SQRT2 * trust + 1e-6)
        sep, a, z, ux, uy, rad = pair_sep(p, I, J)
        m = len(I)
        # axis choice: random among axes within `tie` of the best (all must currently separate)
        absz = np.abs(z)
        best = absz.max(1)
        if tie > 0:
            ok = (absz >= best[:, None] - tie) & (absz - rad[:, None] >= -1e-13)
            pick = _choose_tied_axes(ok, a, rng)
        else:
            pick = a
        rr = np.arange(m)
        zs = z[rr, pick]
        s = np.sign(zs)
        s[s == 0] = 1.0
        vx = s * ux[rr, pick]
        vy = s * uy[rr, pick]
        # s*u.(d0 + dj - di) >= rad + eps   =>  vx*(dxi - dxj) + vy*(dyi - dyj) <= |z| - rad - eps
        rhs_pair = np.abs(zs) - rad - eps
        rows = np.repeat(rr, 4)
        cols = np.stack([I, J, n + I, n + J], 1).ravel()
        vals = np.stack([vx, -vx, vy, -vy], 1).ravel()
        A_pair = sp.csr_matrix((vals, (rows, cols)), shape=(m, 2 * n + 1))
        # walls: x0+dx - h >= 0  -> -dx <= x0 - h ;  x0+dx+h <= L0+dL -> dx - dL <= L0 - x0 - h
        idn = np.arange(n)
        A_w = sp.vstack([
            sp.csr_matrix((-np.ones(n), (idn, idn)), shape=(n, 2 * n + 1)),
            sp.csr_matrix((-np.ones(n), (idn, n + idn)), shape=(n, 2 * n + 1)),
            sp.csr_matrix((np.r_[np.ones(n), -np.ones(n)], (np.r_[idn, idn], np.r_[idn, np.full(n, 2 * n)])),
                          shape=(n, 2 * n + 1)),
            sp.csr_matrix((np.r_[np.ones(n), -np.ones(n)], (np.r_[idn, idn], np.r_[n + idn, np.full(n, 2 * n)])),
                          shape=(n, 2 * n + 1)),
        ])
        b_w = np.r_[p[:, 0] - h, p[:, 1] - h, L - p[:, 0] - h, L - p[:, 1] - h]
        A = sp.vstack([A_pair, A_w]).tocsr()
        b = np.r_[rhs_pair, b_w]
        c = np.zeros(2 * n + 1)
        c[-1] = 1.0
        bounds = [(-trust, trust)] * (2 * n) + [(-1.0, float(grow))]
        res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs",
                      options={"time_limit": time_limit, "primal_feasibility_tolerance": 1e-10,
                               "dual_feasibility_tolerance": 1e-10, "presolve": True})
        if res.status != 0 or res.x is None:
            break
        q = p.copy()
        q[:, 0] += res.x[:n]
        q[:, 1] += res.x[n:2 * n]
        Lq = side(q)
        if Lq < best_L:
            best_p, best_L = q.copy(), Lq
            stall = 0
        else:
            stall += 1
        if grow <= 0.0:
            if not (Lq < L - tol_gain):
                break
        elif stall >= 2:
            break
        p, L = normalize(q), Lq
        h = half_extent(p[:, 2])
    if best_p is not None and best_L < target - tol_gain:
        return normalize(best_p), best_L
    return p, L


def reclose_rect(p, w, h, trust=0.15, rounds=8, eps=1e-9, time_limit=20.0):
    """Gadget LP: squares in [0, w+t] x [0, h+t] with fixed angles; minimise the overhang t.

    p must be (nearly) feasible for some t; returns (p_new, t_new)."""
    p = np.asarray(p, np.float64).copy()
    n = len(p)
    hx = half_extent(p[:, 2])
    p[:, 0] -= (p[:, 0] - hx).min()
    p[:, 1] -= (p[:, 1] - hx).min()

    def over(q):
        return max(0.0, float(np.max(np.maximum(q[:, 0] + hx - w, q[:, 1] + hx - h))))

    t = over(p)
    for _ in range(rounds):
        I, J = pair_list(p, SQRT2 + 2 * SQRT2 * trust + 1e-6)
        m = len(I)
        idn = np.arange(n)
        rows_A, rhs = [], []
        if m:
            sep, a, z, ux, uy, rad = pair_sep(p, I, J)
            rr = np.arange(m)
            zs = z[rr, a]
            s = np.sign(zs)
            s[s == 0] = 1.0
            vx, vy = s * ux[rr, a], s * uy[rr, a]
            rows = np.repeat(rr, 4)
            cols = np.stack([I, J, n + I, n + J], 1).ravel()
            vals = np.stack([vx, -vx, vy, -vy], 1).ravel()
            rows_A.append(sp.csr_matrix((vals, (rows, cols)), shape=(m, 2 * n + 1)))
            rhs.append(np.abs(zs) - rad - eps)
        rows_A += [
            sp.csr_matrix((-np.ones(n), (idn, idn)), shape=(n, 2 * n + 1)),
            sp.csr_matrix((-np.ones(n), (idn, n + idn)), shape=(n, 2 * n + 1)),
            sp.csr_matrix((np.r_[np.ones(n), -np.ones(n)], (np.r_[idn, idn], np.r_[idn, np.full(n, 2 * n)])),
                          shape=(n, 2 * n + 1)),
            sp.csr_matrix((np.r_[np.ones(n), -np.ones(n)], (np.r_[idn, idn], np.r_[n + idn, np.full(n, 2 * n)])),
                          shape=(n, 2 * n + 1)),
        ]
        rhs += [p[:, 0] - hx, p[:, 1] - hx, w + t - p[:, 0] - hx, h + t - p[:, 1] - hx]
        A = sp.vstack(rows_A).tocsr()
        b = np.concatenate(rhs)
        c = np.zeros(2 * n + 1)
        c[-1] = 1.0
        bounds = [(-trust, trust)] * (2 * n) + [(-t, 0.0)]
        res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs",
                      options={"time_limit": time_limit, "primal_feasibility_tolerance": 1e-10,
                               "dual_feasibility_tolerance": 1e-10})
        if res.status != 0 or res.x is None:
            break
        q = p.copy()
        q[:, 0] += res.x[:n]
        q[:, 1] += res.x[n:2 * n]
        tq = over(q)
        if not (tq < t - 1e-11):
            break
        p, t = q, tq
    return p, t


def polish_cycle(p, rng=None, schedule=((0.25, 0.0), (0.15, 0.05), (0.35, 0.15), (0.2, 0.0))):
    """Several reclose passes with different trust radii / random axis ties (Kyle-style IterLP)."""
    rng = np.random.default_rng() if rng is None else rng
    best_p, best_L = p, side(normalize(p))
    for trust, tie in schedule:
        q, Lq = reclose(best_p, trust=trust, tie=tie, rng=rng)
        if Lq < best_L - 1e-12:
            best_p, best_L = q, Lq
    return best_p, best_L