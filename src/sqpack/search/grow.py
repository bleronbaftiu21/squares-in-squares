"""Insertion by growth: add one square to a packing of n-1 squares inside a fixed side L.

A small square (size sigma0) is placed in the largest gap; an LP step (exact SAT linearisation,
like polish/slp.py) then maximises d(sigma) while every square may move, the side staying fixed.
When sigma reaches 1 we have a packing of n unit squares in side L.

All geometry here allows squares of different sizes (half-size h): for two squares i, j with
D = theta_i - theta_j and g = |cos D| + |sin D|, the separation along an axis of i is
|d . axis| - (h_i + h_j g), along an axis of j it is |d . axis| - (h_j + h_i g); the pair is
separated iff the maximum over the four axes is >= 0 (SAT is exact for two convex squares).
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from sqpack.core.packing import Packing

torch.set_default_dtype(torch.float64)


def _sep_np(x, y, t, h, i, j):
    """Exact SAT separation (>= 0 means disjoint) for arrays of pairs i, j."""
    dx, dy = x[j] - x[i], y[j] - y[i]
    D = t[i] - t[j]
    g = np.abs(np.cos(D)) + np.abs(np.sin(D))
    ci, si, cj, sj = np.cos(t[i]), np.sin(t[i]), np.cos(t[j]), np.sin(t[j])
    a1 = np.abs(dx * ci + dy * si) - (h[i] + h[j] * g)
    a2 = np.abs(-dx * si + dy * ci) - (h[i] + h[j] * g)
    a3 = np.abs(dx * cj + dy * sj) - (h[j] + h[i] * g)
    a4 = np.abs(-dx * sj + dy * cj) - (h[j] + h[i] * g)
    return np.maximum.reduce([a1, a2, a3, a4])


def _near_pairs(x, y, h, reach):
    n = x.size
    i, j = np.triu_indices(n, 1)
    lim = (h[i] + h[j]) * np.sqrt(2) + reach
    m = (x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2 <= lim ** 2
    return i[m], j[m]


def _wall_extent(t, h):
    return h * (np.abs(np.cos(t)) + np.abs(np.sin(t)))


def feasible(x, y, t, h, side, tol=0.0) -> float:
    """Worst violation (<= tol means feasible): pairs and walls."""
    i, j = _near_pairs(x, y, h, 0.1)
    worst = -1.0
    if i.size:
        worst = max(worst, float((-_sep_np(x, y, t, h, i, j)).max()))
    e = _wall_extent(t, h)
    worst = max(worst, float((e - x).max()), float((x + e - side).max()),
                float((e - y).max()), float((y + e - side).max()))
    return worst


def _terms(z, hs, i, j, kink):
    """Linearisable constraint terms (each >= 0) for pair i, j with half sizes hs (torch)."""
    xi, yi, ti = z[i, 0], z[i, 1], z[i, 2]
    xj, yj, tj = z[j, 0], z[j, 1], z[j, 2]
    dx, dy = xj - xi, yj - yi
    ci, si, cj, sj = torch.cos(ti), torch.sin(ti), torch.cos(tj), torch.sin(tj)
    cos_d = ci * cj + si * sj
    sin_d = ci * sj - si * cj
    projs = [dx * ci + dy * si, -dx * si + dy * ci, dx * cj + dy * sj, -dx * sj + dy * cj]
    g_val = abs(float(cos_d)) + abs(float(sin_d))
    hi, hj = hs[i], hs[j]
    own = [float(hi) + float(hj) * g_val] * 2 + [float(hj) + float(hi) * g_val] * 2
    k = int(np.argmax([abs(float(v.detach())) - own[q] for q, v in enumerate(projs)]))
    sep = projs[k] * (float(np.sign(float(projs[k].detach()))) or 1.0)
    a_own, a_other = (hi, hj) if k < 2 else (hj, hi)
    out = []
    for a in ([1.0, -1.0] if abs(float(cos_d)) < kink else [float(np.sign(float(cos_d)))]):
        for b in ([1.0, -1.0] if abs(float(sin_d)) < kink else [float(np.sign(float(sin_d)))]):
            out.append(sep - (a_own + a_other * (a * cos_d + b * sin_d)))
    return out


def grow_step(x, y, t, h, new: int, side: float, radius: float, min_gap: float):
    n = x.size
    z = torch.tensor(np.stack([x, y, t], 1), requires_grad=True)
    sig = torch.tensor(2.0 * h[new], requires_grad=True)
    hs = [torch.tensor(float(v)) for v in h]
    hs[new] = sig / 2.0
    kink = max(10 * radius, 1e-9)
    ii, jj = _near_pairs(x, y, h, 4 * radius + 1e-9)
    sep = _sep_np(x, y, t, h, ii, jj) if ii.size else np.zeros(0)
    act = sep < 10 * radius + 1e-9
    rows, cols, vals, rhs = [], [], [], []
    nvar = 3 * n + 1
    r = 0

    def add(term):
        nonlocal r
        gz, gs = torch.autograd.grad(term, [z, sig], retain_graph=True, allow_unused=True)
        g = np.zeros(nvar)
        if gz is not None:
            g[: 3 * n] = gz.numpy().ravel()
        if gs is not None:
            g[3 * n] = float(gs)
        nz = np.nonzero(g)[0]
        rows.extend([r] * nz.size)
        cols.extend(nz.tolist())
        vals.extend((-g[nz]).tolist())  # -(g . u) <= val - min_gap
        tv = float(term.detach())
        rhs.append(tv - min(min_gap, max(tv, 0.0)))  # never demand more clearance than exists
        r += 1

    for a_i, b_j in zip(ii[act], jj[act]):
        for term in _terms(z, hs, int(a_i), int(b_j), kink):
            add(term)
    for k in range(n):
        hk = hs[k]
        ck, sk = torch.cos(z[k, 2]), torch.sin(z[k, 2])
        e_now = float(_wall_extent(np.array([t[k]]), np.array([h[k]]))[0])
        near = [x[k] - e_now, side - e_now - x[k], y[k] - e_now, side - e_now - y[k]]
        if min(near) > 10 * radius + 1e-9:
            continue
        for a in ([1.0, -1.0] if abs(float(ck)) < kink else [float(np.sign(float(ck)))]):
            for b in ([1.0, -1.0] if abs(float(sk)) < kink else [float(np.sign(float(sk)))]):
                e = hk * (a * ck + b * sk)
                for kind, coord in enumerate((z[k, 0], z[k, 0], z[k, 1], z[k, 1])):
                    if near[kind] > 10 * radius + 1e-9:
                        continue
                    add(coord - e if kind in (0, 2) else side - e - coord)
    if r == 0:
        dz = np.zeros((n, 3))
        return dz, radius
    a_ub = coo_matrix((vals, (rows, cols)), shape=(r, nvar)).tocsr()
    b_ub = np.array(rhs) / radius
    cost = np.zeros(nvar)
    cost[-1] = -1.0
    bounds = [(-1.0, 1.0)] * nvar
    bounds[-1] = (0.0, 25.0)  # sigma enters the constraints linearly: larger steps are safe
    res = linprog(cost, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs",
                  options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10})
    if res.status != 0:
        return None
    u = res.x
    return u[:-1].reshape(n, 3) * radius, float(u[-1]) * radius


def largest_gap(p: Packing, side: float, samples: int = 4000, rng=None):
    rng = rng or np.random.default_rng(0)
    pts = rng.uniform(0.02, side - 0.02, (samples, 2))
    c = p.corners()  # (n, 4, 2)
    best, best_d = None, -1.0
    for q in pts:
        # distance from point to each square (approx: to polygon via max of signed axis distances)
        dx = q[0] - p.x
        dy = q[1] - p.y
        ct, st = np.cos(p.theta), np.sin(p.theta)
        u = np.abs(dx * ct + dy * st) - 0.5
        v = np.abs(-dx * st + dy * ct) - 0.5
        outside = np.sqrt(np.maximum(u, 0) ** 2 + np.maximum(v, 0) ** 2)
        d_sq = np.where(np.maximum(u, v) > 0, outside, np.maximum(u, v))
        d = min(float(d_sq.min()), q[0], q[1], side - q[0], side - q[1])
        if d > best_d:
            best, best_d = q, d
    del c
    return best, best_d


def grow_insert(p: Packing, side: float, iters: int = 400, radius: float = 2e-3, rng=None,
                start=None, verbose: bool = False):
    """Insert one square into packing p (side <= side) by growth. Returns (Packing or None, sigma)."""
    q = p.canonical()
    if start is None:
        start, dgap = largest_gap(q, side, rng=rng)
    else:
        dgap = 0.0
    sigma = max(0.02, min(0.5, 1.2 * dgap))
    x = np.append(q.x, start[0])
    y = np.append(q.y, start[1])
    t = np.append(q.theta, 0.0)
    h = np.append(np.full(q.n, 0.5), sigma / 2)
    new = q.n
    if feasible(x, y, t, h, side) > 0:
        sigma = 0.01
        h[new] = sigma / 2
    rmax = radius
    base_worst = max(0.0, feasible(x, y, t, h, side))  # existing exact contacts may sit at 0
    for it in range(iters):
        mg = max(2e-15, 8.0 * radius * radius)
        st = grow_step(x, y, t, h, new, side, radius, mg)
        if st is None:
            radius /= 4
            if radius < 1e-9:
                break
            continue
        dz, ds = st
        nx, ny, nt = x + dz[:, 0], y + dz[:, 1], t + dz[:, 2]
        nh = h.copy()
        nh[new] = min(0.5, h[new] + ds / 2)
        if ds <= 1e-12:
            radius /= 4
            if radius < 1e-9:
                break
            continue
        if feasible(nx, ny, nt, nh, side) <= base_worst:
            x, y, t, h = nx, ny, nt, nh
            radius = min(2 * radius, rmax)
            if verbose and it % 20 == 0:
                print(f"  it {it}: sigma {2 * h[new]:.6f} radius {radius:.1e}", flush=True)
            if h[new] >= 0.5:
                return Packing(x, y, t), 1.0
        else:
            radius /= 4
            if radius < 1e-9:
                break
    return None, 2 * h[new]


def top_gaps(p: Packing, side: float, k: int = 10, samples: int = 20000, rng=None, spacing: float = 1.5):
    """k largest gaps (point, clearance), at least ``spacing`` apart."""
    rng = rng or np.random.default_rng(0)
    pts = rng.uniform(0.02, side - 0.02, (samples, 2))
    ct, st = np.cos(p.theta), np.sin(p.theta)
    d = np.empty(samples)
    for b in range(0, samples, 500):
        q = pts[b:b + 500]
        dx = q[:, 0:1] - p.x[None]
        dy = q[:, 1:2] - p.y[None]
        u = np.abs(dx * ct + dy * st) - 0.5
        v = np.abs(-dx * st + dy * ct) - 0.5
        outside = np.sqrt(np.maximum(u, 0) ** 2 + np.maximum(v, 0) ** 2)
        ds = np.where(np.maximum(u, v) > 0, outside, np.maximum(u, v)).min(1)
        w = np.minimum.reduce([q[:, 0], q[:, 1], side - q[:, 0], side - q[:, 1]])
        d[b:b + 500] = np.minimum(ds, w)
    out = []
    for i in np.argsort(-d):
        if all(np.hypot(*(pts[i] - o[0])) > spacing for o in out):
            out.append((pts[i], float(d[i])))
        if len(out) >= k:
            break
    return out
