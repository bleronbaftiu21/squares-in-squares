"""Sequential linear programming (SLP) polish: shrink the side of a packing along feasible directions.

At the current packing, every near-contact (pair or wall with clearance < ``active``) is linearised:

    g_k(z) + grad g_k(z) . dz >= min_gap          (g_k = clearance of contact k)

and an LP minimises dL subject to these constraints and a trust region |dz|_inf <= r. If the
packing is a strict local optimum (KKT-tight) the LP finds no decrease. Otherwise the step is taken,
the result is made exactly feasible by a float64 polish at the new side, and the loop repeats with a
shrinking trust region. Every candidate must still pass the store's certification.

Pair clearance uses the closed form of ``search.torch_engine.pair_penetration``:
g = max_a |d . a| - s  (exact for shallow contacts, which is all that matters here).
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from sqpack.core import geometry
from sqpack.core.packing import Packing
from sqpack.search.torch_engine import pair_penetration


def _active_sets(p: Packing, side: float, active: float):
    c = p.corners()
    pairs = geometry.candidate_pairs(c, pad=active)
    if pairs.shape[0]:
        gap = -geometry.pair_min_overlap(c, p.theta, pairs)
        pairs = pairs[gap < active]
    e = 0.5 * (np.abs(np.cos(p.theta)) + np.abs(np.sin(p.theta)))
    walls = []  # (index, kind) kind: 0 x>=e, 1 x<=L-e, 2 y>=e, 3 y<=L-e
    for k, val in ((0, p.x - e), (1, side - e - p.x), (2, p.y - e), (3, side - e - p.y)):
        for i in np.nonzero(val < active)[0]:
            walls.append((int(i), k))
    return pairs, walls


def _pair_terms(z, i, j, kink: float):
    """Smooth constraint functions for one contact pair (all must stay >= 0).

    clearance = |d . a*| - 0.5 (1 + |cos D| + |sin D|), with a* the current best separating axis.
    The absolute values are replaced by s * value with the current sign s; when a value is within
    ``kink`` of zero both signs are kept, because |v| >= +v and |v| >= -v must both hold.
    """
    xi, yi, ti = z[i, 0], z[i, 1], z[i, 2]
    xj, yj, tj = z[j, 0], z[j, 1], z[j, 2]
    dx, dy = xj - xi, yj - yi
    ci, si, cj, sj = torch.cos(ti), torch.sin(ti), torch.cos(tj), torch.sin(tj)
    projs = [dx * ci + dy * si, -dx * si + dy * ci, dx * cj + dy * sj, -dx * sj + dy * cj]
    k = int(np.argmax([abs(float(v.detach())) for v in projs]))
    sep = projs[k] * float(np.sign(float(projs[k].detach())) or 1.0)
    cos_d = ci * cj + si * sj
    sin_d = ci * sj - si * cj
    out = []
    for a in ([1.0, -1.0] if abs(float(cos_d.detach())) < kink else [float(np.sign(float(cos_d.detach())))]):
        for b in ([1.0, -1.0] if abs(float(sin_d.detach())) < kink else [float(np.sign(float(sin_d.detach())))]):
            out.append(sep - 0.5 * (1.0 + a * cos_d + b * sin_d))
    return out


def slp_step(p: Packing, side: float, radius: float, active: float | None = None, min_gap: float = 2e-15):
    """One LP step. Returns (dz [n,3], dL) or None if no decrease is possible.

    Contacts whose clearance could close within one step are linearised, so the active threshold is
    tied to the trust radius (default 10 * radius, at least 1e-9). Kinks of |.| near zero are handled
    by keeping both signs (see ``_pair_terms``).
    """
    n = p.n
    if active is None:
        active = max(1e-9, 10.0 * radius)
    kink = 10.0 * radius + 1e-12
    pairs, walls = _active_sets(p, side, active)
    z = torch.tensor(np.stack([p.x, p.y, p.theta], 1), dtype=torch.float64, requires_grad=True)
    rows, cols, vals, rhs = [], [], [], []
    nvar = 3 * n + 1  # dz (3n) and dL
    r = 0

    def add(expr, extra_dl: float = 0.0):
        # expr(z) + grad . dz + extra_dl * dL >= min_gap   ->   -grad . dz - extra_dl dL <= expr - min_gap
        nonlocal r
        grad = torch.autograd.grad(expr, z, retain_graph=True)[0].numpy()
        nz = np.nonzero(grad)
        for idx, d in zip(*nz):
            rows.append(r)
            cols.append(3 * int(idx) + int(d))
            vals.append(-grad[idx, d])
        if extra_dl:
            rows.append(r)
            cols.append(3 * n)
            vals.append(-extra_dl)
        rhs.append(float(expr.detach()) - min_gap)
        r += 1

    for i, j in pairs:
        for term in _pair_terms(z, int(i), int(j), kink):
            add(term)
    for i, kind in walls:
        t = z[i, 2]
        c, s_ = torch.cos(t), torch.sin(t)
        signs_c = [1.0, -1.0] if abs(float(c.detach())) < kink else [float(np.sign(float(c.detach())))]
        signs_s = [1.0, -1.0] if abs(float(s_.detach())) < kink else [float(np.sign(float(s_.detach())))]
        coord = z[i, 0] if kind in (0, 1) else z[i, 1]
        for a in signs_c:
            for b in signs_s:
                e = 0.5 * (a * c + b * s_)
                if kind in (0, 2):
                    add(coord - e)
                else:
                    add(side - e - coord, extra_dl=1.0)
    if r == 0:
        return None
    a_ub = coo_matrix((vals, (rows, cols)), shape=(r, nvar)).tocsr()
    cost = np.zeros(nvar)
    cost[-1] = 1.0
    bounds = [(-radius, radius)] * nvar
    res = linprog(cost, A_ub=a_ub, b_ub=np.array(rhs), bounds=bounds, method="highs")
    if res.status != 0 or res.x[-1] > -1e-14:
        return None
    return res.x[:-1].reshape(n, 3), float(res.x[-1])


def slp_polish(p: Packing, iters: int = 30, radius: float = 1e-4, verbose: bool = False):
    """Iterate SLP steps. Returns (best packing, best float side)."""
    q = p.canonical()
    side = q.side()
    best = (q, side)
    for it in range(iters):
        step = slp_step(q, side, radius)
        if step is None:
            radius /= 4.0
            if radius < 1e-10:
                break
            continue
        dz, dl = step
        cand = Packing(q.x + dz[:, 0], q.y + dz[:, 1], q.theta + dz[:, 2], dict(q.meta))
        cand = cand.canonical()
        cs = cand.side()
        c = cand.corners()
        pairs = geometry.candidate_pairs(c, pad=1e-9)
        worst = geometry.pair_min_overlap(c, cand.theta, pairs).max() if pairs.shape[0] else -1.0
        if verbose:
            print(f"    it {it}: dL={dl:.3e} side {cs:.12f} worst overlap {worst:.2e} radius {radius:.1e}")
        if worst <= -1e-15 and cs < best[1]:
            q, side = cand, cs
            best = (cand, cs)
        else:
            radius /= 4.0
            if radius < 1e-10:
                break
    return best
