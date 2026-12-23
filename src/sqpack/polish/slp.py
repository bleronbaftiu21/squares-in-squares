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

import time
from collections.abc import Callable

import numpy as np
import torch
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from sqpack.core import geometry
from sqpack.core.packing import Packing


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


def _build_rows(p: Packing, side: float, pairs, walls, kink: float, min_gap: float, *,
                row_keys=None, wall_kink: float | None = None):
    """Linearised contact rows with closed-form gradients (same terms as ``_pair_terms``).

    Row k encodes  g_k + grad g_k . dz (+ dL for top/right walls) >= min_gap  as
    -grad . dz - extra * dL <= g_k - min_gap.  Analytic gradients replace one autograd call per
    row, which was ~70% of an SLP step.
    """
    n = p.n
    x, y, t = p.x, p.y, p.theta
    rows, cols, vals, rhs, owners = [], [], [], [], []
    r = 0
    if len(pairs):
        pairs = np.asarray(pairs, dtype=int)
        i, j = pairs[:, 0], pairs[:, 1]
        dx, dy = x[j] - x[i], y[j] - y[i]
        ci, si, cj, sj = np.cos(t[i]), np.sin(t[i]), np.cos(t[j]), np.sin(t[j])
        projs = np.stack([dx * ci + dy * si, -dx * si + dy * ci, dx * cj + dy * sj, -dx * sj + dy * cj], 1)
        # d proj / d(xj, yj, ti, tj); d/d(xi, yi) = -d/d(xj, yj)
        g_xj = np.stack([ci, -si, cj, -sj], 1)
        g_yj = np.stack([si, ci, sj, cj], 1)
        g_ti = np.stack([-dx * si + dy * ci, -dx * ci - dy * si, 0 * dx, 0 * dx], 1)
        g_tj = np.stack([0 * dx, 0 * dx, -dx * sj + dy * cj, -dx * cj - dy * sj], 1)
        k = np.argmax(np.abs(projs), 1)
        ar = np.arange(len(i))
        sg = np.sign(projs[ar, k])
        sg[sg == 0] = 1.0
        sep = sg * projs[ar, k]
        s_xj, s_yj, s_ti, s_tj = sg * g_xj[ar, k], sg * g_yj[ar, k], sg * g_ti[ar, k], sg * g_tj[ar, k]
        cos_d = ci * cj + si * sj
        sin_d = ci * sj - si * cj
        for m in range(len(i)):
            sa = [1.0, -1.0] if abs(cos_d[m]) < kink else [float(np.sign(cos_d[m]))]
            sb = [1.0, -1.0] if abs(sin_d[m]) < kink else [float(np.sign(sin_d[m]))]
            ii, jj = int(i[m]), int(j[m])
            for a in sa:
                for b in sb:
                    val = sep[m] - 0.5 * (1.0 + a * cos_d[m] + b * sin_d[m])
                    # d cos_d/d ti = sin_d, d cos_d/d tj = -sin_d; d sin_d/d ti = -cos_d, d/d tj = cos_d
                    gti = s_ti[m] - 0.5 * (a * sin_d[m] - b * cos_d[m])
                    gtj = s_tj[m] - 0.5 * (-a * sin_d[m] + b * cos_d[m])
                    for col, gv in ((3 * ii, -s_xj[m]), (3 * ii + 1, -s_yj[m]), (3 * ii + 2, gti),
                                    (3 * jj, s_xj[m]), (3 * jj + 1, s_yj[m]), (3 * jj + 2, gtj)):
                        if gv != 0.0:
                            rows.append(r)
                            cols.append(col)
                            vals.append(-gv)
                    rhs.append(val - min_gap)
                    owners.append((ii, jj))
                    if row_keys is not None:
                        row_keys.append((ii, jj, a, b))
                    r += 1
    if wall_kink is None:
        wall_kink = kink
    for i_, kind in walls:
        c, s_ = np.cos(t[i_]), np.sin(t[i_])
        signs_c = [1.0, -1.0] if abs(c) < wall_kink else [float(np.sign(c))]
        signs_s = [1.0, -1.0] if abs(s_) < wall_kink else [float(np.sign(s_))]
        coord_col = 3 * i_ + (0 if kind in (0, 1) else 1)
        coord = x[i_] if kind in (0, 1) else y[i_]
        for a in signs_c:
            for b in signs_s:
                e = 0.5 * (a * c + b * s_)
                de = 0.5 * (-a * s_ + b * c)
                if kind in (0, 2):
                    val, gc, extra = coord - e, 1.0, 0.0
                else:
                    val, gc, extra = side - e - coord, -1.0, 1.0
                rows += [r, r]
                cols += [coord_col, 3 * i_ + 2]
                vals += [-gc, de]
                if extra:
                    rows.append(r)
                    cols.append(3 * n)
                    vals.append(-extra)
                rhs.append(val - min_gap)
                owners.append((int(i_), -1))
                if row_keys is not None:
                    row_keys.append((i_, -1 - kind, a, b))
                r += 1
    return rows, cols, vals, rhs, owners


def slp_step(p: Packing, side: float, radius: float, active: float | None = None, min_gap: float = 2e-15,
             return_duals: bool = False, time_limit: float | None = None, *, _warm=None,
             _method: str = "highs"):
    """One LP step. Returns (dz [n,3], dL) or None if no decrease is possible.

    Contacts whose clearance could close within one step are linearised, so the active threshold is
    tied to the trust radius (default 10 * radius, at least 1e-9). Kinks of |.| near zero are handled
    by keeping both signs (see ``_pair_terms``).
    """
    if (_warm is not None or _method != "highs") and time_limit is not None:
        deadline = time.monotonic() + time_limit
    else:
        deadline = None
    n = p.n
    if active is None:
        active = max(1e-9, 10.0 * radius)
    # A sign branch dominates its opposite throughout the trust box when
    # its sine or cosine cannot change sign in the linearization. Relative
    # angles move by at most 2r and wall angles move by at most r.
    fast = _warm is not None and not return_duals
    kink = (2.0 if fast else 10.0) * radius + 1e-12
    wall_kink = radius + 1e-12 if fast else None
    pairs, walls = _active_sets(p, side, active)
    row_keys = [] if fast else None
    rows, cols, vals, rhs, owners = _build_rows(
        p, side, pairs, walls, kink, min_gap, row_keys=row_keys, wall_kink=wall_kink,
    )
    nvar = 3 * n + 1  # dz (3n) and dL
    r = len(rhs)
    if r == 0:
        return None
    # Solve in units of the trust radius (dz = radius * u, |u| <= 1). HiGHS' feasibility tolerance
    # (~1e-7 absolute) is far above the 1e-9..1e-15 clearances we need; unscaled, the LP silently
    # violated contact constraints and every such step was rejected as overlapping.
    a_ub = coo_matrix((vals, (rows, cols)), shape=(r, nvar)).tocsr()
    b_ub = np.array(rhs) / radius
    cost = np.zeros(nvar)
    cost[-1] = 1.0
    bounds = [(-1.0, 1.0)] * nvar
    options = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}
    if time_limit is not None:
        options["time_limit"] = time_limit
    u = None
    if fast:
        if deadline is not None:
            options["time_limit"] = deadline - time.monotonic()
            if options["time_limit"] <= 0:
                return None
        # A row with this much slack holds for every point of the scaled box.
        keep = b_ub < np.asarray(abs(a_ub).sum(axis=1)).ravel() + 1e-10
        u, resolved = _warm.solve_checked(
            cost, a_ub[keep], b_ub[keep], [key for key, needed in zip(row_keys, keep) if needed], options,
        )
        if u is None and resolved:
            return None
        if u is not None and (a_ub @ u - b_ub).max() * radius > 0.5 * min_gap:
            u = None
    if u is None:
        if deadline is not None:
            options["time_limit"] = deadline - time.monotonic()
            if options["time_limit"] <= 0:
                return None
        res = linprog(cost, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method=_method, options=options)
        if _method == "highs-ipm" and res.status == 4:
            # Recover from numerical errors in the interior-point solve using
            # the same model and the remaining time for this step.
            if deadline is not None:
                options["time_limit"] = deadline - time.monotonic()
                if options["time_limit"] <= 0:
                    return None
            res = linprog(cost, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs", options=options)
        if res.status != 0:
            return None
        if return_duals:
            return owners, np.abs(res.ineqlin.marginals)
        u = res.x
    # reject solutions that still violate a constraint beyond what min_gap absorbs
    viol = (a_ub @ u - b_ub).max() * radius
    if viol > 0.5 * min_gap:
        return None
    dl = float(u[-1]) * radius
    if dl > -1e-14:
        return None
    return u[:-1].reshape(n, 3) * radius, dl


def slp_polish(p: Packing, iters: int = 30, radius: float = 1e-4, verbose: bool = False,
               seconds: float | None = None, *, fast: bool = False,
               method: str = "highs",
               on_accept: Callable[[float, float, int], bool | None] | None = None):
    """Iterate SLP and return (best packing, best float side). Fast mode reuses LP bases.

    The HiGHS method only changes how the LP is solved.
    Optionally report the side, trust radius, and iteration count at each accepted
    step. A callback returning False stops the descent after retaining that step.
    """
    warm = None
    if fast:
        from sqpack.polish._warm_lp import warm_solver

        warm = warm_solver()
    q = p.canonical()
    side = q.side()
    best = (q, side)
    rmax = radius
    deadline = time.monotonic() + seconds if seconds is not None else None
    for it in range(iters):
        remaining = deadline - time.monotonic() if deadline is not None else None
        if remaining is not None and remaining <= 0:
            break
        # margin ~ radius^2 absorbs the second-order error of the linearised contacts
        step = slp_step(q, side, radius, min_gap=max(2e-15, 8.0 * radius * radius),
                        time_limit=remaining, _warm=warm, _method=method)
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
            if on_accept is not None and on_accept(cs, radius, it + 1) is False:
                break
            radius = min(2.0 * radius, rmax)  # trust region: grow again after a success
        else:
            radius /= 4.0
            if radius < 1e-10:
                break
    return best


def contact_forces(p: Packing, radius: float = 1e-6) -> np.ndarray:
    """Per-square sum of LP dual values (contact 'forces') at a KKT-tight packing.

    Squares carrying large forces belong to the rigid chain that fixes the side; deleting or moving
    one of them is what can let the packing shrink.
    """
    q = p.canonical()
    out = slp_step(q, q.side(), radius, active=1e-7, min_gap=0.0, return_duals=True)
    f = np.zeros(q.n)
    if out is None:
        return f
    owners, duals = out
    for (i, j), d in zip(owners, duals):
        f[i] += d
        if j >= 0:
            f[j] += d
    return f
