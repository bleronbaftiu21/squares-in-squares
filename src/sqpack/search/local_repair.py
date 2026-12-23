"""Repair a perturbed disc at fixed side, moving only its surrounding patch."""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from sqpack.core import geometry
from sqpack.core.packing import Packing
from sqpack.search.torch_engine import pair_penetration


def _repair_patch(z, side, movable, steps, travel=0.12):
    """Keep only pairs that could meet within the bounded centre displacements."""
    xy = z[:, :2]
    # A square fits in a circle of radius sqrt(1/2), regardless of its angle.
    # Each centre can move by at most sqrt(2) * travel from this seed.
    reach = np.sqrt(2.0) * (1.0 + 2.0 * travel) + 1e-6
    neighbors = cKDTree(xy).query_ball_point(xy[movable], reach)
    pairs = sorted({(min(i, j), max(i, j)) for i, near in zip(movable, neighbors)
                    for j in near if i != j})
    pair_i, pair_j = np.array(pairs, dtype=int).reshape(-1, 2).T
    patch = np.unique(np.concatenate((movable, pair_i, pair_j)))
    pi = torch.from_numpy(np.searchsorted(patch, pair_i))
    pj = torch.from_numpy(np.searchsorted(patch, pair_j))
    active = torch.from_numpy(np.searchsorted(patch, movable))
    fixed = torch.from_numpy(z[patch])
    # A positive target gives the optimizer room to converge before it has to
    # resolve a zero of the squared hinge to machine precision.
    margin = 1e-7
    scale = 1e4
    feasible_loss = scale * (margin / 2.0) ** 2

    def objective(delta):
        d = torch.tensor(delta.reshape(-1, 3), requires_grad=True)
        local = torch.index_add(fixed, 0, active, d)
        x, y, theta = local.T.unsqueeze(1)
        c, s = theta.cos(), theta.sin()
        pen = pair_penetration(x, y, c, s, pi, pj)
        x, y = x[:, active], y[:, active]
        e = 0.5 * (c[:, active].abs() + s[:, active].abs())
        wall = torch.cat((e - x, x + e - side, e - y, y + e - side), dim=1)
        loss = scale * ((pen + margin).relu().square().sum() + (wall + margin).relu().square().sum())
        value = loss.item()
        if value <= feasible_loss:
            return value, np.zeros_like(delta)
        loss.backward()
        return value, d.grad.numpy().ravel()

    result = minimize(objective, np.zeros(3 * len(movable)), jac=True, method="L-BFGS-B",
                      bounds=[(-travel, travel)] * (3 * len(movable)),
                      options={"maxiter": steps, "ftol": 0.0, "gtol": 1e-12, "maxls": 40})
    if not np.isfinite(result.fun) or result.fun > feasible_loss:
        return None
    repaired = z.copy()
    repaired[movable] += result.x.reshape(-1, 3)
    return Packing(*repaired.T, {"source": "force_local_repair", "side": side})


def repair_disc(z: np.ndarray, side: float, distances: np.ndarray, radius: float,
                *, margins=(1.5, 3.0), steps: int = 500) -> Packing | None:
    """Repair the kicked disc and a margin, retrying with a wider patch if needed."""
    return repair_region(z, side, distances, margins=tuple(radius + m for m in margins), steps=steps)


def repair_region(z: np.ndarray, side: float, distances: np.ndarray,
                  *, margins=(1.5, 3.0), steps: int = 500, travel: float = 0.12) -> Packing | None:
    """Repair centres within each margin of the supplied region (distance zero)."""
    if not np.isfinite(z).all():
        return None
    previous_size = 0
    for margin in margins:
        movable = np.flatnonzero(distances <= margin)
        if len(movable) == previous_size:
            continue
        previous_size = len(movable)
        repaired = _repair_patch(z, side, movable, steps, travel=travel)
        if repaired is None:
            continue
        corners = repaired.corners()
        if corners.min() < -1e-12 or corners.max() > side + 1e-12:
            continue
        pairs = geometry.candidate_pairs(corners)
        if np.all(geometry.pair_min_overlap(corners, repaired.theta, pairs) <= 0.0):
            return repaired
    return None
