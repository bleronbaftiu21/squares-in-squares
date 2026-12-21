"""Vectorised geometry of unit squares: corners, candidate pairs and SAT overlap.

Conventions follow the official metric exactly (corner order, axes, AABB padding), so that
our fast checks make the same decisions as the official float stage.
"""

from __future__ import annotations

import numpy as np
from numba import njit

AABB_PAD = 1e-7  # same padding as the official sort-and-sweep


def corners(x: np.ndarray, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Corners of unit squares, shape (n, 4, 2), in the official metric's order."""
    c = np.cos(theta)
    s = np.sin(theta)
    h = 0.5
    dx1, dy1 = h * c - h * s, h * s + h * c
    dx2, dy2 = -h * c - h * s, -h * s + h * c
    out = np.empty((x.shape[0], 4, 2), dtype=np.float64)
    out[:, 0, 0], out[:, 0, 1] = x + dx1, y + dy1
    out[:, 1, 0], out[:, 1, 1] = x + dx2, y + dy2
    out[:, 2, 0], out[:, 2, 1] = x - dx1, y - dy1
    out[:, 3, 0], out[:, 3, 1] = x - dx2, y - dy2
    return out


def aabbs(corner_arr: np.ndarray, pad: float = AABB_PAD) -> np.ndarray:
    """Axis-aligned bounding boxes (xmin, ymin, xmax, ymax), shape (n, 4)."""
    lo = corner_arr.min(axis=1) - pad
    hi = corner_arr.max(axis=1) + pad
    return np.concatenate([lo, hi], axis=1)


@njit(cache=True)
def _sweep_pairs(boxes: np.ndarray, order: np.ndarray) -> np.ndarray:
    n = boxes.shape[0]
    cap = 16 * n + 16
    out = np.empty((cap, 2), dtype=np.int64)
    m = 0
    for a in range(n):
        i = order[a]
        for b in range(a + 1, n):
            j = order[b]
            if boxes[j, 0] > boxes[i, 2]:
                break
            if not (boxes[i, 2] < boxes[j, 0] or boxes[j, 2] < boxes[i, 0]
                    or boxes[i, 3] < boxes[j, 1] or boxes[j, 3] < boxes[i, 1]):
                if m == cap:
                    bigger = np.empty((cap * 2, 2), dtype=np.int64)
                    bigger[:cap] = out
                    out = bigger
                    cap *= 2
                if i < j:
                    out[m, 0], out[m, 1] = i, j
                else:
                    out[m, 0], out[m, 1] = j, i
                m += 1
    return out[:m]


def candidate_pairs(corner_arr: np.ndarray, pad: float = AABB_PAD) -> np.ndarray:
    """Pairs (i, j) whose padded AABBs overlap — the same pairs the official metric tests."""
    return aabb_candidate_pairs(aabbs(corner_arr, pad))


def aabb_candidate_pairs(boxes: np.ndarray) -> np.ndarray:
    """Sweep precomputed boxes in xmin, ymin, xmax, ymax order."""
    if boxes.shape[0] < 2:
        return np.empty((0, 2), dtype=np.int64)
    order = np.argsort(boxes[:, 0], kind="stable")
    return _sweep_pairs(boxes, order)


def pair_min_overlap(corner_arr: np.ndarray, theta: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """For each pair, the minimum over the 4 SAT axes of the projection overlap.

    > 0  : the squares overlap (penetration depth along the best separating direction)
    <= 0 : the squares are separated (or touching) along at least one axis
    """
    if pairs.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    i, j = pairs[:, 0], pairs[:, 1]
    ci, cj = corner_arr[i], corner_arr[j]  # (m, 4, 2)
    ti, tj = theta[i], theta[j]
    axes = np.stack(
        [
            np.stack([np.cos(ti), np.sin(ti)], axis=1),
            np.stack([-np.sin(ti), np.cos(ti)], axis=1),
            np.stack([np.cos(tj), np.sin(tj)], axis=1),
            np.stack([-np.sin(tj), np.cos(tj)], axis=1),
        ],
        axis=1,
    )  # (m, 4 axes, 2)
    pi_ = np.einsum("mkd,mcd->mkc", axes, ci)  # (m, axes, corners)
    pj_ = np.einsum("mkd,mcd->mkc", axes, cj)
    overlap = np.minimum(pi_.max(axis=2), pj_.max(axis=2)) - np.maximum(pi_.min(axis=2), pj_.min(axis=2))
    return overlap.min(axis=1)
