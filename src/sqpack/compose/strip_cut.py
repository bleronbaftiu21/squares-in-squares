"""Strip removal by minimum vertex cut: (n, L) -> (n - r, L - h).

This is the inverse of the L-extension. To lower the height of a packing in [0, L]^2 by ``h``,
every square is put in one of three sets:

    A  shifted down by h          (needs bottom >= h)
    B  kept in place              (needs top <= L - h)
    R  removed

The only other condition is that a shifted square must not hit a kept one. Write i -> j when
"i shifted down by h" and "j in place" come closer than ``gap``. Then i in A forces j out of B, so
A must be closed under ->. Squares with top > L - h must be in A or R, squares with bottom < h must
be in B or R. A labelling exists iff no -> path links the first group to the second, so the
smallest R is a minimum vertex cut between them (Menger), found with a max flow.

Unlike a straight fault band, the cut may jog: each upright column can lose a square at its own
height, which is what the per-column offsets of the public packings need. Doing it once
horizontally and once vertically lowers the side by h.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from sqpack.core import geometry
from sqpack.core.packing import Packing

GAP = 1e-12


def _conflicts(p: Packing, h: float, gap: float) -> list[tuple[int, int]]:
    """Pairs (i, j), i != j, such that square i moved down by h comes within ``gap`` of square j."""
    n = p.n
    dx = np.abs(p.x[:, None] - p.x[None, :])
    dy = (p.y[:, None] - h) - p.y[None, :]
    near = (dx < 1.5) & (np.abs(dy) < 1.5)
    np.fill_diagonal(near, False)
    i, j = np.nonzero(near)
    if i.size == 0:
        return []
    theta = np.concatenate([p.theta, p.theta])
    both = geometry.corners(np.concatenate([p.x, p.x]), np.concatenate([p.y - h, p.y]), theta)
    pairs = np.stack([i, j + n], axis=1)
    ov = geometry.pair_min_overlap(both, theta, pairs)
    hit = ov > -gap
    return list(zip(i[hit].tolist(), j[hit].tolist()))


def _min_vertex_cut(n: int, sources: np.ndarray, sinks: np.ndarray,
                    edges: list[tuple[int, int]]) -> np.ndarray:
    """Boolean mask of a minimum set of vertices that separates ``sources`` from ``sinks``.

    Vertex v is split into v_in = 2v and v_out = 2v + 1 joined by a unit arc; the super source is
    2n and the super sink 2n + 1. Edmonds-Karp: the flow is at most a few dozen units here.
    """
    big = n + 1
    s, t = 2 * n, 2 * n + 1
    cap: dict[tuple[int, int], int] = {}
    adj: list[set[int]] = [set() for _ in range(2 * n + 2)]

    def arc(u: int, v: int, c: int) -> None:
        cap[(u, v)] = cap.get((u, v), 0) + c
        cap.setdefault((v, u), 0)
        adj[u].add(v)
        adj[v].add(u)

    for v in range(n):
        arc(2 * v, 2 * v + 1, 1)
    for v in np.nonzero(sources)[0]:
        arc(s, 2 * int(v), big)
    for v in np.nonzero(sinks)[0]:
        arc(2 * int(v) + 1, t, big)
    for i, j in edges:
        arc(2 * i + 1, 2 * j, big)

    while True:
        prev = {s: s}
        q = deque([s])
        while q and t not in prev:
            u = q.popleft()
            for v in adj[u]:
                if v not in prev and cap[(u, v)] > 0:
                    prev[v] = u
                    q.append(v)
        if t not in prev:
            break
        v = t
        while v != s:  # every path carries one unit (it crosses a unit vertex arc)
            u = prev[v]
            cap[(u, v)] -= 1
            cap[(v, u)] += 1
            v = u

    reach = np.zeros(2 * n + 2, dtype=bool)
    reach[list(prev)] = True  # residual reachability from the source after the last BFS
    return reach[0:2 * n:2] & ~reach[1:2 * n:2]


def cut_rows(p: Packing, h: float = 1.0, gap: float = GAP) -> Packing | None:
    """Lower the height of ``p`` by ``h`` with the fewest removed squares (``None`` if impossible).

    The width is unchanged; the result sits in [0, L] x [0, L - h] with L the side of ``p``.
    """
    q = p.canonical()
    side = q.side()
    c = q.corners()
    bottom, top = c[..., 1].min(axis=1), c[..., 1].max(axis=1)
    forced_a = top > side - h  # must move down
    forced_b = bottom < h  # cannot move down
    edges = _conflicts(q, h, gap)
    removed = _min_vertex_cut(q.n, forced_a, forced_b, edges)

    # A = everything reachable from forced_a without passing through a removed square.
    out_adj: list[list[int]] = [[] for _ in range(q.n)]
    for i, j in edges:
        out_adj[i].append(j)
    in_a = np.zeros(q.n, dtype=bool)
    stack = [int(v) for v in np.nonzero(forced_a & ~removed)[0]]
    for v in stack:
        in_a[v] = True
    while stack:
        u = stack.pop()
        for v in out_adj[u]:
            if not removed[v] and not in_a[v]:
                in_a[v] = True
                stack.append(v)
    if np.any(in_a & forced_b):
        return None
    keep = ~removed
    y = np.where(in_a, q.y - h, q.y)
    return Packing(q.x[keep], y[keep], q.theta[keep], {"source": f"cut_rows(h={h})"})


def _transpose(p: Packing) -> Packing:
    return Packing(p.y, p.x, -p.theta, dict(p.meta))


def strip_cut(p: Packing, h: float = 1.0, gap: float = GAP, cols_first: bool = False) -> Packing | None:
    """Lower the side of ``p`` by ``h``: one row cut and one column cut, in either order."""
    first = _transpose(p) if cols_first else p
    a = cut_rows(first, h, gap)
    if a is None:
        return None
    b = cut_rows(_transpose(a), h, gap)
    if b is None:
        return None
    out = b if cols_first else _transpose(b)
    out = out.canonical()
    out.meta = {"source": f"strip_cut(h={h},{'cols' if cols_first else 'rows'} first)"}
    return out
