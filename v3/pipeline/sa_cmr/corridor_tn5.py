"""TN5 helpers: threshold crossing of the reachability loss by bisection, and mask-respecting planners.

Purpose : (1) H_K(gamma) and H_KG(gamma) are monotone binary functions of gamma, so each frame has one
          crossing threshold; bisection over the candidate grid replaces a scan (about 11 BFS per frame
          instead of 1600). (2) A* (8-neighbour) and lattice (forward) planners that stay inside the corridor
          and avoid the mask, used to measure Pr{Found and Coll} and Pr{Coll | Found}.
Input   : Cartesian score map, occupancy map, corridor K, start S, goal G (boolean maps independent of
          scores and occupancy), ascending candidate grid (first entry may be -inf).
Output  : crossing indices (first grid index where the loss is 1; len(grid) if never), planner paths.
Run     : imported by the TN5 experiment driver; see tests/test_corridor.py for known-answer checks.
"""
import heapq
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "plan"))
import sa_cmr_core as C  # noqa: E402


def crossing_index(scores, occ, K, S, G, grid, which, d_min=0.0, planner="astar", res=0.5):
    """First index i with H(grid[i]) = 1 for which = 0 (H_K) or 1 (H_KG); len(grid) if H is 0 everywhere."""
    f = lambda i: C.corridor_reachability_loss(scores, occ, K, S, G, grid[i], res_m=res, d_min_m=d_min, planner_type=planner)[which]
    lo, hi = 0, len(grid)
    while lo < hi:
        mid = (lo + hi) // 2
        if f(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def crossing_index_bruteforce(scores, occ, K, S, G, grid, which, d_min=0.0, planner="astar", res=0.5):
    for i, g in enumerate(grid):
        if C.corridor_reachability_loss(scores, occ, K, S, G, g, res_m=res, d_min_m=d_min, planner_type=planner)[which]:
            return i
    return len(grid)


def plan_path(scores, K, S, G, gamma, planner="astar"):
    """Cheapest path from the unmasked start cells to an unmasked goal cell inside K; None if there is none."""
    free = K & (scores < gamma)
    nb = C._NEIGHBORS_ASTAR if planner == "astar" else C._NEIGHBORS_LATTICE_FWD
    H, W = free.shape
    dist = {}
    heap = []
    for r, c in np.argwhere(S & free):
        dist[(int(r), int(c))] = 0.0
        heapq.heappush(heap, (0.0, int(r), int(c), None))
    parent = {}
    while heap:
        d, r, c, p = heapq.heappop(heap)
        if (r, c) in parent:
            continue
        parent[(r, c)] = p
        if G[r, c]:
            path = [(r, c)]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            return path[::-1]
        for dr, dc in nb:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and free[nr, nc] and (nr, nc) not in parent:
                nd = d + (1.0 if planner == "lattice" else np.hypot(dr, dc)) + (0.2 * abs(dc) if planner == "lattice" else 0.0)
                if nd < dist.get((nr, nc), np.inf):
                    dist[(nr, nc)] = nd
                    heapq.heappush(heap, (nd, nr, nc, (r, c)))
    return None


def collides(path, occ, d_min_cells=0):
    """True if some path cell lies within d_min_cells (Chebyshev) of an occupied cell."""
    H, W = occ.shape
    for r, c in path:
        r0, r1, c0, c1 = max(0, r - d_min_cells), min(H, r + d_min_cells + 1), max(0, c - d_min_cells), min(W, c + d_min_cells + 1)
        if occ[r0:r1, c0:c1].any():
            return True
    return False
