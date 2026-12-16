"""Tile assignment: nearest neighbour (with reuse) and sparse no-reuse matching."""

from __future__ import annotations

import faiss
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from mosaic.descriptors import search


class InfeasibleMatching(ValueError):
    """The candidate lists do not allow one distinct tile per cell (Hall's condition fails)."""


def nearest(index: faiss.Index, queries: np.ndarray) -> np.ndarray:
    """Closest tile for every query; the same tile may be used many times."""
    _, ids = search(index, queries, 1)
    return ids[:, 0]


def unique_assignment(cost: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """One distinct tile per cell, minimising the total cost over the candidate edges.

    cost, ids: (C, K). Row c may only receive one of the tiles ``ids[c]``, at price
    ``cost[c, k]``. Returns the chosen tile id for each cell, shape (C,).

    Raises :class:`InfeasibleMatching` when no such assignment exists.
    """
    cost = np.asarray(cost, dtype=np.float64)
    ids = np.asarray(ids, dtype=np.int64)
    n_cells, k = ids.shape
    if (np.sort(ids, axis=1)[:, 1:] == np.sort(ids, axis=1)[:, :-1]).any():
        raise ValueError("candidate ids must be distinct within each row")
    # Compact the columns to the tiles that actually appear: much smaller problem.
    tiles, cols = np.unique(ids, return_inverse=True)
    if len(tiles) < n_cells:
        raise InfeasibleMatching(f"only {len(tiles)} distinct candidates for {n_cells} cells")
    # Every cell is matched exactly once, so a constant shift does not change the optimum.
    # It makes all weights >= 1, because scipy treats explicit zeros as missing edges.
    weights = cost - cost.min() + 1.0
    rows = np.repeat(np.arange(n_cells), k)
    graph = csr_matrix((weights.ravel(), (rows, cols.ravel())), shape=(n_cells, len(tiles)))
    try:
        row_ind, col_ind = min_weight_full_bipartite_matching(graph)
    except ValueError as err:  # "no full matching exists"
        raise InfeasibleMatching(str(err)) from err
    chosen = np.empty(n_cells, dtype=np.int64)
    chosen[row_ind] = tiles[col_ind]
    return chosen


def lab_unique_assignment(
    index: faiss.Index, queries: np.ndarray, k: int, k_max: int
) -> tuple[np.ndarray, int]:
    """Top-k Lab candidates + no-reuse matching; k is doubled while infeasible.

    Uniform regions (sky, walls) make many cells share the same candidates, which can
    make the matching impossible with a small k. Returns (tile ids (C,), k used).
    """
    while True:
        dist, ids = search(index, queries, k)
        try:
            return unique_assignment(dist, ids), k
        except InfeasibleMatching:
            if k >= k_max:
                raise
            k = min(2 * k, k_max)


def candidates_with_fallback(
    index: faiss.Index, queries: np.ndarray, k: int, k_max: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top-k Lab candidates of every cell, guaranteed to admit a no-reuse assignment.

    The B1 assignment (Lab matching, k grown up to ``k_max`` if needed) is computed,
    and in every row where B1's tile is not among the top-k it replaces the worst
    candidate. A later matching restricted to these candidates is then always feasible.

    Returns (dist (C, k), ids (C, k), b1_ids (C,)); rows stay sorted by distance
    except for the inserted B1 tiles.
    """
    b1_ids, _ = lab_unique_assignment(index, queries, k, k_max)
    dist, ids = search(index, queries, k)
    missing = ~(ids == b1_ids[:, None]).any(axis=1)
    if missing.any():
        rows = np.nonzero(missing)[0]
        ids[rows, -1] = b1_ids[rows]
        vecs = index.reconstruct_batch(b1_ids[rows])
        dist[rows, -1] = np.linalg.norm(vecs - queries[rows], axis=1)
    return dist, ids, b1_ids
