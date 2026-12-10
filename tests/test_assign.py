import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from mosaic.assign import InfeasibleMatching, lab_unique_assignment, nearest, unique_assignment
from mosaic.descriptors import build_index


def _random_candidates(rng, n_cells, n_tiles, k):
    ids = np.stack([rng.choice(n_tiles, size=k, replace=False) for _ in range(n_cells)])
    cost = rng.random((n_cells, k))
    return cost, ids


def test_unique_assignment_has_no_duplicates_and_uses_candidates():
    rng = np.random.default_rng(0)
    cost, ids = _random_candidates(rng, n_cells=300, n_tiles=2000, k=8)
    chosen = unique_assignment(cost, ids)
    assert len(np.unique(chosen)) == len(chosen)
    assert all(chosen[c] in ids[c] for c in range(len(chosen)))


def test_unique_assignment_is_optimal():
    rng = np.random.default_rng(1)
    cost, ids = _random_candidates(rng, n_cells=12, n_tiles=30, k=5)
    chosen = unique_assignment(cost, ids)
    dense = np.full((12, 30), 1e6)
    for c in range(12):
        dense[c, ids[c]] = cost[c]
    r, col = linear_sum_assignment(dense)
    best = dense[r, col].sum()
    got = sum(cost[c, list(ids[c]).index(chosen[c])] for c in range(12))
    assert np.isclose(got, best)


def test_zero_cost_edges_are_kept():
    # scipy drops explicit zeros from sparse graphs: the cost shift must prevent that
    ids = np.array([[0, 1], [1, 2]])
    cost = np.zeros((2, 2))
    chosen = unique_assignment(cost, ids)
    assert len(set(chosen)) == 2


def test_infeasible_matching_raises():
    ids = np.array([[0, 1], [0, 1], [0, 1]])  # 3 cells, only 2 distinct tiles
    with pytest.raises(InfeasibleMatching):
        unique_assignment(np.ones((3, 2)), ids)


def test_lab_unique_assignment_grows_k_on_uniform_region():
    rng = np.random.default_rng(2)
    tiles = rng.normal(size=(500, 6)).astype(np.float32)
    queries = np.zeros((40, 6), dtype=np.float32)  # 40 identical cells ("sky")
    chosen, k_used = lab_unique_assignment(build_index(tiles), queries, k=4, k_max=64)
    assert k_used >= 40
    assert len(np.unique(chosen)) == 40


def test_nearest_allows_reuse():
    tiles = np.array([[0.0, 0.0], [10.0, 10.0]], dtype=np.float32)
    queries = np.array([[0.1, 0.0], [0.0, 0.2], [9.0, 9.0]], dtype=np.float32)
    assert nearest(build_index(tiles), queries).tolist() == [0, 0, 1]
