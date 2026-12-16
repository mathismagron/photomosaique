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


def test_torch_index_matches_faiss():
    from mosaic.descriptors import TorchFlatL2, faiss_available, search

    rng = np.random.default_rng(3)
    base = rng.normal(size=(2000, 24)).astype(np.float32)
    queries = rng.normal(size=(50, 24)).astype(np.float32)
    t = TorchFlatL2(base, device="cpu", chunk=16)
    dist_t, ids_t = search(t, queries, 10)
    ref = np.linalg.norm(base[None] - queries[:, None], axis=-1)
    assert np.array_equal(ids_t, np.argsort(ref, axis=1)[:, :10])
    assert np.allclose(dist_t, np.sort(ref, axis=1)[:, :10], atol=1e-3)
    assert np.allclose(t.reconstruct_batch(np.array([4, 7])), base[[4, 7]])
    if faiss_available():
        dist_f, ids_f = search(build_index(base, "faiss"), queries, 10)
        assert np.array_equal(ids_f, ids_t) and np.allclose(dist_f, dist_t, atol=1e-3)


def test_unique_assignment_with_torch_backend():
    rng = np.random.default_rng(2)
    tiles = rng.normal(size=(500, 6)).astype(np.float32)
    queries = np.zeros((40, 6), dtype=np.float32)
    chosen, _ = lab_unique_assignment(build_index(tiles, "torch"), queries, k=4, k_max=64)
    assert len(np.unique(chosen)) == 40
