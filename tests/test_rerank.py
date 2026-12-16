import numpy as np
import torch

from mosaic.assign import candidates_with_fallback, lab_unique_assignment
from mosaic.descriptors import build_index
from mosaic.rerank import rerank_scores


def test_lpips_feature_split_matches_lpips(alex_judge):
    torch.manual_seed(0)
    x, y = torch.rand(3, 3, 64, 64), torch.rand(3, 3, 64, 64)
    ref = alex_judge(x, y)
    got = alex_judge.distance(alex_judge.features(x), alex_judge.features(y))
    assert torch.allclose(ref, got, atol=1e-5)


def test_rerank_puts_the_identical_tile_first(tiny_lib, alex_judge):
    ids = np.array([[5, 17, 42, 99], [7, 3, 250, 11]])
    cells = tiny_lib.tiles(np.array([42, 7]), 64)  # each cell is exactly one of its candidates
    scores = rerank_scores(tiny_lib, cells, ids, alex_judge, [2.0, 4.0], 0.0, 4, "cpu")
    assert scores.shape == (2, 4)
    assert scores.argmin(1).tolist() == [2, 0]
    assert scores[0, 2] < 1e-6 and scores[1, 0] < 1e-6


def test_candidates_with_fallback_contain_the_b1_tile():
    rng = np.random.default_rng(0)
    tiles = rng.normal(size=(500, 6)).astype(np.float32)
    queries = np.zeros((40, 6), dtype=np.float32)  # uniform region: top-4 cannot cover 40 cells
    index = build_index(tiles)
    dist, ids, b1 = candidates_with_fallback(index, queries, 4, 64)
    assert ids.shape == (40, 4)
    assert (ids == b1[:, None]).any(1).all()
    assert np.array_equal(b1, lab_unique_assignment(index, queries, 4, 64)[0])
    # distances of the inserted tiles are the true Euclidean distances
    assert np.allclose(dist, np.linalg.norm(tiles[ids] - queries[:, None], axis=-1), atol=1e-4)
