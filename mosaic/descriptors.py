"""Colour descriptors and nearest-neighbour search.

The same functions describe library tiles and target cells, so that distances are
comparable: the image is box-averaged to ``grid x grid`` in RGB, then converted to Lab.
"""

from __future__ import annotations

import faiss
import numpy as np
import torch

from mosaic.color import rgb_to_lab, uint8_hwc_to_float
from mosaic.render import resize


def lab_grid_descriptor(images: torch.Tensor, grid: int) -> torch.Tensor:
    """(N, 3, H, W) RGB in [0, 1] -> (N, 3*grid*grid) Lab descriptor (float32)."""
    small = resize(images, grid)
    return rgb_to_lab(small).flatten(1)


def mean_lab_from_descriptor(desc: np.ndarray | torch.Tensor, grid: int):
    """Mean Lab colour (N, 3) derived from the grid descriptor (N, 3*grid*grid)."""
    return desc.reshape(desc.shape[0], 3, grid * grid).mean(-1)


def describe_uint8(images_hwc: np.ndarray, grid: int, batch_size: int) -> np.ndarray:
    """Descriptors of a (possibly memory-mapped) uint8 (N, H, W, 3) array, in batches."""
    out = np.empty((len(images_hwc), 3 * grid * grid), dtype=np.float32)
    for start in range(0, len(images_hwc), batch_size):
        batch = uint8_hwc_to_float(np.asarray(images_hwc[start : start + batch_size]))
        out[start : start + len(batch)] = lab_grid_descriptor(batch, grid).numpy()
    return out


def build_index(vectors: np.ndarray) -> faiss.Index:
    """Exact L2 index (brute force; ~0.1 GFLOP per query on 113k x 192, fast enough)."""
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    return index


def search(index: faiss.Index, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k neighbours. Returns (distances (Q, k) as Euclidean, ids (Q, k) int64)."""
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    sq_dist, ids = index.search(queries, k)
    return np.sqrt(np.maximum(sq_dist, 0.0)), ids
