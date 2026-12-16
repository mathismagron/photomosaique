"""Colour descriptors and nearest-neighbour search.

The same functions describe library tiles and target cells, so that distances are
comparable: the image is box-averaged to ``grid x grid`` in RGB, then converted to Lab.

Search is exact (brute-force L2). Two interchangeable backends:
* ``faiss``: ``faiss.IndexFlatL2`` (faiss-cpu), used by default when installed;
* ``torch``: the same computation with PyTorch, on GPU when available. Used where
  faiss-cpu cannot be installed (e.g. the Alliance wheelhouse has no faiss-cpu wheel).
"""

from __future__ import annotations

from typing import Any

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


class TorchFlatL2:
    """Exact L2 index with the subset of the ``faiss.IndexFlatL2`` API used here."""

    def __init__(self, vectors: np.ndarray, device: str | None = None, chunk: int = 1024) -> None:
        from mosaic.utils import get_device

        self.device = device or get_device()
        self.chunk = chunk
        self.base = torch.as_tensor(np.ascontiguousarray(vectors, dtype=np.float32), device=self.device)
        self.base_sq = self.base.pow(2).sum(1)
        self.ntotal, self.d = self.base.shape

    @torch.no_grad()
    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """(squared distances (Q, k), ids (Q, k)), closest first, like faiss."""
        k = min(k, self.ntotal)
        q_all = torch.as_tensor(np.ascontiguousarray(queries, dtype=np.float32), device=self.device)
        dists, ids = [], []
        for start in range(0, len(q_all), self.chunk):
            q = q_all[start : start + self.chunk]
            d2 = (q.pow(2).sum(1, keepdim=True) + self.base_sq[None] - 2.0 * q @ self.base.T).clamp_min_(0)
            val, idx = torch.topk(d2, k, dim=1, largest=False, sorted=True)
            dists.append(val.cpu())
            ids.append(idx.cpu())
        return torch.cat(dists).numpy(), torch.cat(ids).numpy().astype(np.int64)

    def reconstruct_batch(self, ids: np.ndarray) -> np.ndarray:
        return self.base[torch.as_tensor(np.asarray(ids), device=self.device)].cpu().numpy()


def faiss_available() -> bool:
    try:
        import faiss  # noqa: F401
    except ImportError:
        return False
    return True


def build_index(vectors: np.ndarray, backend: str = "auto") -> Any:
    """Exact L2 index over ``vectors`` (brute force; ~0.1 GFLOP per query on 113k x 192).

    backend: "faiss", "torch", or "auto" (faiss if installed, else torch).
    """
    if backend == "auto":
        backend = "faiss" if faiss_available() else "torch"
    if backend == "torch":
        return TorchFlatL2(vectors)
    if backend != "faiss":
        raise ValueError(f"unknown knn backend {backend!r}")
    import faiss

    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    return index


def search(index: Any, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k neighbours. Returns (distances (Q, k) as Euclidean, ids (Q, k) int64)."""
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    sq_dist, ids = index.search(queries, k)
    return np.sqrt(np.maximum(sq_dist, 0.0)), ids
