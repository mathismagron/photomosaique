"""Baselines B0 and B1: per-cell colour matching.

Both share one function, parameterised by the configuration:
* B0: feature = mean Lab colour, reuse allowed, no colour transfer.
* B1: feature = 8x8 Lab descriptor, top-K + no-reuse matching, Reinhard alpha = 0.3.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from mosaic.assign import lab_unique_assignment, nearest
from mosaic.config import Config
from mosaic.data import Library
from mosaic.descriptors import build_index, lab_grid_descriptor, mean_lab_from_descriptor


@dataclass
class Selection:
    ids: np.ndarray  # chosen tile id per cell, row-major, shape (C,)
    reinhard_alpha: float  # colour transfer to apply when rendering
    info: dict = field(default_factory=dict)  # method-specific details for the run log
    lab_offset: np.ndarray | None = None  # (C, 3) Lab offset per cell, applied last (B2)


def cell_descriptors(cells: torch.Tensor, grid: int) -> np.ndarray:
    """(C, 3, s, s) target cells -> (C, 3*grid*grid) Lab descriptors."""
    return lab_grid_descriptor(cells.cpu(), grid).numpy()


def _select(lib: Library, cells: torch.Tensor, cfg: Config, feature: str) -> Selection:
    desc = cell_descriptors(cells, cfg.descriptor.lab_grid)
    if feature == "mean":
        queries, base = mean_lab_from_descriptor(desc, cfg.descriptor.lab_grid), lib.mean_lab
    else:
        queries, base = desc, lib.desc
    index = build_index(base, cfg.descriptor.knn)
    info: dict = {"feature": feature}
    if cfg.assign.unique:
        ids, k_used = lab_unique_assignment(index, queries, cfg.assign.k, cfg.assign.k_max)
        info["k_used"] = k_used
    else:
        ids = nearest(index, queries)
    return Selection(ids=ids, reinhard_alpha=cfg.assign.reinhard_alpha, info=info)


def select_b0(lib: Library, cells: torch.Tensor, cfg: Config) -> Selection:
    return _select(lib, cells, cfg, feature="mean")


def select_b1(lib: Library, cells: torch.Tensor, cfg: Config) -> Selection:
    return _select(lib, cells, cfg, feature="grid")
