"""Method A: perceptual reranking of the Lab candidates.

For every cell, the Lab top-k tiles are scored by LPIPS between the blurred tile and
the blurred cell (both at ``rerank.px``, blur sigmas ``rerank.sigmas_px``). The tile
is compared after the same Reinhard shift that the final render applies, so the score
judges what will be displayed. The scores then replace the Lab distances in the B1
no-reuse matching.
"""

from __future__ import annotations

import numpy as np
import torch

from mosaic.assign import candidates_with_fallback, unique_assignment
from mosaic.baselines import Selection, cell_descriptors
from mosaic.config import Config
from mosaic.data import Library, load_target
from mosaic.descriptors import build_index
from mosaic.perceptual import LPIPSJudge, blur_down
from mosaic.render import reinhard_mean_shift, split_grid
from mosaic.utils import get_device


@torch.no_grad()
def rerank_scores(lib: Library, cells: torch.Tensor, ids: np.ndarray, judge: LPIPSJudge,
                  sigmas_px: list[float], reinhard_alpha: float, batch_size: int,
                  device: str) -> np.ndarray:
    """LPIPS score of every (cell, candidate) pair, summed over blur scales.

    cells: (C, 3, px, px) RGB in [0, 1]; ids: (C, K). Returns (C, K) float64.
    Each cell is encoded once per scale; its K candidates are encoded in batches.
    """
    n_cells, k = ids.shape
    px = cells.shape[-1]
    cells_per_batch = max(1, batch_size // k)
    scores = np.zeros((n_cells, k), dtype=np.float64)
    for start in range(0, n_cells, cells_per_batch):
        stop = min(start + cells_per_batch, n_cells)
        c = cells[start:stop].to(device)  # (b, 3, px, px)
        b = len(c)
        tiles = lib.tiles(ids[start:stop].ravel(), px, device)  # (b*k, 3, px, px)
        cell_rep = c.repeat_interleave(k, dim=0)
        if reinhard_alpha:
            tiles = reinhard_mean_shift(tiles, cell_rep, reinhard_alpha)
        total = torch.zeros(b * k, device=device)
        for sigma in sigmas_px:
            fc = judge.features(blur_down(c, sigma, "blur_then_down"))
            ft = judge.features(blur_down(tiles, sigma, "blur_then_down"))
            fc = [f.repeat_interleave(k, dim=0) for f in fc]
            total += judge.distance(ft, fc)
        scores[start:stop] = total.view(b, k).double().cpu().numpy()
    return scores


def select_a(lib: Library, cells: torch.Tensor, cfg: Config) -> Selection:
    rc = cfg.rerank
    rows, cols = cfg.grid.rows, cfg.grid.cols
    device = get_device()
    index = build_index(lib.desc, cfg.descriptor.knn)
    queries = cell_descriptors(cells, cfg.descriptor.lab_grid)
    dist, ids, _ = candidates_with_fallback(index, queries, rc.k, cfg.assign.k_max)

    # cells at the comparison resolution, cut from the target loaded at that size
    target_px = load_target(cfg.data.target, rows, cols, rc.px)
    cells_px = split_grid(target_px, rows, cols)
    judge = LPIPSJudge(rc.lpips_net, device)
    scores = rerank_scores(lib, cells_px, ids, judge, rc.sigmas_px, cfg.assign.reinhard_alpha,
                           rc.batch_size, device)
    if cfg.assign.unique:
        chosen = unique_assignment(scores, ids)
    else:
        chosen = ids[np.arange(len(ids)), scores.argmin(1)]

    lab_first = ids[:, 0]
    info = {
        "k": int(ids.shape[1]),
        "lpips_net": rc.lpips_net,
        "frac_changed_vs_lab_top1": float((chosen != lab_first).mean()),
        "mean_rank_of_chosen_in_lab_order": float(
            (ids == chosen[:, None]).argmax(1).mean()),
        "mean_score_chosen": float(scores[ids == chosen[:, None]].mean()),
        "mean_score_lab_top1": float(scores[:, 0].mean()),
    }
    return Selection(ids=chosen, reinhard_alpha=cfg.assign.reinhard_alpha, info=info)
