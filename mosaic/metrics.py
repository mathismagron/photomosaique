"""Common evaluation protocol, identical for every method.

* Far view: mean CIEDE2000 and SSIM between the blurred mosaic and the blurred target,
  for sigma in {s/2, s, 2s} (expressed in cells, so independent of the pixel size).
* Close view: LPIPS without blur (one value per backbone: alex is the main judge,
  vgg is a second judge that method B is not optimised against).
* Diversity: number of distinct tiles, maximum reuse of a single tile.
"""

from __future__ import annotations

import numpy as np
import torch
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import structural_similarity

from mosaic.perceptual import LPIPSJudge, blur_down
from mosaic.render import resize


def _hwc(x: torch.Tensor) -> np.ndarray:
    return x[0].permute(1, 2, 0).clamp(0, 1).cpu().double().numpy()


def far_view_metrics(mosaic: torch.Tensor, target: torch.Tensor, sigmas_px: list[float],
                     blur_mode: str, device: str = "cpu") -> dict[str, float]:
    """mosaic and target: (3, H, W) at the same size, RGB in [0, 1].

    The blur runs on ``device`` in float32 (the costly part on large images); the
    colour-difference and SSIM computations then run on the small blurred images.
    """
    out: dict[str, float] = {}
    m, t = mosaic[None].float().to(device), target[None].float().to(device)
    for sigma in sigmas_px:
        mb, tb = _hwc(blur_down(m, sigma, blur_mode)), _hwc(blur_down(t, sigma, blur_mode))
        de = deltaE_ciede2000(rgb2lab(mb), rgb2lab(tb))
        win = min(7, *mb.shape[:2])
        win -= 1 - win % 2  # odd window that fits the (downsampled) image
        ssim = structural_similarity(mb, tb, channel_axis=-1, data_range=1.0, win_size=win)
        tag = f"{sigma:g}px"
        out[f"dE2000_{tag}"] = float(de.mean())
        out[f"ssim_{tag}"] = float(ssim)
    return out


def diversity_metrics(ids: np.ndarray) -> dict[str, int]:
    _, counts = np.unique(ids, return_counts=True)
    return {"n_distinct": int(len(counts)), "max_reuse": int(counts.max())}


def evaluate_mosaic(mosaic: torch.Tensor, target: torch.Tensor, ids: np.ndarray,
                    cell_px: int, sigmas_cells: list[float], blur_mode: str,
                    judges: dict[str, LPIPSJudge], lpips_tile: int) -> dict[str, float]:
    """All metrics. The mosaic is resized to the target's size (the evaluation size)."""
    mosaic = resize(mosaic[None], tuple(target.shape[-2:]))[0].clamp(0, 1)
    sigmas_px = [s * cell_px for s in sigmas_cells]
    metrics: dict[str, float] = {}
    # blur on the same device as the judges (GPU when available)
    device = str(next(next(iter(judges.values())).parameters()).device) if judges else "cpu"
    metrics.update(far_view_metrics(mosaic, target, sigmas_px, blur_mode, device))
    for net, judge in judges.items():
        device = next(judge.parameters()).device
        metrics[f"lpips_{net}"] = judge.tiled(mosaic[None].to(device), target[None].to(device), lpips_tile)
    metrics.update(diversity_metrics(ids))
    # Averages over scales, convenient for the summary table.
    metrics["dE2000_mean"] = float(np.mean([metrics[f"dE2000_{s:g}px"] for s in sigmas_px]))
    metrics["ssim_mean"] = float(np.mean([metrics[f"ssim_{s:g}px"] for s in sigmas_px]))
    return metrics
