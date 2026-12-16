"""Method B: differentiable mosaic.

Instead of choosing tiles one cell at a time, the whole mosaic is optimised against a
frozen perceptual judge:

1. Candidates: the Lab top-k tiles of every cell -> tensor ``cand`` (C, K, 3, w, w).
2. Parameters: logits theta (C, K), initialised to -d_Lab / std(d_Lab).
3. Soft render: p = softmax(theta / tau); cell = sum_k p_k cand_k; grid assembled by
   view/permute/reshape.
4. Loss: sum over sigma of LPIPS(blur(M), blur(T)) + lambda_lab * Lab distance of the
   blurred images + lambda_div * sum_t relu(u_t - 1)^2 (u_t = soft usage of tile t).
5. Adam on theta while tau decays geometrically (soft mixtures -> one tile per cell).
6. Finalisation: argmax theta, duplicates resolved by sparse matching on -theta.

Resolution: with ``blur_mode="down_then_blur"`` every scale starts with a box
average by a factor that divides the cell size. Box averaging is linear, so it commutes
with the softmax mixture: averaging the candidates once, before the optimisation, gives
exactly the same loss as rendering at full ``search_px`` resolution and averaging
afterwards, at a fraction of the memory and time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from mosaic.assign import candidates_with_fallback, unique_assignment
from mosaic.baselines import Selection, cell_descriptors
from mosaic.color import rgb_to_lab
from mosaic.config import Config, DiffConfig
from mosaic.data import Library
from mosaic.descriptors import build_index
from mosaic.perceptual import LPIPSJudge, downsample_factor, gaussian_blur
from mosaic.render import apply_lab_offset, assemble_grid, reinhard_mean_shift
from mosaic.utils import get_device

# ----------------------------------------------------------------------------- pure parts


def temperature(i: int, n: int, tau_start: float, tau_end: float) -> float:
    """Geometric decay from tau_start (i = 0) to tau_end (i = n - 1)."""
    if n <= 1:
        return tau_end
    return tau_start * (tau_end / tau_start) ** (i / (n - 1))


def init_logits(dist: np.ndarray) -> torch.Tensor:
    """theta = -d / std(d): the closest Lab candidate starts with the largest weight."""
    d = torch.as_tensor(dist, dtype=torch.float32)
    return -d / d.std().clamp_min(1e-8)


def soft_cells(theta: torch.Tensor, cand: torch.Tensor, tau: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Soft cells (C, 3, w, w) = sum_k softmax(theta / tau)_k cand_k, and the weights p (C, K)."""
    p = torch.softmax(theta / tau, dim=-1)
    return torch.einsum("ck,ckdhw->cdhw", p, cand), p


def hard_cells(choice: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
    """Cells of a discrete choice (C,) of candidate indices."""
    return cand[torch.arange(len(choice), device=cand.device), choice]


def soft_usage(p: torch.Tensor, inverse: torch.Tensor, n_tiles: int) -> torch.Tensor:
    """u_t = sum of the weights given to tile t over all cells (scatter_add)."""
    return torch.zeros(n_tiles, device=p.device, dtype=p.dtype).scatter_add_(
        0, inverse.flatten(), p.flatten())


def usage_penalty(u: torch.Tensor) -> torch.Tensor:
    return F.relu(u - 1.0).pow(2).sum()


def largest_divisor_at_most(n: int, bound: int) -> int:
    bound = max(1, min(n, bound))
    return max(d for d in range(1, bound + 1) if n % d == 0)


@dataclass
class Scale:
    sigma: float  # blur in full-resolution pixels (cell = search_px)
    factor: int  # total subsampling relative to full resolution
    extra_pool: int  # subsampling applied to the (already pooled) working mosaic
    residual_sigma: float  # blur applied after pooling (down_then_blur) or before (blur_then_down)


def plan_scales(sigmas_px: list[float], cell_px: int, short_side_px: int, min_loss_px: int,
                blur_mode: str) -> tuple[int, list[Scale]]:
    """Choose the working resolution and the operator of every blur scale.

    The subsampling of each scale follows the memory rule (floor(sigma/2) after a blur
    of sigma >= 4 px), rounded down to a divisor of the cell size so that cells stay
    aligned, and capped so that the short side keeps at least ``min_loss_px`` pixels.
    Returns (pool0, scales): the candidates are box-averaged by ``pool0`` once.
    """
    factors = []
    for sigma in sigmas_px:
        cap = max(1, short_side_px // min_loss_px)
        factors.append(largest_divisor_at_most(cell_px, min(downsample_factor(sigma), cap)))
    if blur_mode == "down_then_blur":
        pool0 = math.gcd(*factors)
    elif blur_mode == "blur_then_down":
        pool0 = 1
    else:
        raise ValueError(f"unknown blur mode {blur_mode!r}")
    scales = []
    for sigma, f in zip(sigmas_px, factors):
        if blur_mode == "down_then_blur":
            residual = math.sqrt(max(sigma**2 - (f**2 - 1) / 12.0, 0.0)) / f
        else:
            residual = sigma
        scales.append(Scale(sigma, f, f // pool0, residual))
    return pool0, scales


def apply_scale(x: torch.Tensor, scale: Scale, blur_mode: str) -> torch.Tensor:
    """Blur-and-subsample an image already pooled by pool0, for one scale."""
    if blur_mode == "down_then_blur":
        y = F.avg_pool2d(x, scale.extra_pool) if scale.extra_pool > 1 else x
        return gaussian_blur(y, scale.residual_sigma)
    y = gaussian_blur(x, scale.residual_sigma)
    return F.avg_pool2d(y, scale.extra_pool) if scale.extra_pool > 1 else y


class PerceptualLoss:
    """sum_sigma LPIPS(blur(M), blur(T)) and the mean blurred Lab distance.

    The target side (blurred images, LPIPS features, Lab) is computed once.
    """

    def __init__(self, target_work: torch.Tensor, scales: list[Scale], blur_mode: str,
                 judge: LPIPSJudge, lab_scale: float) -> None:
        self.scales, self.blur_mode, self.judge, self.lab_scale = scales, blur_mode, judge, lab_scale
        with torch.no_grad():
            self.t_feats, self.t_lab = [], []
            for sc in scales:
                tb = apply_scale(target_work, sc, blur_mode)
                self.t_feats.append(judge.features(tb))
                self.t_lab.append(rgb_to_lab(tb))

    def __call__(self, mosaic_work: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lp = mosaic_work.new_zeros(())
        lab = mosaic_work.new_zeros(())
        for sc, tf, tl in zip(self.scales, self.t_feats, self.t_lab):
            mb = apply_scale(mosaic_work, sc, self.blur_mode)
            lp = lp + self.judge.distance(self.judge.features(mb), tf).sum()
            diff = rgb_to_lab(mb) - tl
            lab = lab + (diff.pow(2).sum(1) + 1e-6).sqrt().mean() / self.lab_scale
        return lp, lab / len(self.scales)


# ----------------------------------------------------------------------------- candidates


@torch.no_grad()
def build_candidates(lib: Library, ids: np.ndarray, cells: torch.Tensor, reinhard_alpha: float,
                     pool0: int, device: str, chunk: int = 8192) -> torch.Tensor:
    """Candidate tiles (C, K, 3, s/pool0, s/pool0) at the working resolution.

    Tiles are read at the cell size s, shifted towards their cell's mean Lab colour
    (the same Reinhard shift as the final render), then box-averaged by pool0.
    """
    n_cells, k = ids.shape
    s = cells.shape[-1]
    w = s // pool0
    flat = ids.ravel()
    out = torch.empty(n_cells * k, 3, w, w, device=device)
    for start in range(0, len(flat), chunk):
        stop = min(start + chunk, len(flat))
        tiles = lib.tiles(flat[start:stop], s, device)
        if reinhard_alpha:
            owner = torch.arange(start, stop, device=device) // k
            tiles = reinhard_mean_shift(tiles, cells.to(device)[owner], reinhard_alpha)
        out[start:stop] = F.avg_pool2d(tiles, pool0) if pool0 > 1 else tiles
    return out.view(n_cells, k, 3, w, w)


# ----------------------------------------------------------------------------- optimisation


@dataclass
class DiffResult:
    choice: np.ndarray  # final candidate index per cell (after de-duplication)
    ids: np.ndarray  # final tile id per cell
    theta: np.ndarray  # final logits (C, K)
    offset: np.ndarray | None  # (C, 3) Lab offsets (B2) or None
    history: list[dict]
    info: dict


def optimise(cand: torch.Tensor, ids: np.ndarray, dist: np.ndarray, target_work: torch.Tensor,
             rows: int, cols: int, scales: list[Scale], judge: LPIPSJudge, dc: DiffConfig,
             unique: bool, b1_ids: np.ndarray | None = None) -> DiffResult:
    """Optimise the logits (and the B2 offsets) and return the final discrete choice."""
    device = cand.device
    n_cells, k = ids.shape
    loss_fn = PerceptualLoss(target_work, scales, dc.blur_mode, judge, dc.lab_scale)
    tiles, inverse = np.unique(ids, return_inverse=True)
    inverse_t = torch.as_tensor(inverse.reshape(n_cells, k), device=device)
    div_norm = float(n_cells) if dc.div_norm == "cells" else 1.0

    theta = init_logits(dist).to(device).requires_grad_(True)
    groups = [{"params": [theta], "lr": dc.lr}]
    offset = None
    if dc.offset:
        offset = torch.zeros(n_cells, 3, device=device, requires_grad=True)
        groups.append({"params": [offset], "lr": dc.lr_offset})
    opt = torch.optim.Adam(groups)
    choice0 = theta.detach().argmax(1)

    def render(cells: torch.Tensor) -> torch.Tensor:
        if offset is not None:
            cells = apply_lab_offset(cells, offset)
        return assemble_grid(cells, rows, cols)[None]

    def objective(cells: torch.Tensor, p: torch.Tensor) -> dict[str, torch.Tensor]:
        lp, lab = loss_fn(render(cells))
        div = usage_penalty(soft_usage(p, inverse_t, len(tiles))) / div_norm
        terms = {"lpips": lp, "lab": lab, "div": div}
        total = lp + dc.lambda_lab * lab + dc.lambda_div * div
        if offset is not None:
            reg = (offset / dc.lab_scale).pow(2).sum(1).mean()
            terms["offset_reg"] = reg
            total = total + dc.lambda_offset * reg
        terms["total"] = total
        return terms

    history: list[dict] = []
    for i in range(dc.iters):
        tau = temperature(i, dc.iters, dc.tau_start, dc.tau_end)
        cells, p = soft_cells(theta, cand, tau)
        terms = objective(cells, p)
        opt.zero_grad(set_to_none=True)
        terms["total"].backward()
        opt.step()
        if i % dc.log_every == 0 or i == dc.iters - 1:
            with torch.no_grad():
                rec = {"iter": i, "tau": tau}
                rec.update({name: float(v) for name, v in terms.items()})
                rec["mean_max_p"] = float(p.max(1).values.mean())
                rec["frac_changed"] = float((theta.argmax(1) != choice0).float().mean())
                history.append(rec)

    theta_np = theta.detach().cpu().numpy()
    argmax = theta_np.argmax(1)
    if unique:
        final_ids = unique_assignment(-theta_np, ids)
        choice = (ids == final_ids[:, None]).argmax(1)
    else:
        choice = argmax
        final_ids = ids[np.arange(n_cells), choice]

    # The same objective evaluated on discrete mosaics (tau -> 0), as a diagnostic.
    @torch.no_grad()
    def hard_objective(ch: np.ndarray) -> dict[str, float]:
        ch_t = torch.as_tensor(ch, device=device)
        p = F.one_hot(ch_t, k).float()
        return {name: float(v) for name, v in objective(hard_cells(ch_t, cand), p).items()}

    info = {
        "k": k,
        "work_cell_px": int(cand.shape[-1]),
        "scales": [vars(sc) for sc in scales],
        "frac_changed_vs_lab_top1": float((choice != 0).mean()),
        "frac_dedup_changed": float((choice != argmax).mean()),
        "hard_loss_lab_top1": hard_objective(np.zeros(n_cells, dtype=np.int64)),
        "hard_loss_final": hard_objective(choice),
    }
    if b1_ids is not None:
        b1_choice = (ids == b1_ids[:, None]).argmax(1)
        info["hard_loss_b1"] = hard_objective(b1_choice)
        info["frac_changed_vs_b1"] = float((final_ids != b1_ids).mean())
    off = offset.detach().cpu().numpy() if offset is not None else None
    if off is not None:
        info["offset_abs_mean"] = float(np.abs(off).mean())
    return DiffResult(choice, final_ids, theta_np, off, history, info)


def select_b(lib: Library, cells: torch.Tensor, cfg: Config) -> Selection:
    """Method B (and B2 when ``diff.offset``): Selection with the optimised tiles."""
    dc = cfg.diff
    rows, cols = cfg.grid.rows, cfg.grid.cols
    device = get_device()
    s = cells.shape[-1]
    sigmas_px = [sc * s for sc in dc.sigmas_cells]
    pool0, scales = plan_scales(sigmas_px, s, rows * s, dc.min_loss_px, dc.blur_mode)

    index = build_index(lib.desc, cfg.descriptor.knn)
    queries = cell_descriptors(cells, cfg.descriptor.lab_grid)
    judge = LPIPSJudge(dc.lpips_net, device)
    target = assemble_grid(cells, rows, cols)[None].to(device)
    target_work = F.avg_pool2d(target, pool0) if pool0 > 1 else target

    result = None
    for k in (dc.k, dc.k_fallback):
        try:
            dist, ids, b1_ids = candidates_with_fallback(index, queries, k, cfg.assign.k_max)
            cand = build_candidates(lib, ids, cells, cfg.assign.reinhard_alpha, pool0, device)
            result = optimise(cand, ids, dist, target_work, rows, cols, scales, judge, dc,
                              cfg.assign.unique, b1_ids)
            break
        except torch.cuda.OutOfMemoryError:  # also raised by ROCm builds
            if k == dc.k_fallback:
                raise
            if device == "cuda":
                torch.cuda.empty_cache()
    assert result is not None
    info = dict(result.info, history=result.history, offset=bool(dc.offset))
    return Selection(ids=result.ids, reinhard_alpha=cfg.assign.reinhard_alpha, info=info,
                     lab_offset=result.offset)

