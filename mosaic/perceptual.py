"""Blur ("view from afar") and the frozen LPIPS judge, shared by A, B and the evaluation."""

from __future__ import annotations

import math
import warnings

import kornia
import torch
import torch.nn as nn
import torch.nn.functional as F


def downsample_factor(sigma: float) -> int:
    """After a blur of sigma >= 4 px, the image can be subsampled by floor(sigma/2)
    without losing information (CLAUDE.md memory rule)."""
    return max(1, int(sigma // 2)) if sigma >= 4 else 1


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of (N, C, H, W) images, reflect padding, kernel of +-3 sigma."""
    if sigma <= 0:
        return x
    radius = max(1, math.ceil(3 * sigma))
    # reflect padding needs radius < size: clamp the radius, the tail of the kernel is negligible
    radius = min(radius, min(x.shape[-2:]) - 1)
    ks = 2 * radius + 1
    return kornia.filters.gaussian_blur2d(x, (ks, ks), (sigma, sigma), border_type="reflect")


def blur_down(x: torch.Tensor, sigma: float, mode: str) -> torch.Tensor:
    """Blur by ``sigma`` px and subsample by :func:`downsample_factor`.

    mode="blur_then_down": exact order (blur at full resolution, then box-average).
    mode="down_then_blur": box-average first, then blur with the residual sigma. The box
    filter of width f already has variance (f^2 - 1) / 12, which is subtracted. Same
    result up to small differences, much cheaper for large sigma.
    """
    f = downsample_factor(sigma)
    if mode == "blur_then_down":
        y = gaussian_blur(x, sigma)
        return F.avg_pool2d(y, f) if f > 1 else y
    if mode == "down_then_blur":
        y = F.avg_pool2d(x, f) if f > 1 else x
        residual = math.sqrt(max(sigma**2 - (f**2 - 1) / 12.0, 0.0)) / f
        return gaussian_blur(y, residual)
    raise ValueError(f"unknown blur mode {mode!r}")


class LPIPSJudge(nn.Module):
    """Frozen LPIPS network. Inputs are RGB in [0, 1]; converted to [-1, 1] explicitly."""

    def __init__(self, net: str = "alex", device: str = "cpu") -> None:
        super().__init__()
        import lpips  # heavy import, only when a judge is needed

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # torchvision "pretrained" deprecation noise
            self.model = lpips.LPIPS(net=net, verbose=False)
        self.model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.net = net

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Per-image distance, shape (N,)."""
        return self.model(x * 2.0 - 1.0, y * 2.0 - 1.0).flatten()

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Unit-normalised backbone features of RGB images in [0, 1].

        Splitting LPIPS into ``features`` + ``distance`` lets a fixed image (the target,
        or a target cell compared with many tiles) be encoded once.
        """
        import lpips

        h = self.model.net.forward(self.model.scaling_layer(x * 2.0 - 1.0))
        return [lpips.normalize_tensor(f) for f in h]

    def distance(self, fx: list[torch.Tensor], fy: list[torch.Tensor]) -> torch.Tensor:
        """LPIPS from two feature lists (broadcastable batches); shape (N,)."""
        total = 0.0
        for lin, a, b in zip(self.model.lins, fx, fy):
            total = total + lin((a - b) ** 2).mean(dim=(-2, -1))
        return total.flatten()

    @torch.no_grad()
    def tiled(self, x: torch.Tensor, y: torch.Tensor, tile: int) -> float:
        """LPIPS of two large (1, 3, H, W) images, averaged over tiles weighted by area.

        LPIPS is itself a spatial average, so this matches the whole-image value up to
        border effects, with bounded memory.
        """
        if tile <= 0 or max(x.shape[-2:]) <= tile:
            return float(self(x, y).mean())
        h, w = x.shape[-2:]
        total, area = 0.0, 0
        for i in range(0, h, tile):
            for j in range(0, w, tile):
                xs, ys = x[..., i : i + tile, j : j + tile], y[..., i : i + tile, j : j + tile]
                if min(xs.shape[-2:]) < 32:  # too small for the network's receptive field
                    continue
                a = xs.shape[-2] * xs.shape[-1]
                total += float(self(xs, ys).mean()) * a
                area += a
        return total / area
