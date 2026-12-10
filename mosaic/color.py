"""sRGB <-> CIE Lab conversions (differentiable, via kornia).

Convention: RGB tensors are float in [0, 1] with shape (..., 3, H, W); Lab has
L in [0, 100] and a, b roughly in [-128, 127].
"""

from __future__ import annotations

import kornia
import torch

# Lower bound applied before rgb->Lab: the sRGB linearisation and the cube root in the
# Lab formula have unbounded or NaN gradients at exactly 0.
RGB_EPS = 1e-4


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    return kornia.color.rgb_to_lab(rgb.clamp(RGB_EPS, 1.0))


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    return kornia.color.lab_to_rgb(lab, clip=True)


def uint8_hwc_to_float(images) -> torch.Tensor:
    """(N, H, W, 3) uint8 numpy/tensor -> (N, 3, H, W) float32 in [0, 1]."""
    x = torch.as_tensor(images)
    return x.permute(0, 3, 1, 2).float().div_(255.0)


def float_to_uint8_hwc(images: torch.Tensor) -> torch.Tensor:
    """(N, 3, H, W) or (3, H, W) float in [0, 1] -> uint8 channels-last."""
    x = images.detach().clamp(0, 1).mul(255.0).round().to(torch.uint8)
    return x.movedim(-3, -1).cpu()
