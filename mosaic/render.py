"""Grid assembly, resizing and colour transfer. Pure tensor functions, no Python loops."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from mosaic.color import lab_to_rgb, rgb_to_lab


def assemble_grid(cells: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """(rows*cols, ch, s, s) cells in row-major order -> (ch, rows*s, cols*s) image."""
    n, ch, s, s2 = cells.shape
    if n != rows * cols or s != s2:
        raise ValueError(f"expected {rows * cols} square cells, got {tuple(cells.shape)}")
    return cells.view(rows, cols, ch, s, s).permute(2, 0, 3, 1, 4).reshape(ch, rows * s, cols * s)


def split_grid(image: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Inverse of :func:`assemble_grid`: (ch, rows*s, cols*s) -> (rows*cols, ch, s, s)."""
    ch, h, w = image.shape
    if h % rows or w % cols or h // rows != w // cols:
        raise ValueError(f"image {h}x{w} does not split into {rows}x{cols} square cells")
    s = h // rows
    return image.view(ch, rows, s, cols, s).permute(1, 3, 0, 2, 4).reshape(rows * cols, ch, s, s)


def resize(images: torch.Tensor, size: int | tuple[int, int]) -> torch.Tensor:
    """Resize (N, C, H, W) images. Exact box averaging for integer downscales,
    antialiased bilinear otherwise."""
    if isinstance(size, int):
        size = (size, size)
    h, w = images.shape[-2:]
    if (h, w) == tuple(size):
        return images
    if h % size[0] == 0 and w % size[1] == 0 and h // size[0] == w // size[1]:
        return F.avg_pool2d(images, kernel_size=h // size[0])
    return F.interpolate(images, size=size, mode="bilinear", antialias=True, align_corners=False)


def reinhard_mean_shift(tiles: torch.Tensor, cells: torch.Tensor, alpha: float) -> torch.Tensor:
    """Shift each tile's mean Lab colour towards its cell's mean by a fraction ``alpha``.

    tiles: (C, 3, h, w) RGB in [0, 1]; cells: (C, 3, h', w') RGB in [0, 1] (any size).
    alpha = 0 returns the tiles unchanged, alpha = 1 matches the means exactly.
    """
    if alpha == 0:
        return tiles
    tile_lab = rgb_to_lab(tiles)
    shift = rgb_to_lab(cells).mean(dim=(-2, -1), keepdim=True) - tile_lab.mean(
        dim=(-2, -1), keepdim=True
    )
    return lab_to_rgb(tile_lab + alpha * shift)


def apply_lab_offset(images: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """Add one Lab offset per image: images (C, 3, h, w) RGB in [0, 1], offset (C, 3)."""
    return lab_to_rgb(rgb_to_lab(images) + offset[:, :, None, None])
