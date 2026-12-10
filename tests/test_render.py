import pytest
import torch

from mosaic.render import assemble_grid, reinhard_mean_shift, resize, split_grid
from mosaic.color import rgb_to_lab


def test_assemble_grid_shape_and_placement():
    rows, cols, s = 3, 4, 5
    # cell c is filled with the constant value c
    cells = torch.arange(rows * cols, dtype=torch.float32).view(-1, 1, 1, 1).expand(-1, 3, s, s)
    img = assemble_grid(cells.contiguous(), rows, cols)
    assert img.shape == (3, rows * s, cols * s)
    for r in range(rows):
        for c in range(cols):
            block = img[:, r * s : (r + 1) * s, c * s : (c + 1) * s]
            assert torch.all(block == r * cols + c)


def test_split_is_inverse_of_assemble():
    cells = torch.rand(15 * 20, 3, 8, 8)
    img = assemble_grid(cells, 15, 20)
    assert torch.equal(split_grid(img, 15, 20), cells)
    assert torch.equal(assemble_grid(split_grid(img, 15, 20), 15, 20), img)


def test_assemble_rejects_wrong_count():
    with pytest.raises(ValueError):
        assemble_grid(torch.rand(11, 3, 4, 4), 3, 4)


def test_assemble_is_differentiable():
    cells = torch.rand(6, 3, 4, 4, requires_grad=True)
    assemble_grid(cells, 2, 3).sum().backward()
    assert torch.all(cells.grad == 1)


def test_resize_integer_factor_is_box_average():
    x = torch.rand(2, 3, 96, 96)
    y = resize(x, 32)
    assert y.shape == (2, 3, 32, 32)
    assert torch.allclose(y[0, 0, 0, 0], x[0, 0, :3, :3].mean())


def test_reinhard_alpha_zero_is_identity_and_one_matches_mean():
    tiles, cells = torch.rand(4, 3, 16, 16) * 0.5 + 0.25, torch.rand(4, 3, 8, 8) * 0.5 + 0.25
    assert torch.equal(reinhard_mean_shift(tiles, cells, 0.0), tiles)
    shifted = reinhard_mean_shift(tiles, cells, 1.0)
    got = rgb_to_lab(shifted).mean(dim=(-2, -1))
    want = rgb_to_lab(cells).mean(dim=(-2, -1))
    assert torch.allclose(got, want, atol=0.5)  # small error from gamut clipping
