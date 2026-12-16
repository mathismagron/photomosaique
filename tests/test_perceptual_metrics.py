import numpy as np
import torch

from mosaic.metrics import diversity_metrics, far_view_metrics
from mosaic.perceptual import blur_down, downsample_factor


def test_downsample_factor_rule():
    assert downsample_factor(2) == 1
    assert downsample_factor(4) == 2
    assert downsample_factor(16) == 8
    assert downsample_factor(64) == 32


def test_blur_modes_agree():
    torch.manual_seed(0)
    x = torch.rand(1, 3, 256, 256)
    for sigma in (8.0, 16.0, 32.0):
        exact = blur_down(x, sigma, "blur_then_down")
        fast = blur_down(x, sigma, "down_then_blur")
        assert exact.shape == fast.shape
        # compare away from the borders, where padding differs
        m = 2
        assert (exact - fast)[..., m:-m, m:-m].abs().max() < 0.02


def test_far_view_metrics_identical_images():
    img = torch.rand(3, 64, 96)
    m = far_view_metrics(img, img.clone(), [4.0, 16.0], "blur_then_down")
    assert all(abs(v) < 1e-9 for k, v in m.items() if k.startswith("dE2000"))
    assert all(abs(v - 1) < 1e-9 for k, v in m.items() if k.startswith("ssim"))


def test_diversity_metrics():
    assert diversity_metrics(np.array([3, 3, 5, 7, 3])) == {"n_distinct": 3, "max_reuse": 3}


def test_lpips_weights_fallback(tmp_path):
    import pytest

    from mosaic.perceptual import resolve_lpips_weights

    pkg, fallback = tmp_path / "pkg", tmp_path / "fallback"
    pkg.mkdir()
    fallback.mkdir()
    (fallback / "alex.pth").write_bytes(b"x")
    assert resolve_lpips_weights("alex", pkg, fallback) == fallback / "alex.pth"
    (pkg / "alex.pth").write_bytes(b"y")
    assert resolve_lpips_weights("alex", pkg, fallback) == pkg / "alex.pth"  # package first
    with pytest.raises(FileNotFoundError):
        resolve_lpips_weights("vgg", pkg, fallback)
