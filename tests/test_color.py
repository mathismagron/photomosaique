import torch

from mosaic.color import float_to_uint8_hwc, lab_to_rgb, rgb_to_lab, uint8_hwc_to_float


def test_lab_round_trip():
    torch.manual_seed(0)
    rgb = torch.rand(8, 3, 16, 16).clamp(0.01, 1.0)
    back = lab_to_rgb(rgb_to_lab(rgb))
    assert torch.allclose(back, rgb, atol=2e-3)


def test_lab_reference_values():
    white = torch.ones(1, 3, 1, 1)
    black = torch.zeros(1, 3, 1, 1)
    assert abs(float(rgb_to_lab(white)[0, 0]) - 100.0) < 0.1
    assert float(rgb_to_lab(black)[0, 0]) < 0.2


def test_lab_gradient_finite_on_black_pixels():
    rgb = torch.zeros(1, 3, 4, 4, requires_grad=True)
    rgb_to_lab(rgb).sum().backward()
    assert torch.isfinite(rgb.grad).all()


def test_uint8_conversions_round_trip():
    img = torch.randint(0, 256, (2, 5, 7, 3), dtype=torch.uint8)
    assert torch.equal(float_to_uint8_hwc(uint8_hwc_to_float(img)), img)
