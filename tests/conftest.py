from pathlib import Path

import pytest

from mosaic.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg():
    return load_config(ROOT / "configs" / "b1.yaml")


def make_tiny_library(n: int = 300, seed: int = 0):
    """In-memory tile library of smooth random images (same layout as a real cache)."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    from mosaic.data import Library
    from mosaic.descriptors import describe_uint8, mean_lab_from_descriptor

    g = torch.Generator().manual_seed(seed)
    coarse = torch.rand(n, 3, 4, 4, generator=g)
    hi = F.interpolate(coarse, size=96, mode="bilinear", align_corners=False)
    lo = F.avg_pool2d(hi, 3)
    to_u8 = lambda x: x.mul(255).round().byte().permute(0, 2, 3, 1).numpy()  # noqa: E731
    hi_u8, lo_u8 = to_u8(hi), to_u8(lo)
    desc = describe_uint8(lo_u8, 8, 128)
    return Library("tiny", hi_u8, lo_u8, desc,
                   np.ascontiguousarray(mean_lab_from_descriptor(desc, 8)), {})


@pytest.fixture(scope="session")
def tiny_lib():
    return make_tiny_library()


@pytest.fixture(scope="session")
def alex_judge():
    from mosaic.perceptual import LPIPSJudge

    return LPIPSJudge("alex", "cpu")
