from pathlib import Path

import pytest

from mosaic.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg():
    return load_config(ROOT / "configs" / "b1.yaml")
