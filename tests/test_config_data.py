import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from mosaic import data as data_mod
from mosaic.config import load_config
from mosaic.data import LibrarySource, build_cache, load_library, load_target

ROOT = Path(__file__).resolve().parents[1]


def test_base_config_loads_and_inherits(cfg):
    assert cfg.method == "b1"
    assert cfg.grid.rows == 60 and cfg.grid.cols == 80


def test_small_and_overrides():
    cfg = load_config(ROOT / "configs" / "b1.yaml", ["assign.k=16"], small=True)
    assert (cfg.grid.rows, cfg.grid.cols) == (15, 20)
    assert cfg.assign.k == 8  # small wins over the override: quick tests stay small
    cfg = load_config(ROOT / "configs" / "b1.yaml", ["assign.k=16"])
    assert cfg.assign.k == 16


def test_unknown_key_fails(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(f"inherit: {ROOT / 'configs' / 'base.yaml'}\ngrid: {{rows: 2, cols: 2, depth: 3}}\n")
    with pytest.raises(KeyError):
        load_config(bad)


def test_load_target_crops_to_grid_ratio(tmp_path):
    path = tmp_path / "t.png"
    Image.fromarray(np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)).save(path)
    t = load_target(path, rows=15, cols=20, cell_px=8)
    assert t.shape == (3, 120, 160)
    assert 0.0 <= float(t.min()) and float(t.max()) <= 1.0


def test_build_and_load_cache(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, size=(10, 96, 96, 3), dtype=np.uint8)

    def fake_source(raw_dir):
        return LibrarySource(splits=[("all", 10)], chunks=lambda: iter([images[:6], images[6:]]))

    monkeypatch.setitem(data_mod.LIBRARIES, "fake", fake_source)
    build_cache("fake", tmp_path / "raw", tmp_path / "cache", grid=8, batch_size=4)
    lib = load_library(tmp_path / "cache", "fake")
    assert lib.tiles_hi.shape == (10, 96, 96, 3)
    assert lib.tiles_lo.shape == (10, 32, 32, 3)
    assert lib.desc.shape == (10, 192) and lib.mean_lab.shape == (10, 3)
    assert np.array_equal(np.asarray(lib.tiles_hi), images)
    assert json.loads((tmp_path / "cache" / "fake" / "manifest.json").read_text())["count"] == 10
    # tiles() keeps the requested order, duplicates included
    t = lib.tiles(np.array([3, 1, 3]), 64)
    assert t.shape == (3, 3, 64, 64) and torch.equal(t[0], t[2])
    with pytest.raises(FileExistsError):
        build_cache("fake", tmp_path / "raw", tmp_path / "cache", grid=8, batch_size=4)
