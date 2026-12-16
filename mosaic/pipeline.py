"""Run orchestration: method selection -> render -> save -> evaluate.

The scripts in ``scripts/`` are thin command-line wrappers around these functions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import yaml

from mosaic.baselines import Selection, select_b0, select_b1
from mosaic.diffmosaic import select_b
from mosaic.config import Config, config_from_dict, save_config
from mosaic.data import Library, load_library, load_target, read_image, save_image
from mosaic.metrics import evaluate_mosaic
from mosaic.perceptual import LPIPSJudge
from mosaic.rerank import select_a
from mosaic.render import apply_lab_offset, assemble_grid, reinhard_mean_shift, split_grid
from mosaic.utils import Timer, get_device, make_run_dir, run_metadata, seed_everything

METHODS: dict[str, Callable[[Library, torch.Tensor, Config], Selection]] = {
    "b0": select_b0,
    "b1": select_b1,
    "a": select_a,
    "b": select_b,  # B2 is method "b" with diff.offset = true
}


def render_mosaic(lib: Library, ids: np.ndarray, target: torch.Tensor, rows: int, cols: int,
                  px: int, reinhard_alpha: float, device: str = "cpu",
                  lab_offset: np.ndarray | None = None) -> torch.Tensor:
    """Final mosaic (3, rows*px, cols*px). Colour transfer uses the target cells' means;
    the optional per-cell Lab offset (B2) is added after it."""
    tiles = lib.tiles(ids, px, device)
    if reinhard_alpha:
        cells = split_grid(target.to(device), rows, cols)
        tiles = reinhard_mean_shift(tiles, cells, reinhard_alpha)
    if lab_offset is not None:
        tiles = apply_lab_offset(tiles, torch.as_tensor(lab_offset, device=device))
    return assemble_grid(tiles, rows, cols).clamp(0, 1)


def run(cfg: Config, judges: dict[str, LPIPSJudge] | None = None) -> Path:
    """Execute one run in a fresh ``runs/<date>_<name>/`` folder and return it."""
    seed_everything(cfg.seed)
    device = get_device()
    run_dir = make_run_dir(cfg.runs_dir, cfg.name)
    save_config(cfg, run_dir / "config.yaml", meta=run_metadata(cfg.seed, device))
    rows, cols = cfg.grid.rows, cfg.grid.cols
    timer = Timer()

    lib = load_library(cfg.data.cache_dir, cfg.data.library)
    target = load_target(cfg.data.target, rows, cols, cfg.data.search_px)
    cells = split_grid(target, rows, cols)

    with timer("select"):
        selection = METHODS[cfg.method](lib, cells, cfg)
    with timer("render"):
        mosaic = render_mosaic(lib, selection.ids, target, rows, cols, cfg.data.render_px,
                               selection.reinhard_alpha, device, selection.lab_offset)

    np.save(run_dir / "ids.npy", selection.ids)
    if selection.lab_offset is not None:
        np.save(run_dir / "lab_offset.npy", selection.lab_offset)
    save_image(mosaic, run_dir / "mosaic.png")
    (run_dir / "selection.json").write_text(json.dumps(selection.info, indent=2))
    (run_dir / "timing.json").write_text(json.dumps(timer.durations, indent=2))

    evaluate_run(run_dir, judges)
    return run_dir


def load_run_config(run_dir: Path) -> Config:
    raw = yaml.safe_load((run_dir / "config.yaml").read_text())
    raw.pop("meta", None)
    return config_from_dict(raw)


def make_judges(nets: list[str], device: str) -> dict[str, LPIPSJudge]:
    return {net: LPIPSJudge(net, device) for net in nets}


def evaluate_run(run_dir: str | Path, judges: dict[str, LPIPSJudge] | None = None) -> dict:
    """Compute the common metrics of a run folder and write ``metrics.json``."""
    run_dir = Path(run_dir)
    cfg = load_run_config(run_dir)
    ev = cfg.eval
    judges = judges if judges is not None else make_judges(ev.lpips_nets, get_device())
    target = load_target(cfg.data.target, cfg.grid.rows, cfg.grid.cols, ev.cell_px)
    save_image(target, run_dir / "target_eval.png")
    mosaic = read_image(run_dir / "mosaic.png")
    ids = np.load(run_dir / "ids.npy")
    metrics = evaluate_mosaic(mosaic, target, ids, ev.cell_px, ev.sigmas_cells, ev.blur_mode,
                              judges, ev.lpips_tile)
    timing = json.loads((run_dir / "timing.json").read_text())
    for name, seconds in timing.items():
        metrics[f"time_{name}_s"] = round(seconds, 3)
    metrics["time_total_s"] = round(sum(timing.values()), 3)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics
