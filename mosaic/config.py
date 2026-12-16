"""Run configuration: typed dataclasses filled from YAML files.

All hyperparameter values live in ``configs/*.yaml``; the dataclasses below have no
defaults on purpose, so that a missing key fails loudly instead of silently using a
value hidden in the code. A method config names its parent with ``inherit:`` and only
overrides the keys it changes.
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class GridConfig:
    rows: int  # number of cells vertically (gh)
    cols: int  # number of cells horizontally (gw)


@dataclass
class DataConfig:
    library: str  # tile library name, e.g. "stl10"
    cache_dir: str  # root of the .npy caches; the library lives in <cache_dir>/<library>
    target: str  # path of the target image
    search_px: int  # tile/cell size used for descriptors and optimisation (s)
    render_px: int  # tile size of the final rendered mosaic


@dataclass
class DescriptorConfig:
    lab_grid: int  # descriptor = Lab image downsampled to lab_grid x lab_grid
    batch_size: int  # images per batch when computing descriptors
    knn: str  # exact search backend: "faiss", "torch" or "auto" (faiss if installed)


@dataclass
class AssignConfig:
    k: int  # candidates kept per cell by the Lab search
    k_max: int  # largest k tried when the no-reuse matching is infeasible
    unique: bool  # forbid reusing a tile (bipartite matching)
    reinhard_alpha: float  # strength of the Lab mean shift towards the cell (0 = off)


@dataclass
class EvalConfig:
    cell_px: int  # evaluation resolution: target resized to (rows*cell_px, cols*cell_px)
    sigmas_cells: list[float]  # blur scales for the "far view" metrics, in cell units
    blur_mode: str  # "blur_then_down" (exact) or "down_then_blur" (fast approximation)
    lpips_nets: list[str]  # LPIPS backbones used as close-view judges
    lpips_tile: int  # LPIPS on large images is computed on tiles of this size (0 = whole)


@dataclass
class RerankConfig:
    """Method A: Lab top-k, then reranking by LPIPS between blurred tile and cell."""
    k: int  # Lab candidates reranked per cell
    px: int  # resolution of tile and cell when they are compared
    sigmas_px: list[float]  # blur scales (at ``px``) of the comparison; distances are summed
    lpips_net: str  # LPIPS backbone used as judge
    batch_size: int  # (cell, candidate) pairs per LPIPS batch


@dataclass
class DiffConfig:
    """Method B: differentiable mosaic (soft tile choice optimised against LPIPS)."""
    k: int  # Lab candidates per cell (the only choices the optimisation can make)
    k_fallback: int  # smaller k retried when the candidate tensor does not fit in memory
    iters: int  # Adam iterations
    lr: float  # Adam learning rate of the logits
    tau_start: float  # softmax temperature at the first iteration
    tau_end: float  # temperature at the last iteration (geometric decay in between)
    sigmas_cells: list[float]  # blur scales of the loss, in cell units ({s/2, s, 2s})
    lpips_net: str  # frozen judge
    blur_mode: str  # "down_then_blur" (candidates pre-pooled, exact by linearity) or "blur_then_down"
    min_loss_px: int  # blurred images are never subsampled below this short side (LPIPS needs room)
    lambda_lab: float  # weight of the blurred Lab colour term
    lab_scale: float  # Lab distances are divided by this (100: Delta E / 100, same order as LPIPS)
    lambda_div: float  # weight of the soft-usage penalty sum_t relu(u_t - 1)^2
    div_norm: str  # "sum" (as written) or "cells" (divided by the number of cells)
    offset: bool  # B2 ablation: learn one Lab offset per cell
    lambda_offset: float  # L2 weight on the offsets (in lab_scale units)
    lr_offset: float  # Adam learning rate of the offsets (Lab units)
    log_every: int  # iterations between two history records


@dataclass
class SmallConfig:
    rows: int
    cols: int
    k: int
    iters: int


@dataclass
class Config:
    name: str
    method: str  # "b0" | "b1" | "a" | "b"
    seed: int
    runs_dir: str
    grid: GridConfig
    data: DataConfig
    descriptor: DescriptorConfig
    assign: AssignConfig
    rerank: RerankConfig
    diff: DiffConfig
    eval: EvalConfig
    small: SmallConfig

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _read_yaml_chain(path: Path) -> dict:
    """Read a YAML file and, recursively, the file named by its ``inherit`` key."""
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    parent = raw.pop("inherit", None)
    if parent is None:
        return raw
    return _deep_merge(_read_yaml_chain(path.parent / parent), raw)


def _parse_scalar(text: str) -> Any:
    return yaml.safe_load(text)


def apply_overrides(raw: dict, overrides: list[str]) -> dict:
    """Apply ``key.sub=value`` command-line overrides (values parsed as YAML)."""
    raw = dict(raw)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must look like key.sub=value, got {item!r}")
        dotted, text = item.split("=", 1)
        keys = dotted.split(".")
        node = raw
        for key in keys[:-1]:
            node[key] = dict(node.get(key, {}))
            node = node[key]
        node[keys[-1]] = _parse_scalar(text)
    return raw


def _build(cls: type, data: dict) -> Any:
    hints = typing.get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise KeyError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    missing = known - set(data)
    if missing:
        raise KeyError(f"missing keys for {cls.__name__}: {sorted(missing)}")
    kwargs = {}
    for f in fields(cls):
        value = data[f.name]
        hint = hints[f.name]
        if is_dataclass(hint):
            value = _build(hint, value)
        kwargs[f.name] = value
    return cls(**kwargs)


def config_from_dict(raw: dict) -> Config:
    return _build(Config, raw)


def load_config(path: str | Path, overrides: list[str] | None = None, small: bool = False) -> Config:
    """Load a config file (following ``inherit``), apply overrides, optionally shrink it.

    ``small`` applies the quick-test settings from the ``small`` section (grid, K of
    every method, iterations of B), so that every method is first tried on a small problem.
    """
    raw = _read_yaml_chain(Path(path))
    raw = apply_overrides(raw, overrides or [])
    if small:
        s = raw["small"]
        raw = apply_overrides(
            raw,
            [f"grid.rows={s['rows']}", f"grid.cols={s['cols']}", f"assign.k={s['k']}",
             f"rerank.k={s['k']}", f"diff.k={s['k']}", f"diff.iters={s['iters']}"],
        )
    return config_from_dict(raw)


def save_config(cfg: Config, path: str | Path, meta: dict[str, Any] | None = None) -> None:
    payload = cfg.to_dict()
    if meta:
        payload["meta"] = meta
    with open(path, "w") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)
