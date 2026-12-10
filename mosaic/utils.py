"""Small helpers: device, seeding, run folders, provenance, timing."""

from __future__ import annotations

import datetime as dt
import platform
import random
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np
import torch


def get_device() -> str:
    """Device-agnostic choice; ROCm builds of PyTorch also report through ``torch.cuda``."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def git_commit(repo: str | Path = ".") -> str:
    """Current commit hash, with a ``-dirty`` suffix when the tree has local changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "none"
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True
    ).stdout.strip()
    return sha + ("-dirty" if dirty else "")


def make_run_dir(runs_dir: str | Path, name: str, date: dt.date | None = None) -> Path:
    """Create ``runs/<YYYY-MM-DD>_<name>/`` and never reuse an existing folder.

    If the folder already exists, a suffix ``_2``, ``_3``... is added.
    """
    date = date or dt.date.today()
    base = Path(runs_dir) / f"{date.isoformat()}_{name}"
    path, n = base, 1
    while path.exists():
        n += 1
        path = base.with_name(f"{base.name}_{n}")
    path.mkdir(parents=True)
    return path


def run_metadata(seed: int, device: str) -> dict:
    return {
        "seed": seed,
        "device": device,
        "git_commit": git_commit(),
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "host": platform.node(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
    }


class Timer:
    """Accumulates named wall-clock durations (seconds)."""

    def __init__(self) -> None:
        self.durations: dict[str, float] = {}

    @contextmanager
    def __call__(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.durations[name] = self.durations.get(name, 0.0) + time.perf_counter() - start
