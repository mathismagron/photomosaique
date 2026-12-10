"""Build the .npy cache of a tile library, once.

    uv run python scripts/build_cache.py --library stl10 --raw data/raw
    uv run python scripts/build_cache.py --library folder --raw /path/to/images --name places_sub
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mosaic.config import load_config  # noqa: E402
from mosaic.data import build_cache, load_library  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/base.yaml", help="for cache_dir and descriptor settings")
    parser.add_argument("--library", default=None, help="adapter: stl10 | folder (default: data.library)")
    parser.add_argument("--name", default=None, help="cache folder name (default: the adapter name)")
    parser.add_argument("--raw", default="data/raw", help="folder with the downloaded raw dataset")
    parser.add_argument("--cache-dir", default=None, help="cache root (default: data.cache_dir)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    library = args.library or cfg.data.library
    cache_dir = args.cache_dir or cfg.data.cache_dir
    t0 = time.perf_counter()
    out = build_cache(library, args.raw, cache_dir, cfg.descriptor.lab_grid,
                      cfg.descriptor.batch_size, name=args.name)
    print(f"cache written to {out} in {time.perf_counter() - t0:.1f} s")

    t0 = time.perf_counter()
    lib = load_library(cache_dir, args.name or library)
    print(f"reload: {time.perf_counter() - t0:.2f} s | tiles_96 {lib.tiles_hi.shape} "
          f"tiles_32 {lib.tiles_lo.shape} desc {lib.desc.shape} "
          f"finite={bool(np.isfinite(lib.desc).all())}")


if __name__ == "__main__":
    main()
