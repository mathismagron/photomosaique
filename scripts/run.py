"""Run one method on one target image, in a new runs/<date>_<name>/ folder.

    uv run python scripts/run.py --config configs/b1.yaml --small
    uv run python scripts/run.py --config configs/b1.yaml --name b1_K16 --set assign.k=16
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mosaic.config import load_config  # noqa: E402
from mosaic.pipeline import run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--name", default=None, help="run name (default: name in the config)")
    parser.add_argument("--target", default=None, help="target image (default: data.target)")
    parser.add_argument("--small", action="store_true", help="quick test settings (small section)")
    parser.add_argument("--set", nargs="+", action="extend", default=[], metavar="KEY=VALUE",
                        help="config overrides, e.g. assign.k=16")
    args = parser.parse_args()

    overrides = list(args.set)
    if args.target:
        overrides.append(f"data.target={args.target}")
    if args.name:
        overrides.append(f"name={args.name}")
    cfg = load_config(args.config, overrides, small=args.small)
    if args.small and not args.name:
        cfg.name = f"{cfg.name}_small"

    run_dir = run(cfg)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    print(f"run: {run_dir}")
    for key, value in metrics.items():
        print(f"  {key:>22}: {value}")


if __name__ == "__main__":
    main()
