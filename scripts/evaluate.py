"""(Re)compute the common metrics of existing run folders (writes metrics.json).

    uv run python scripts/evaluate.py runs/2026-12-09_b1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mosaic.pipeline import evaluate_run, load_run_config, make_judges  # noqa: E402
from mosaic.utils import get_device  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+")
    args = parser.parse_args()

    judges = None
    for run_dir in map(Path, args.run_dirs):
        if judges is None:  # load the networks once for all runs
            judges = make_judges(load_run_config(run_dir).eval.lpips_nets, get_device())
        metrics = evaluate_run(run_dir, judges)
        print(run_dir, json.dumps(metrics))


if __name__ == "__main__":
    main()
