"""Markdown table of run results: methods in rows, metrics in columns.

    uv run python scripts/summarize.py runs/2026-12-09_*
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

COLUMNS = [
    ("dE2000_mean", "ΔE2000 flou ↓", "{:.2f}"),
    ("ssim_mean", "SSIM flou ↑", "{:.3f}"),
    ("lpips_alex", "LPIPS-alex ↓", "{:.3f}"),
    ("lpips_vgg", "LPIPS-vgg ↓", "{:.3f}"),
    ("n_distinct", "vignettes distinctes", "{}"),
    ("max_reuse", "réutilisation max", "{}"),
    ("time_total_s", "temps (s)", "{:.1f}"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+")
    args = parser.parse_args()

    header = ["run", "méthode", "cible", "grille"] + [title for _, title, _ in COLUMNS]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for run_dir in map(Path, sorted(args.run_dirs)):
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text())
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        method = cfg["method"]
        if method == "b" and cfg.get("diff", {}).get("offset"):
            method = "b2"
        cells = [
            run_dir.name,
            method,
            Path(cfg["data"]["target"]).stem,
            f"{cfg['grid']['rows']}×{cfg['grid']['cols']}",
        ]
        for key, _, fmt in COLUMNS:
            cells.append(fmt.format(metrics[key]) if key in metrics else "—")
        lines.append("| " + " | ".join(cells) + " |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
