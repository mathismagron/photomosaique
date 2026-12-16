"""Figures comparing several runs on the same target image.

    uv run python scripts/make_figures.py runs/2026-12-16_{b0,b1,a,b,b2}_astronaut

Writes into ``--out`` (default: runs/figures_<target>_<date>/):
* mosaics.png  : target + every mosaic (top), the same blurred by one cell ("far view", bottom)
* zooms.png    : 3 contour zones (rows) x target + methods (columns), at full tile resolution
* loss_<run>.png : optimisation curves of the B / B2 runs (loss terms and temperature)
and the individual crops into ``<run>/crops/zone<i>.png`` of each run.

Contour zones: windows of ``--zone-cells`` x ``--zone-cells`` cells with the largest
Sobel gradient energy of the target, chosen greedily without overlap.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mosaic.data import load_target, read_image, save_image  # noqa: E402
from mosaic.perceptual import gaussian_blur  # noqa: E402
from mosaic.pipeline import load_run_config  # noqa: E402


def method_label(cfg) -> str:
    if cfg.method == "b" and cfg.diff.offset:
        return "B2"
    return cfg.method.upper()


def contour_zones(target: torch.Tensor, rows: int, cols: int, zone: int, n: int) -> list[tuple[int, int]]:
    """Top-left cells (r, c) of ``n`` non-overlapping zone x zone windows with the most edges."""
    gray = target.mean(0, keepdim=True)[None]  # (1, 1, H, W)
    kx = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    gx = F.conv2d(gray, kx.view(1, 1, 3, 3), padding=1)
    gy = F.conv2d(gray, kx.t().reshape(1, 1, 3, 3), padding=1)
    mag = (gx**2 + gy**2).sqrt()[0, 0]
    px = target.shape[-1] // cols
    per_cell = mag.view(rows, px, cols, px).sum((1, 3))  # (rows, cols)
    win = F.avg_pool2d(per_cell[None, None], zone, stride=1)[0, 0]  # (rows-zone+1, cols-zone+1)
    taken = torch.zeros(rows, cols, dtype=torch.bool)
    zones: list[tuple[int, int]] = []
    for flat in win.flatten().argsort(descending=True).tolist():
        r, c = divmod(flat, win.shape[1])
        if taken[r : r + zone, c : c + zone].any():
            continue
        zones.append((r, c))
        taken[r : r + zone, c : c + zone] = True
        if len(zones) == n:
            break
    return zones


def to_np(img: torch.Tensor) -> np.ndarray:
    return img.clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--out", default=None)
    parser.add_argument("--zones", type=int, default=3)
    parser.add_argument("--zone-cells", type=int, default=8)
    args = parser.parse_args()

    runs = [Path(p) for p in args.run_dirs]
    cfgs = [load_run_config(r) for r in runs]
    targets = {c.data.target for c in cfgs}
    grids = {(c.grid.rows, c.grid.cols) for c in cfgs}
    if len(targets) != 1 or len(grids) != 1:
        raise SystemExit(f"runs must share target and grid, got {targets} {grids}")
    cfg0 = cfgs[0]
    rows, cols = cfg0.grid.rows, cfg0.grid.cols
    px = cfg0.data.render_px
    stem = Path(cfg0.data.target).stem
    out = Path(args.out or Path(cfg0.runs_dir) / f"figures_{stem}_{dt.date.today().isoformat()}")
    out.mkdir(parents=True, exist_ok=True)

    target = load_target(cfg0.data.target, rows, cols, px)
    mosaics = [read_image(r / "mosaic.png") for r in runs]
    metrics = [json.loads((r / "metrics.json").read_text()) if (r / "metrics.json").exists() else {}
               for r in runs]
    labels = [method_label(c) for c in cfgs]

    # --- full mosaics and far view
    n = len(runs) + 1
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 2.0 * 2 * rows / cols * 1.6 + 1))
    axes = np.atleast_2d(axes)
    sigma = px  # one cell
    small = lambda x: F.avg_pool2d(x[None], 4)[0]  # noqa: E731  (keeps the figure light)
    for j, (img, title) in enumerate([(target, "cible")] + list(zip(mosaics, labels))):
        img = small(img)
        far = gaussian_blur(img[None], sigma / 4)[0]
        if j > 0 and metrics[j - 1]:
            m = metrics[j - 1]
            title = (f"{title}\nΔE {m.get('dE2000_mean', float('nan')):.2f} · "
                     f"LPIPS {m.get('lpips_alex', float('nan')):.3f}")
        axes[0, j].imshow(to_np(img))
        axes[0, j].set_title(title, fontsize=9)
        axes[1, j].imshow(to_np(far))
        for ax in axes[:, j]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel("vue de près")
    axes[1, 0].set_ylabel("vue de loin (flou 1 cellule)")
    fig.tight_layout()
    fig.savefig(out / "mosaics.png", dpi=150)
    plt.close(fig)

    # --- contour zones
    zone = min(args.zone_cells, rows, cols)
    zones = contour_zones(load_target(cfg0.data.target, rows, cols, 8), rows, cols, zone, args.zones)
    fig, axes = plt.subplots(len(zones), n, figsize=(2.6 * n, 2.6 * len(zones)))
    axes = np.atleast_2d(axes)
    for i, (r, c) in enumerate(zones):
        sl = (slice(None), slice(r * px, (r + zone) * px), slice(c * px, (c + zone) * px))
        for j, (img, title) in enumerate([(target, "cible")] + list(zip(mosaics, labels))):
            crop = img[sl]
            axes[i, j].imshow(to_np(crop))
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(title, fontsize=10)
            if j > 0:
                (runs[j - 1] / "crops").mkdir(exist_ok=True)
                save_image(crop, runs[j - 1] / "crops" / f"zone{i}.png")
        axes[i, 0].set_ylabel(f"zone {i} (cellules {r},{c})")
    fig.tight_layout()
    fig.savefig(out / "zooms.png", dpi=150)
    plt.close(fig)

    # --- optimisation curves of B runs
    for run, cfg, label in zip(runs, cfgs, labels):
        sel = run / "selection.json"
        if cfg.method != "b" or not sel.exists():
            continue
        hist = json.loads(sel.read_text()).get("history", [])
        if not hist:
            continue
        it = [h["iter"] for h in hist]
        fig, ax = plt.subplots(figsize=(7, 4))
        for key in ("total", "lpips", "lab", "div", "offset_reg"):
            if key in hist[0]:
                ax.plot(it, [h[key] for h in hist], label=key)
        ax.set_yscale("log")
        ax.set_xlabel("itération")
        ax.set_ylabel("loss (échelle log)")
        ax2 = ax.twinx()
        ax2.plot(it, [h["tau"] for h in hist], "k--", lw=1, label="τ")
        ax2.plot(it, [h["mean_max_p"] for h in hist], "k:", lw=1, label="max p moyen")
        ax2.set_yscale("log")
        ax2.set_ylabel("τ, max p")
        lines = ax.get_legend_handles_labels()
        lines2 = ax2.get_legend_handles_labels()
        ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], fontsize=8, loc="upper right")
        ax.set_title(f"{label} — {run.name}")
        fig.tight_layout()
        fig.savefig(out / f"loss_{run.name}.png", dpi=150)
        plt.close(fig)

    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
