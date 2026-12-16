"""Environment check on the machine that will run the methods (GPU node on the cluster).

    python scripts/check_env.py --cache-dir data/cache

Prints the versions and the device, runs LPIPS forward/backward, the exact search and
a few soft-render steps on that device, and reports whether the tile cache exists.
Exits with a non-zero status if anything required fails.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mosaic.descriptors import build_index, faiss_available, search  # noqa: E402
from mosaic.diffmosaic import soft_cells  # noqa: E402
from mosaic.perceptual import LPIPSJudge  # noqa: E402
from mosaic.render import assemble_grid  # noqa: E402
from mosaic.utils import get_device  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--library", default="stl10")
    args = parser.parse_args()

    device = get_device()
    print(f"torch {torch.__version__} | device {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
    print(f"knn backend: {'faiss' if faiss_available() else 'torch'} (auto)")
    if device != "cuda":
        print("WARNING: no GPU visible; everything will run on CPU")

    t0 = time.perf_counter()
    judges = {net: LPIPSJudge(net, device) for net in ("alex", "vgg")}
    x = torch.rand(2, 3, 128, 128, device=device, requires_grad=True)
    y = torch.rand(2, 3, 128, 128, device=device)
    for net, judge in judges.items():
        d = judge(x, y).sum()
        d.backward()
        assert torch.isfinite(x.grad).all(), f"LPIPS-{net}: non-finite gradient"
        print(f"LPIPS-{net}: forward/backward ok ({float(d.detach()):.3f})")

    rng = np.random.default_rng(0)
    base = rng.normal(size=(20000, 192)).astype(np.float32)
    dist, ids = search(build_index(base, "auto"), base[:100], 8)
    assert (ids[:, 0] == np.arange(100)).all(), "exact search failed"
    print("exact search ok")

    theta = torch.randn(48, 8, device=device, requires_grad=True)
    cand = torch.rand(48, 8, 3, 8, 8, device=device)
    for _ in range(5):
        cells, _ = soft_cells(theta, cand, 0.5)
        m = assemble_grid(cells, 6, 8)[None]
        judges["alex"].distance(judges["alex"].features(m), judges["alex"].features(m.detach() * 0.9)).sum().backward()
    assert torch.isfinite(theta.grad).all()
    print(f"soft render + LPIPS gradient ok | checks took {time.perf_counter() - t0:.1f} s")

    manifest = Path(args.cache_dir) / args.library / "manifest.json"
    print(f"tile cache: {'found' if manifest.exists() else 'not built yet'} ({manifest.parent})")
    print("ENV OK")


if __name__ == "__main__":
    main()
