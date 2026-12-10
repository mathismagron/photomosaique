"""Tile libraries (built once into .npy caches) and target images.

Cache layout, for a library ``<name>`` under ``<cache_dir>/<name>/``:
    tiles_96.npy   uint8 (N, 96, 96, 3)   source tiles, used for the final render
    tiles_32.npy   uint8 (N, 32, 32, 3)   search/optimisation size
    desc_lab8.npy  float32 (N, 192)       8x8 Lab descriptor
    manifest.json  sizes, splits and the order of the tiles

Each library is described by an adapter that yields uint8 (n, H, W, 3) chunks, so the
rest of the code never depends on where the tiles come from.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import torch
from numpy.lib.format import open_memmap
from PIL import Image

from mosaic.color import uint8_hwc_to_float
from mosaic.descriptors import describe_uint8, mean_lab_from_descriptor
from mosaic.render import resize

HI_PX = 96
LO_PX = 32


# --------------------------------------------------------------------------- adapters

@dataclass
class LibrarySource:
    splits: list[tuple[str, int]]  # (split name, number of images), in cache order
    chunks: Callable[[], Iterator[np.ndarray]]  # yields uint8 (n, HI_PX, HI_PX, 3)


def _stl10_source(raw_dir: Path, chunk: int = 2000) -> LibrarySource:
    """STL-10 binaries (as extracted by torchvision) read through a memory map.

    Files store (N, 3, 96, 96) uint8 in column-major order, i.e. axes (N, C, W, H).
    """
    folder = raw_dir / "stl10_binary"
    files = [("train", "train_X.bin"), ("test", "test_X.bin"), ("unlabeled", "unlabeled_X.bin")]
    arrays = []
    for split, fname in files:
        path = folder / fname
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run torchvision STL10(download=True) first")
        flat = np.memmap(path, dtype=np.uint8, mode="r")
        arrays.append((split, flat.reshape(-1, 3, HI_PX, HI_PX)))

    def chunks() -> Iterator[np.ndarray]:
        for _, arr in arrays:
            for start in range(0, len(arr), chunk):
                # (n, C, W, H) -> (n, H, W, C)
                yield np.ascontiguousarray(arr[start : start + chunk].transpose(0, 3, 2, 1))

    return LibrarySource(splits=[(s, len(a)) for s, a in arrays], chunks=chunks)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def center_square(img: Image.Image, size: int) -> np.ndarray:
    """Largest centred square, resized to size x size, as uint8 (size, size, 3)."""
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    img = img.convert("RGB").crop((left, top, left + side, top + side))
    return np.asarray(img.resize((size, size), Image.Resampling.LANCZOS))


def _folder_source(raw_dir: Path, chunk: int = 2000) -> LibrarySource:
    """Any folder of images (searched recursively, sorted paths), centre-cropped to squares.

    Generic adapter for other libraries (e.g. a Places365 subset, personal photos).
    """
    paths = sorted(p for p in raw_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise FileNotFoundError(f"no images found under {raw_dir}")

    def chunks() -> Iterator[np.ndarray]:
        for start in range(0, len(paths), chunk):
            batch = []
            for p in paths[start : start + chunk]:
                with Image.open(p) as img:
                    batch.append(center_square(img, HI_PX))
            yield np.stack(batch)

    return LibrarySource(splits=[(raw_dir.name, len(paths))], chunks=chunks)


LIBRARIES: dict[str, Callable[[Path], LibrarySource]] = {
    "stl10": _stl10_source,
    "folder": _folder_source,
}


def build_cache(library: str, raw_dir: str | Path, cache_dir: str | Path, grid: int,
                batch_size: int, name: str | None = None) -> Path:
    """Write the .npy cache of a library once. Refuses to overwrite an existing cache.

    ``library`` picks the adapter; ``name`` (default: ``library``) is the cache folder,
    i.e. the value to put in ``data.library`` of the configs.
    """
    out = Path(cache_dir) / (name or library)
    if (out / "manifest.json").exists():
        raise FileExistsError(f"cache {out} already exists; delete it explicitly to rebuild")
    out.mkdir(parents=True, exist_ok=True)
    source = LIBRARIES[library](Path(raw_dir))
    n = sum(count for _, count in source.splits)

    hi = open_memmap(out / "tiles_96.npy", mode="w+", dtype=np.uint8, shape=(n, HI_PX, HI_PX, 3))
    lo = open_memmap(out / "tiles_32.npy", mode="w+", dtype=np.uint8, shape=(n, LO_PX, LO_PX, 3))
    pos = 0
    for block in source.chunks():
        m = len(block)
        hi[pos : pos + m] = block
        small = resize(uint8_hwc_to_float(block), LO_PX)  # exact 3x3 box average
        lo[pos : pos + m] = small.mul(255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
        pos += m
    assert pos == n, (pos, n)
    hi.flush()
    lo.flush()
    del hi

    desc = describe_uint8(lo, grid, batch_size)
    np.save(out / "desc_lab8.npy", desc)
    manifest = {
        "library": name or library,
        "adapter": library,
        "raw_dir": str(raw_dir),
        "count": n,
        "splits": [{"name": s, "count": c} for s, c in source.splits],
        "hi_px": HI_PX,
        "lo_px": LO_PX,
        "descriptor": {"type": "lab_grid", "grid": grid, "computed_from_px": LO_PX},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return out


# --------------------------------------------------------------------------- loading

@dataclass
class Library:
    name: str
    tiles_hi: np.ndarray  # memory-mapped uint8 (N, 96, 96, 3)
    tiles_lo: np.ndarray  # memory-mapped uint8 (N, 32, 32, 3)
    desc: np.ndarray  # float32 (N, 3*g*g)
    mean_lab: np.ndarray  # float32 (N, 3)
    manifest: dict

    def __len__(self) -> int:
        return len(self.desc)

    def tiles(self, ids: np.ndarray, size: int, device: str = "cpu") -> torch.Tensor:
        """Tiles ``ids`` as float (len(ids), 3, size, size) in [0, 1], from the closest cache."""
        ids = np.asarray(ids, dtype=np.int64)
        src = self.tiles_lo if size <= LO_PX else self.tiles_hi
        uniq, inverse = np.unique(ids, return_inverse=True)  # sorted reads on the memmap
        x = uint8_hwc_to_float(np.asarray(src[uniq])).to(device)
        return resize(x, size)[torch.as_tensor(inverse, device=device)]


def load_library(cache_dir: str | Path, library: str) -> Library:
    folder = Path(cache_dir) / library
    manifest_path = folder / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"no cache in {folder}: run scripts/build_cache.py first")
    manifest = json.loads(manifest_path.read_text())
    desc = np.load(folder / "desc_lab8.npy")
    grid = manifest["descriptor"]["grid"]
    return Library(
        name=library,
        tiles_hi=np.load(folder / "tiles_96.npy", mmap_mode="r"),
        tiles_lo=np.load(folder / "tiles_32.npy", mmap_mode="r"),
        desc=desc,
        mean_lab=np.ascontiguousarray(mean_lab_from_descriptor(desc, grid)),
        manifest=manifest,
    )


def load_target(path: str | Path, rows: int, cols: int, cell_px: int) -> torch.Tensor:
    """Target image, centre-cropped to the grid's aspect ratio and resized to
    (3, rows*cell_px, cols*cell_px), float in [0, 1]."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    ratio = cols / rows
    if w / h > ratio:  # too wide: crop width
        new_w = round(h * ratio)
        box = ((w - new_w) // 2, 0, (w - new_w) // 2 + new_w, h)
    else:  # too tall: crop height
        new_h = round(w / ratio)
        box = (0, (h - new_h) // 2, w, (h - new_h) // 2 + new_h)
    img = img.crop(box).resize((cols * cell_px, rows * cell_px), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float().div_(255.0)


def save_image(image: torch.Tensor, path: str | Path) -> None:
    """(3, H, W) float in [0, 1] -> PNG."""
    arr = image.detach().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(arr).save(path)


def read_image(path: str | Path) -> torch.Tensor:
    return torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy()).permute(2, 0, 1).float() / 255.0
