"""Pack zoomed views into ~9 MB bundles for a browser upload to Kaggle, and unpack them there.

Kaggle's web form takes at most 1,000 files per dataset and unzips .zip uploads in its own way, so the 3,050 zoom
files (data/render_zoom.py) travel as a few dozen .npz bundles instead: each holds whole episodes, one array per
episode named after its file (e.g. 'ep_00042' = frames_zoom of ep_00042.npz). Unpacking writes the per-episode files
back, exactly as on the laptop, so the data loader does not change.

Laptop:  python -m data.zoom_chunks pack --src outputs/zoom/dataset --name zoom_main --out outputs/zoom_upload
Kaggle:  python -m data.zoom_chunks unpack --src /kaggle/input/... --name zoom_main --dst /tmp/zoom_main
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np


def pack(src: Path, name: str, out: Path, max_mb: float) -> None:
    """Bundle src/ep_*.npz into out/<name>_NN.npz files of at most ~max_mb each (compressed)."""
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("ep_*.npz"))
    chunks, cur, size = [], [], 0
    for f in files:
        s = f.stat().st_size
        if cur and size + s > max_mb * 1e6 * 0.97:
            chunks.append(cur); cur, size = [], 0
        cur.append(f); size += s
    chunks.append(cur)
    for i, group in enumerate(chunks):
        arrays = {f.stem: np.load(f)["frames_zoom"] for f in group}
        np.savez_compressed(out / f"{name}_{i:02d}.npz", **arrays)
    sizes = [os.path.getsize(out / f"{name}_{i:02d}.npz") / 1e6 for i in range(len(chunks))]
    print(f"{name}: {len(files)} episodes -> {len(chunks)} bundles, largest {max(sizes):.1f} MB, total {sum(sizes):.0f} MB")
    assert max(sizes) < max_mb, "a bundle is too big for the upload tool; lower --max-mb"


def unpack(src: str, name: str, dst: Path, expect: int | None) -> None:
    """Find every <name>_NN.npz under src (any depth) and write dst/ep_XXXXX.npz with `frames_zoom`."""
    dst.mkdir(parents=True, exist_ok=True)
    bundles = sorted(glob.glob(f"{src}/**/{name}_[0-9][0-9].npz", recursive=True))
    n = 0
    for b in bundles:
        with np.load(b) as z:
            for key in z.files:
                np.savez(dst / f"{key}.npz", frames_zoom=z[key]); n += 1
    print(f"{name}: {len(bundles)} bundles -> {n} episodes in {dst}")
    assert n == len(list(dst.glob("ep_*.npz"))), "duplicate episode names across bundles"
    assert expect is None or n == expect, f"expected {expect} episodes, found {n}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["pack", "unpack"])
    parser.add_argument("--src", required=True)
    parser.add_argument("--name", required=True, help="bundle prefix, e.g. zoom_main")
    parser.add_argument("--out", default="outputs/zoom_upload", help="pack: where the bundles go")
    parser.add_argument("--dst", help="unpack: folder for the per-episode files")
    parser.add_argument("--max-mb", type=float, default=9.4, help="pack: largest bundle (the upload tool takes ~10 MB)")
    parser.add_argument("--expect", type=int, help="unpack: number of episodes there must be")
    a = parser.parse_args()
    if a.mode == "pack":
        pack(Path(a.src), a.name, Path(a.out), a.max_mb)
    else:
        unpack(a.src, a.name, Path(a.dst), a.expect)


if __name__ == "__main__":
    main()
