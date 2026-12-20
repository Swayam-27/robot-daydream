"""Find the attached Kaggle datasets and give every one a plain folder of episode files.

Used by the notebooks:  from data.kaggle_inputs import find_datasets
Only /kaggle/input/datasets is searched: an attached notebook output can hold a copy of this repo, episodes.csv included.
Uploads are limited to 1,000 files, so two datasets travel packed: the pushing episodes (several archives, linked into one
folder here) and the zoomed views (bundles made by data/zoom_chunks.py, unpacked here).
"""
import os
from pathlib import Path

from data.zoom_chunks import unpack

EPISODES = {"main": 2000, "dagger": 1050, "push": 999}


def find_datasets(*names: str, root: str = "/kaggle/input/datasets", tmp: str = "/tmp") -> dict[str, str]:
    """Folders of the requested datasets: any of main, dagger, push, zoom (zoom adds zoom_main and zoom_dagger)."""
    uploads = [d for d in Path(root).glob("*/*") if d.is_dir()]
    kind = {d: next((k for k in ("dagger", "push", "zoom", "ranking") if k in d.name.lower()), "main") for d in uploads}
    found = {}
    for name in names:
        hits = [d for d in uploads if kind[d] == name and (name == "zoom" or any(d.rglob("episodes.csv")))]
        assert len(hits) == 1, f"attach exactly one '{name}' dataset (Add Input -> Your Datasets), found {[str(h) for h in hits]}"
        if name == "zoom":
            for part in ("main", "dagger"):
                found[f"zoom_{part}"] = f"{tmp}/zoom_{part}"
                unpack(hits[0], f"zoom_{part}", Path(tmp) / f"zoom_{part}", EPISODES[part])
        elif name == "push":
            folder = Path(tmp) / "dataset_push"; folder.mkdir(parents=True, exist_ok=True)
            for f in [*hits[0].rglob("ep_*.npz"), *hits[0].rglob("episodes.csv")]:
                if not (folder / f.name).exists():
                    os.symlink(f, folder / f.name)
            found[name] = str(folder)
        else:
            found[name] = str(next(hits[0].rglob("episodes.csv")).parent)
    for name, folder in found.items():
        n, expected = len(list(Path(folder).glob("ep_*.npz"))), EPISODES[name.removeprefix("zoom_")]
        print(f"{name}: {folder}, {n} episodes")
        assert n == expected, f"{name} should hold {expected} episodes"
    return found
