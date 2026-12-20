"""Everything ranking C needs on Kaggle, as a few files under 10 MB (browser upload limit).

Pack (laptop):   python -m data.ranking_c_kit pack --config configs/eval/ranking_c.yaml --out outputs/ranking_c_kit
Unpack (Kaggle): python -m data.ranking_c_kit unpack --src /kaggle/input --root .      (puts every file at its usual repo path)
Inside: 50 x 4 real start frames rendered on the laptop (Kaggle's renderer differs), the pool's SAC checkpoints, reader v4,
and the world model's weights without the optimiser state. Packed as one tar cut into .npy pieces: Kaggle would unzip .zip files.
"""
import argparse
import io
import tarfile
from pathlib import Path

import numpy as np
import yaml

PIECE = 9_000_000   # bytes per file
NAME = "ranking_c_kit"


def pack(cfg: dict, out: Path) -> None:
    import torch

    from envs.constants import EVAL_SEEDS
    from eval.ranking_c import start_frames
    pool = yaml.safe_load(open(cfg["pool_config"]))
    ck = torch.load(cfg["checkpoint"], map_location="cpu", weights_only=False)
    weights, starts = io.BytesIO(), io.BytesIO()
    torch.save({k: ck[k] for k in ("model", "config", "step")}, weights)
    frames, states = start_frames(EVAL_SEEDS)
    np.savez_compressed(starts, frames=frames, states=states, seeds=np.array(EVAL_SEEDS))
    files = {cfg["checkpoint"]: weights.getvalue(), cfg["start_frames"]: starts.getvalue(),
             cfg["reader"]: Path(cfg["reader"]).read_bytes()}
    for c in {c["ckpt"] for c in pool["pool"] if "ckpt" in c}:
        path = f"{pool['run']}/{c}.zip"
        files[path] = Path(path).read_bytes()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(name); info.size = len(data)
            tar.addfile(info, io.BytesIO(data)); print(f"  {name}  {len(data) / 1e6:.1f} MB")
    raw = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    out.mkdir(parents=True, exist_ok=True)
    n = -(-len(raw) // PIECE)
    for i in range(n):
        np.save(out / f"{NAME}_{i:02d}_of_{n:02d}.npy", raw[i * PIECE:(i + 1) * PIECE])
    print(f"{len(files)} files, {len(raw) / 1e6:.1f} MB -> {n} pieces in {out}")


def unpack(src: Path, root: Path) -> None:
    pieces = sorted(src.rglob(f"{NAME}_*_of_*.npy"), key=lambda p: p.name)
    assert pieces and len(pieces) == int(pieces[0].stem[-2:]), f"missing or doubled pieces: {[p.name for p in pieces]}"
    raw = np.concatenate([np.load(p) for p in pieces]).tobytes()
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        for m in tar.getmembers():
            path = root / m.name; path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(tar.extractfile(m).read()); print(f"  {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["pack", "unpack"])
    p.add_argument("--config", default="configs/eval/ranking_c.yaml")
    p.add_argument("--out", default="outputs/ranking_c_kit")
    p.add_argument("--src", default="/kaggle/input")
    p.add_argument("--root", default=".")
    a = p.parse_args()
    if a.mode == "pack":
        pack(yaml.safe_load(open(a.config)), Path(a.out))
    else:
        unpack(Path(a.src), Path(a.root))
