"""Step 6: dream tracking split by brain. Which brains' episodes does the dream get wrong?

Run:  python -m eval.dream_per_brain --config configs/dream_v1_noaug.yaml      (after eval/dream.py wrote dreams.npz)
Same measurements as eval/dream_tracking.py (reader v4 on real and dream frames vs the true state, can-visible
check), but averaged per brain at frame 100, the frame the rankings score. Saves per_brain.csv next to dreams.npz.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from eval.dream_tracking import PARTS, can_missing, read_episodes
from models.reader import ReaderBundle


def per_brain_table(data: dict, reader: ReaderBundle, bright: int, frame: int = -1) -> pd.DataFrame:
    """One row per brain: episode count, can/fingertip error (cm) at `frame` for real, dream and frozen,
    and how many dreams lost the can for good (no can-bright pixel in any of the last 20 frames)."""
    states, brains = data["states"], data["brains"]
    est = {"real": read_episodes(reader, data["real"]), "dream": read_episodes(reader, data["dreamed"]),
           "frozen": np.repeat(states[:, :1], states.shape[1], axis=1)}
    gone = can_missing(data["dreamed"], bright)[:, -20:].all(1)
    rows = []
    for brain in np.unique(brains):
        m = brains == brain
        row = {"brain": brain, "episodes": int(m.sum())}
        for part, sl in PARTS.items():
            for src, e in est.items():
                err = np.linalg.norm(e[m, frame, sl] - states[m, frame, sl], axis=-1) * 100
                row[f"{part}_{src}_cm"] = round(float(err.mean()), 1)
        row["can_gone"] = int(gone[m].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    out = Path(cfg["out_dir"])
    data = dict(np.load(out / "dreams.npz"))
    table = per_brain_table(data, ReaderBundle.load(cfg["reader"]), cfg["can_bright"])
    print(f"{out.name}: errors at frame 100 in cm (real = reader floor, frozen = nothing moves); can_gone = dreams that lost the can")
    print(table.to_string(index=False))
    table.to_csv(out / "per_brain.csv", index=False)
    print(f"saved {out / 'per_brain.csv'}")


if __name__ == "__main__":
    main()
