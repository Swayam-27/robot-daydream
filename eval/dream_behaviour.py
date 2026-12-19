"""Step 7: what does each brain DO inside its dreams, and where does its score come from?

Run:  python -m eval.dream_behaviour --config configs/ranking_c.yaml [--dir outputs/ranking_c]     (after eval/ranking_c.py)
Everything in the dream is read by reader v4; 'real' is ranking A's per-seed result. Distances in cm, means over the seeds.
  start      true can-goal distance when the brain takes over (if the can never moved, this would be the score)
  real/dream final can-goal distance in the simulator / in the dream (last 5 frames)
  closest    closest the dreamed fingertip gets to the can (table plane)
  can_moved  how far the dreamed can ends from its start, as read; only dreams where it is still visible
  gone       dreams with no can pixel in all of the last 5 scored frames: there the reader is guessing
  score_seen / score_gone   dream score split by that
  seed_corr  over the seeds: real CHANGE of the can-goal distance vs dreamed change
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from envs.constants import FINGERTIP_XYZ, GOAL_XYZ, OBJECT_XYZ  # noqa: E402
from eval.dream_tracking import can_missing  # noqa: E402

K = 3   # frame at which the brain takes over (after the 3 warm-up steps)


def xy(a: np.ndarray, part: slice) -> np.ndarray:
    return a[..., part][..., :2] * 100                                       # cm, table plane


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True); p.add_argument("--dir")
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config)); d = Path(args.dir or cfg["out_dir"]); n_last = cfg["score_last"]
    real = pd.read_csv(Path(cfg["scores_dir"]) / "real_scores_per_seed.csv")
    order = pd.read_csv(Path(cfg["scores_dir"]) / "real_scores.csv")["name"]
    names = [n for n in order if (d / f"{n}.npz").exists()]
    rows, curves, grids = [], {}, {}
    for n in names:
        z = np.load(d / f"{n}.npz"); frames, seen, start = z["frames"], z["seen"], z["start_states"]
        dist = np.linalg.norm(xy(seen, OBJECT_XYZ) - xy(seen, GOAL_XYZ), axis=-1)
        s0 = np.linalg.norm(xy(start, OBJECT_XYZ) - xy(start, GOAL_XYZ), axis=-1)
        assert np.abs(dist[:, K] - s0).mean() < 4, "the reader should be about right on the real start frames"
        score = dist[:, -n_last:].mean(1)
        missing = can_missing(frames, cfg["can_bright"]); gone = missing[:, -n_last:].all(1)
        r = real[real.name == n].set_index("seed").loc[z["seeds"], "final_distance_m"].to_numpy() * 100
        tip_can = np.linalg.norm(xy(seen, FINGERTIP_XYZ) - xy(seen, OBJECT_XYZ), axis=-1)[:, K:]
        moved = np.linalg.norm(xy(seen, OBJECT_XYZ)[:, -n_last:].mean(1) - xy(seen, OBJECT_XYZ)[:, K], axis=-1)
        rows.append({"brain": n, "start": s0.mean(), "real": r.mean(), "dream": score.mean(), "closest": tip_can.min(1).mean(),
                     "can_moved": moved[~gone].mean(), "gone": int(gone.sum()), "score_seen": score[~gone].mean(),
                     "start_seen": s0[~gone].mean(), "score_gone": score[gone].mean() if gone.any() else np.nan,
                     "start_gone": s0[gone].mean() if gone.any() else np.nan,
                     "better": int((score < s0 - 3).sum()), "worse": int((score > s0 + 3).sum()),
                     "seed_corr": np.corrcoef(r - s0, score - s0)[0, 1]})
        curves[n] = (dist[:, K:].mean(0), missing[:, K:].mean(0) * 100); grids[n] = frames[:2]
    table = pd.DataFrame(rows); table.to_csv(d / "behaviour.csv", index=False)
    print(table.round(1).to_string(index=False))
    print(f"(better / worse = dreams that end more than 3 cm nearer to / further from the goal than the start, of {len(score)})")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for i, (n, (c, m)) in enumerate(curves.items()):
        for a, y in zip(ax, (c, m)):
            a.plot(np.arange(K, K + len(y)), y, color=plt.cm.viridis(i / max(len(curves), 2)), label=f"{i + 1}. {n}" if len(curves) == 10 else n)
    ax[0].axhline(table.start[0], color="k", ls="--", lw=1, label="can never moved")
    ax[0].set(title="can-goal distance in the dream (cm, read by the reader)", xlabel="frame")
    ax[1].set(title="dreams with no can pixel (%)", xlabel="frame"); ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(d / "behaviour.png", dpi=110); plt.close(fig)
    t = [3, 15, 25, 40, 60, 80, 100]
    fig, ax = plt.subplots(len(names), 2 * len(t), figsize=(2 * len(t) * 1.1, len(names) * 1.2), squeeze=False)
    for i, n in enumerate(names):
        for j in range(2):
            for c, f in enumerate(t):
                a = ax[i, j * len(t) + c]; a.imshow(grids[n][j, f]); a.set_xticks([]); a.set_yticks([])
                if i == 0: a.set_title(f"s{j} f{f}", fontsize=7)
        ax[i, 0].set_ylabel(n, fontsize=6)
    fig.tight_layout(pad=0.3); fig.savefig(d / "behaviour_frames.png", dpi=90)


if __name__ == "__main__":
    main()
