"""Step 6: one figure comparing dream settings over 100 frames (the drift chart).

Run:  python -m eval.compare_dreams      (after eval/dream_tracking.py has run for each setting)
Reads drift.csv, tracking.csv and can_missing.csv that each dream folder already holds; settings without
results yet are skipped. Four panels: PSNR, fingertip error, can error, share of dreams that lost the can.
Grey lines are the yardsticks: 'frozen' (nothing moves) and the reader on REAL frames (the floor).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SETTINGS = {  # folder -> label (same 100 validation episodes, same seed)
    "dream_v1": "v1 (augmentation), 3 h",
    "dream_v1_aug03": "v1, dream-time aug 0.3",
    "dream_v1_noaug": "no augmentation, 3 h",
    "dream_v1_noaug_long": "no augmentation, 12 h",
    "dream_v1_noaug_contact": "no augmentation, pushing 3x, 3 h",
    "dream_v1_noaug_push": "no augmentation, +999 pushing episodes, 3 h",
    "dream_v1_noaug_zoom": "no augmentation, two views (zoom), 3 h",
    "dream_v1_rollout": "12 h + fine-tuned on its own dreams, 4 h",
    "dream_v1_rollout_lr1e5": "the same with lr 1e-5",
}
OUT = Path("outputs/dream_compare.png")


def load(folder: Path) -> dict[str, pd.DataFrame] | None:
    """The three CSVs of one setting, or None if any is missing."""
    files = {n: folder / f"{n}.csv" for n in ("drift", "tracking", "can_missing")}
    return {n: pd.read_csv(f) for n, f in files.items()} if all(f.exists() for f in files.values()) else None


def main() -> None:
    runs = {label: d for name, label in SETTINGS.items() if (d := load(Path("outputs") / name)) is not None}
    assert runs, "no dream folder has drift.csv, tracking.csv and can_missing.csv yet"
    first = next(iter(runs.values()))
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.2))
    for label, d in runs.items():
        ax[0].plot(d["drift"].frame, d["drift"].dream_psnr, label=label)
        for i, part in ((1, "fingertip"), (2, "can")):
            t = d["tracking"]
            t = t[(t.part == part) & (t.frames_from == "dream")]
            ax[i].plot(t.frame, t.mean_cm, label=label)
        ax[3].plot(d["can_missing"].frame, d["can_missing"].dream_missing * 100, label=label)
    ax[0].plot(first["drift"].frame, first["drift"].frozen_psnr, "k--", lw=1, label="frozen")
    for i, part in ((1, "fingertip"), (2, "can")):
        t = first["tracking"]
        for src, style in (("frozen", "k--"), ("real", "k:")):
            r = t[(t.part == part) & (t.frames_from == src)]
            ax[i].plot(r.frame, r.mean_cm, style, lw=1, label="frozen" if src == "frozen" else "reader on real frames")
    ax[3].plot(first["can_missing"].frame, first["can_missing"].real_missing * 100, "k:", lw=1, label="real frames")
    titles = ["PSNR vs real frame (dB, higher = closer)", "fingertip error (cm)", "can error (cm)",
              "dreams with no can pixel (%)"]
    for a, title in zip(ax, titles):
        a.set(title=title, xlabel="frame"); a.grid(alpha=0.3)
    ax[1].legend(fontsize=8)
    fig.suptitle(f"Dream drift, {len(runs)} settings, 100 validation episodes each, recorded actions replayed")
    fig.tight_layout(); fig.savefig(OUT, dpi=110)
    print(f"settings: {', '.join(runs)}\nsaved {OUT}")


if __name__ == "__main__":
    main()
