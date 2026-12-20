"""Did the fix help the headline number? Before and after on the same brains, seeds and dream noise.

Run:  python -m eval.before_after      (after eval/headline.py for both: --out outputs/headline_before and --out outputs/headline_after)
Reads the two per_seed.csv files. The 95% range of the CHANGE resamples the seeds once and scores both dreams on that same
resample (paired), so luck with easy or hard start positions cancels out. Saves before_after.csv and before_after.png.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eval.headline import HELD_OUT, TYPES, spearman  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--before", default="outputs/headline_before"); p.add_argument("--after", default="outputs/headline_after")
    p.add_argument("--boot", type=int, default=2000)
    a = p.parse_args()
    runs = {k: pd.read_csv(Path(d) / "per_seed.csv") for k, d in (("before", a.before), ("after", a.after))}
    grid = {k: d.pivot(index="name", columns="seed", values="C_cm") for k, d in runs.items()}
    real = runs["before"].pivot(index="name", columns="seed", values="A_cm")
    assert np.array_equal(runs["before"][["name", "seed", "A_cm", "B_cm"]], runs["after"][["name", "seed", "A_cm", "B_cm"]]), "A and B must be the same"
    order = real.mean(1).sort_values().index; real = real.loc[order].to_numpy()
    c = {k: g.loc[order].to_numpy() for k, g in grid.items()}

    picks = np.random.default_rng(0).integers(0, real.shape[1], (a.boot, real.shape[1]))
    rho = {k: np.array([spearman(real[:, i].mean(1), v[:, i].mean(1)) for i in picks]) for k, v in c.items()}
    point = {k: spearman(real.mean(1), v.mean(1)) for k, v in c.items()}
    diff = rho["after"] - rho["before"]                                          # the same seeds in both: paired
    rows = [{"measure": "Spearman(A, C)", **{k: point[k] for k in c}, "change": point["after"] - point["before"],
             "low95": np.percentile(diff, 2.5), "high95": np.percentile(diff, 97.5)}]
    for name, f in {"mean gap |dream - real| (cm)": lambda v, r: np.abs(v.mean(1) - r.mean(1)).mean(), "best-to-worst spread (cm)": lambda v, r: np.ptp(v.mean(1))}.items():
        d = [f(c["after"][:, i], real[:, i]) - f(c["before"][:, i], real[:, i]) for i in picks]
        b, e = (f(c[k], real) for k in ("before", "after"))
        rows.append({"measure": name, "before": b, "after": e, "change": e - b, "low95": np.percentile(d, 2.5), "high95": np.percentile(d, 97.5)})
    for t in TYPES:
        b, e = ((runs[k]["type"] == t).sum() for k in ("before", "after")); rows.append({"measure": f"{t} (of {len(runs['after'])})", "before": b, "after": e, "change": e - b})
    table = pd.DataFrame(rows); out = Path(a.after); table.to_csv(out / "before_after.csv", index=False)
    print(table.round(3).to_string(index=False)); print(f"after is higher in {100 * (diff > 0).mean():.1f}% of the resamples")

    fig, ax = plt.subplots(1, 2, figsize=(11, 5.2), sharex=True, sharey=True)
    for x, k in zip(ax, c):
        for i, n in enumerate(order):
            held = n in HELD_OUT
            x.errorbar(real[i].mean(), c[k][i].mean(), yerr=c[k][i].std(ddof=1) / np.sqrt(real.shape[1]), fmt="o", ms=14, capsize=2, color="tab:blue", mfc="white" if held else "tab:blue")
            x.annotate(str(i + 1), (real[i].mean(), c[k][i].mean()), ha="center", va="center", fontsize=8, color="black" if held else "white")
        lo, hi = np.percentile(rho[k], [2.5, 97.5])
        x.plot((0, 30), (0, 30), "k--", lw=1, label="perfect dream"); x.grid(alpha=0.3)
        x.set(xlim=(0, 30), ylim=(0, 30), xlabel="REAL simulator: final can-goal distance (cm)", title=f"{k}: Spearman {point[k]:.2f} (95% {lo:.2f} to {hi:.2f})")
    ax[0].set_ylabel("DREAM: final can-goal distance (cm)")
    ax[1].plot([], [], "o", color="tab:blue", mfc="white", label="held out of all training data"); ax[1].legend(loc="upper left", fontsize=8)
    ax[0].text(0.03, 0.03, "real rank\n" + "\n".join(f"{i + 1}  {n}" for i, n in enumerate(order)), transform=ax[0].transAxes, fontsize=7.5, va="bottom", bbox={"fc": "white", "ec": "lightgray"})
    fig.tight_layout(); fig.savefig(out / "before_after.png", dpi=130)


if __name__ == "__main__":
    main()
