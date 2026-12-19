"""Step 8: the headline experiment. Does the dream rank the brains like the real simulator does?

Run:  python -m eval.headline --config configs/ranking_c.yaml      (after eval/rescore_ab.py; ranking C from eval/ranking_c.py)
A = real simulator, true state | B = real simulator, reader's eyes | C = dream, reader's eyes. Same warm start, same 97 policy
steps, same score (mean can-goal distance over the last 5 frames), so A -> B is the reader's cost and B -> C the dream's cost.
Saves outputs/step8/{headline.csv, per_seed.csv, correlations.csv, failures.csv, headline.png, failures.png, *.gif}.
Every failure type is decided by fixed rules on the (brain, seed) pair, comparing the dream with the same brain and eyes in reality (B):
  can lost       no can pixel in any of the last 5 dream frames (the score is the reader's guess)
  push too weak  reality brings the can > 3 cm closer, the dream less than half of that
  pushed away    the dream ends > 3 cm further from the goal than it started, reality does not
  roughly right  none of these
"""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from envs.constants import SUCCESS_DISTANCE, WARMUP_STEPS  # noqa: E402
from eval.dream_tracking import can_missing  # noqa: E402
from eval.ranking_c import dream_distance  # noqa: E402
from eval.rescore_ab import last_distance  # noqa: E402

HELD_OUT = ("sac_400k", "sac_960k_n0.8")      # never in any recorded data (DECISIONS 2026-11-06)
TYPES = ["can lost", "push too weak", "pushed away", "roughly right"]
CM = 3.0


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Rank correlation (ties share their mean rank)."""
    return float(np.corrcoef(pd.Series(x).rank(), pd.Series(y).rank())[0, 1])


def failure_type(start: np.ndarray, b: np.ndarray, c: np.ndarray, lost: np.ndarray) -> np.ndarray:
    """One type per seed; all distances in cm. Order matters: a lost can makes the other numbers guesses."""
    gain_b, gain_c = start - b, start - c
    return np.select([lost, (gain_b > CM) & (gain_c < gain_b / 2), (gain_c < -CM) & (gain_b >= -CM)], TYPES[:3], TYPES[3])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True); p.add_argument("--dreams", default="outputs/ranking_c_kaggle/ranking_c")
    p.add_argument("--out", default="outputs/step8"); p.add_argument("--boot", type=int, default=2000)
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config)); n_last, out, dreams = cfg["score_last"], Path(args.out), Path(args.dreams)
    names = [c["name"] for c in yaml.safe_load(open(cfg["pool_config"]))["pool"]]
    score, kinds, rows = {k: {} for k in "ABC"}, {}, []
    for n in names:
        r, c = np.load(out / f"{n}.npz"), np.load(dreams / f"{n}.npz")
        assert np.array_equal(r["seeds"], c["seeds"]), "A/B and C must use the same seeds"
        start = np.linalg.norm((r["states_a"][:, WARMUP_STEPS, 17:19] - r["states_a"][:, WARMUP_STEPS, 20:22]), axis=1) * 100
        score["A"][n], score["B"][n] = (last_distance(r[k], n_last) * 100 for k in ("states_a", "states_b"))
        score["C"][n] = dream_distance(c["seen"], n_last) * 100
        kinds[n] = failure_type(start, score["B"][n], score["C"][n], can_missing(c["frames"][:, -n_last:], cfg["can_bright"]).all(1))
        rows += [{"name": n, "seed": s, "start_cm": st, "A_cm": a, "B_cm": b, "C_cm": d, "type": k}
                 for s, st, a, b, d, k in zip(r["seeds"], start, *(score[x][n] for x in "ABC"), kinds[n])]
    pd.DataFrame(rows).to_csv(out / "per_seed.csv", index=False)
    m = {k: np.stack([score[k][n] for n in names]) for k in "ABC"}                     # (10 brains, 50 seeds)
    mean = {k: v.mean(1) for k, v in m.items()}
    table = pd.DataFrame({"name": names, "held_out": [n in HELD_OUT for n in names], **{f"{k}_cm": mean[k] for k in "ABC"},
                          **{f"rank_{k}": pd.Series(mean[k]).rank() for k in "ABC"},
                          **{f"success_{k}": (m[k] < SUCCESS_DISTANCE * 100).mean(1) for k in "ABC"},
                          "gap_A_to_C_cm": mean["C"] - mean["A"]})
    table.to_csv(out / "headline.csv", index=False); print(table.round(2).to_string(index=False))

    rng = np.random.default_rng(0); picks = rng.integers(0, m["A"].shape[1], (args.boot, m["A"].shape[1]))   # resample the SEEDS
    cor = []
    for x, y in ("AC", "AB", "BC"):
        boot = [spearman(m[x][:, i].mean(1), m[y][:, i].mean(1)) for i in picks]
        cor.append({"pair": f"{x}-{y}", "spearman": spearman(mean[x], mean[y]), "low95": np.percentile(boot, 2.5), "high95": np.percentile(boot, 97.5)})
    cor = pd.DataFrame(cor); cor.to_csv(out / "correlations.csv", index=False); print(cor.round(3).to_string(index=False))
    for k in "ABC":
        print(f"{k}: best-to-worst spread {np.ptp(mean[k]):.1f} cm | mean {mean[k].mean():.1f} cm | success {(m[k] < SUCCESS_DISTANCE * 100).mean() * 100:.0f}%")
    fails = pd.DataFrame({n: pd.Series(kinds[n]).value_counts() for n in names}).reindex(TYPES).fillna(0).astype(int).T
    fails.to_csv(out / "failures.csv"); print(fails.to_string()); print("all brains:", fails.sum().to_dict())

    ac = cor.iloc[0]; fig, ax = plt.subplots(figsize=(7, 6)); lim = (0, 32)
    for i, n in enumerate(names):
        se = [m[k][i].std(ddof=1) / np.sqrt(m[k].shape[1]) for k in "AC"]
        ax.errorbar(mean["A"][i], mean["C"][i], xerr=se[0], yerr=se[1], fmt="o", color="tab:blue", ms=13, capsize=2,
                    mfc="white" if n in HELD_OUT else "tab:blue")
        rank = int(table["rank_A"][i])                                                           # number = real rank
        ax.annotate(str(rank), (mean["A"][i], mean["C"][i]), ha="center", va="center", fontsize=8, color="black" if n in HELD_OUT else "white")
    listing = "\n".join(f"{r + 1}  {names[k]}" for r, k in enumerate(np.argsort(mean["A"])))
    ax.text(0.03, 0.04, "real rank\n" + listing, transform=ax.transAxes, fontsize=8, va="bottom", bbox={"fc": "white", "ec": "lightgray"})
    ax.plot(lim, lim, "k--", lw=1, label="perfect dream"); ax.axhline(start.mean(), color="gray", ls=":", label="can never moved")
    ax.set(xlim=lim, ylim=lim, xlabel="REAL simulator: final can-goal distance (cm)", ylabel="DREAM: final can-goal distance (cm)",
           title=f"10 robot brains, 50 start positions: Spearman {ac.spearman:.2f} (95% {ac.low95:.2f} to {ac.high95:.2f})")
    ax.plot([], [], "o", color="tab:blue", mfc="white", label="held out of all training data"); ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "headline.png", dpi=130); plt.close(fig)

    t = [3, 20, 40, 60, 80, 100]; fig, ax = plt.subplots(6, len(t), figsize=(9, 9.5))          # one example per type: real above, dream below
    for j, kind in enumerate(TYPES[:3]):
        order = sorted(fails.index, key=lambda n: -fails.loc[n, kind])
        n, s = next((n, s) for n in order for s in range(10) if kinds[n][s] == kind)           # first match, no hand-picking
        for q, fr in enumerate((np.load(out / f"{n}.npz")["frames_b"][s], np.load(dreams / f"{n}.npz")["frames"][s])):
            for c, f in enumerate(t):
                a = ax[2 * j + q, c]; a.imshow(fr[f]); a.set_xticks([]); a.set_yticks([])
                if j + q == 0: a.set_title(f"frame {f}", fontsize=8)
            ax[2 * j + q, 0].set_ylabel(f"{kind}\n{n}\n{('real', 'dream')[q]}", fontsize=7)
    fig.tight_layout(); fig.savefig(out / "failures.png", dpi=110); plt.close(fig)
    for n in ("sac_960k", "sac_260k", "sac_960k_n1.0", "random"):                              # real | dream, same start and eyes
        fr = np.concatenate([np.load(out / f"{n}.npz")["frames_b"][0], np.zeros((101, 64, 4, 3), np.uint8), np.load(dreams / f"{n}.npz")["frames"][0]], axis=2)
        imageio.mimsave(out / f"real_vs_dream_{n}.gif", [np.kron(f, np.ones((4, 4, 1), np.uint8)) for f in fr], duration=0.05, loop=0)


if __name__ == "__main__":
    main()
