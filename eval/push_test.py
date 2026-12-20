"""Mid-push diagnosis: does the model know PUSHING? Start dreams from 4 REAL frames in the middle of a push.

Run:  python -m eval.push_test --checkpoint outputs/world_model_v1_noaug_long/best.pt --dreams outputs/dream_v1_noaug_zoom/dreams.npz
Starting mid-push removes the arm's drift: arm and can are in the right place. If the dreamed can then moves, the model
knows pushing and drift is the problem; if it stays still, pushing itself is not learned.
Windows: at most one 'push' (the can's biggest true move over the next frames) and one 'still' control per validation
episode. The can is read off the frames by reader v4, on the real frames too (the best score the reader allows).
share = dreamed can move along the true move / true move (1 = full push, 0 = the can never moved).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from envs.constants import FINGERTIP_XYZ, OBJECT_XYZ  # noqa: E402
from eval.dream_tracking import read_episodes  # noqa: E402
from models.reader import ReaderBundle  # noqa: E402
from models.world_model import WorldModel  # noqa: E402


def pick_windows(states: np.ndarray, horizon: int, push_cm: float, n: int) -> list[tuple[str, int, int]]:
    """(kind, episode, t): t = last real frame. Push: biggest can move >= push_cm. Still: can < 0.1 cm, arm moves most."""
    can, tip = states[:, :, OBJECT_XYZ], states[:, :, FINGERTIP_XYZ]
    moved = np.linalg.norm(can[:, horizon:] - can[:, :-horizon], axis=-1) * 100      # (N, T - horizon)
    arm = np.linalg.norm(tip[:, horizon:] - tip[:, :-horizon], axis=-1) * 100
    moved[:, :3], arm[:, :3] = 0, 0                                                   # 4 real frames are needed
    push = [("push", e, int(m.argmax())) for e, m in enumerate(moved) if m.max() >= push_cm][:n]
    arm[moved > 0.1] = 0
    still = [("still", e, int(a.argmax())) for e, a in enumerate(arm) if a.max() > 5][:n]
    return push + still


@torch.no_grad()
def dream_on(model: WorldModel, frames: np.ndarray, actions: np.ndarray, horizon: int) -> np.ndarray:
    """frames (B, 4 + horizon, 64, 64, C), actions (B, 3 + horizon, 7) -> same shape, the last `horizon` dreamed."""
    dev = next(model.parameters()).device
    x = torch.from_numpy(frames.transpose(0, 1, 4, 2, 3).copy()).to(dev)
    act = torch.from_numpy(actions.copy()).float().to(dev)
    x[:, 4:] = 0                                                                      # no peeking at the future
    for i in range(horizon):
        x[:, 4 + i] = model.sample(x[:, i:i + 4], act[:, i:i + 4])
    return x.cpu().numpy().transpose(0, 1, 3, 4, 2)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dreams", required=True, help="dreams.npz that holds the real frames, states and actions")
    p.add_argument("--reader", default="outputs/reader_v4/reader_best.pt")
    p.add_argument("--horizon", type=int, default=15)
    p.add_argument("--push-cm", type=float, default=3.0)
    p.add_argument("--n", type=int, default=24, help="windows of each kind")
    p.add_argument("--out", default="outputs/push_test")
    a = p.parse_args()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model = WorldModel(ck["config"]); model.load_state_dict(ck["model"]); model.eval()
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    d = np.load(a.dreams); states, actions, brains, real = d["states"], d["actions"], d["brains"], d["real"]
    if model.image_channels == 6:
        real = np.concatenate([real, d["real_zoom"]], axis=-1)
    wins = pick_windows(states, a.horizon, a.push_cm, a.n)
    h = a.horizon
    fr = np.stack([real[e, t - 3:t + h + 1] for _, e, t in wins])
    ac = np.stack([actions[e, t - 3:t + h] for _, e, t in wins])
    st = np.stack([states[e, t - 3:t + h + 1] for _, e, t in wins])
    torch.manual_seed(0)
    dr = dream_on(model, fr, ac, h)
    assert np.array_equal(dr[:, :4], fr[:, :4]), "the 4 start frames must be real"
    reader = ReaderBundle.load(a.reader)
    est = {"real": read_episodes(reader, fr[..., :3]), "dream": read_episodes(reader, dr[..., :3])}
    true = (st[:, -1] - st[:, 3])[:, OBJECT_XYZ]
    rows = []
    for i, (kind, e, t) in enumerate(wins):
        row = {"kind": kind, "episode": str(d["names"][e]), "brain": str(brains[e]), "t": t, "true_cm": np.linalg.norm(true[i]) * 100}
        for k, v in est.items():
            move = v[i, -1, OBJECT_XYZ] - v[i, 3, OBJECT_XYZ]
            row[f"{k}_moved_cm"] = np.linalg.norm(move) * 100
            row[f"{k}_along_cm"] = move @ true[i] / max(np.linalg.norm(true[i]), 1e-9) * 100
            row[f"{k}_tip_err_cm"] = np.linalg.norm(v[i, -1, FINGERTIP_XYZ] - st[i, -1, FINGERTIP_XYZ]) * 100
        row["can_gone"] = (dr[i, -1, ..., :3].min(-1) > 170).sum() == 0
        rows.append(row)
    table = pd.DataFrame(rows)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); name = ck["config"]["name"]
    table.to_csv(out / f"{name}.csv", index=False)
    print(f"\n{name}, step {ck['step']:,} | {h} dreamed frames after 4 real ones")
    for kind, g in table.groupby("kind"):
        print(f"  {kind:5s} n={len(g)} true can move {g.true_cm.mean():.1f} cm | read from real {g.real_moved_cm.mean():.1f}, dream {g.dream_moved_cm.mean():.1f}"
              f" | fingertip error real {g.real_tip_err_cm.mean():.1f}, dream {g.dream_tip_err_cm.mean():.1f} | can gone {g.can_gone.sum()}")
    g = table[table.kind == "push"]; rng = np.random.default_rng(0)
    for k in ("real", "dream"):
        x, y = g[f"{k}_along_cm"].to_numpy(), g.true_cm.to_numpy()
        b = [x[j].sum() / y[j].sum() for j in rng.integers(0, len(g), (2000, len(g)))]
        print(f"  push share read from {k:5s} {x.sum() / y.sum():.2f} (95% {np.percentile(b, 2.5):.2f} to {np.percentile(b, 97.5):.2f})")
    cols = [3, 3 + h // 3, 3 + 2 * h // 3, 3 + h]; views = model.image_channels // 3
    fig, ax = plt.subplots(6, len(cols) * 2 * views, figsize=(4 * len(cols) * views, 12))
    for r in range(6):
        for v in range(views):
            for s, src in enumerate((fr, dr)):
                for c, f in enumerate(cols):
                    q = ax[r, (2 * v + s) * len(cols) + c]
                    q.imshow(src[r, f, ..., 3 * v:3 * v + 3]); q.axis("off")
                    if r == 0: q.set_title(f"{'zoom ' if v else ''}{('real', 'dream')[s]} +{f - 3}")
    fig.tight_layout(); fig.savefig(out / f"{name}.png", dpi=60)


if __name__ == "__main__":
    main()
