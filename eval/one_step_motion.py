"""One-step diagnosis: given REAL context frames, how much of the true movement does the model draw in ONE step?

Run:  python -m eval.one_step_motion --checkpoint outputs/world_model_v1_noaug/best.pt --dreams outputs/dream_v1_noaug_zoom/dreams.npz
1 = all of the true pixel change is drawn, 0 = the model copies the last frame. If this is low, a dream freezes
because the model never moves things; if it is high but dreams still go wrong, the errors build up over many steps.
Uses the real frames stored in dreams.npz (a two-view model needs a two-view file). About 1 minute on the laptop CPU.
"""
import argparse

import numpy as np
import torch

from models.world_model import WorldModel

MOVED = 10   # a pixel moves if any channel changes by more than this (as in training's moving-pixel error)


def motion_share(pred: np.ndarray, last: np.ndarray, true: np.ndarray) -> tuple[float, float, float]:
    """Share of the true change that is drawn (projection on moving pixels), moving-pixel error, copy-last error."""
    dp, dt = pred - last, true - last
    mv = np.abs(dt).max(-1) > MOVED
    dp, dt = dp[mv], dt[mv]
    return (dp * dt).sum() / (dt**2).sum(), np.abs(dp - dt).mean(), np.abs(dt).mean()


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dreams", required=True)
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--frames", type=int, nargs="+", default=[0, 5, 12, 30, 60])
    args = parser.parse_args()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = WorldModel(ck["config"])
    model.load_state_dict(ck["model"]); model.eval()
    data = np.load(args.dreams)
    frames, actions = data["real"][:args.episodes], data["actions"][:args.episodes]
    if model.image_channels == 6:
        frames = np.concatenate([frames, data["real_zoom"][:args.episodes]], axis=-1)
    # sanity check: the perfect answer scores 1, copying the last frame scores 0
    last, true = frames[:, 5].astype(float), frames[:, 6].astype(float)
    assert np.isclose(motion_share(true, last, true)[0], 1) and motion_share(last, last, true)[0] == 0
    torch.manual_seed(0)
    print(f"{args.checkpoint}, step {ck['step']:,}, {len(frames)} episodes")
    for t in args.frames:
        idx = np.arange(t - 3, t + 1)                                     # 4 context frames, padded as in training
        ctx, act = frames[:, np.maximum(idx, 0)], actions[:, np.maximum(idx, 0)].copy()
        act[:, idx < 0] = 0
        pred = model.sample(torch.from_numpy(ctx.transpose(0, 1, 4, 2, 3).copy()), torch.from_numpy(act).float())
        pred = pred.numpy().transpose(0, 2, 3, 1).astype(float)
        last, true = frames[:, t].astype(float), frames[:, t + 1].astype(float)
        for v, view in enumerate(("recorded", "zoom")[:model.image_channels // 3]):
            s = slice(3 * v, 3 * v + 3)
            share, err, copy = motion_share(pred[..., s], last[..., s], true[..., s])
            print(f"  t={t:3d} {view:8s} true change drawn {share:.2f} | moving-pixel error {err:.1f} (copy-last {copy:.1f})")


if __name__ == "__main__":
    main()
