"""Zoom-camera check (Step 6): with a closer camera, is the can's push easier to see?

Replays recorded VALIDATION episodes from their seed (replay is exact, see data/playback.py) and renders every frame
again with each zoomed view from the config. Measures, per view:
  - how far a pushed can moves in the picture per frame and across the world model's 4-frame memory
    (exact camera geometry, envs/camera.py, checked here against the can's bright pixels),
  - the can's size in pixels, and how often the can and the goal are in the picture.
Saves one GIF per episode: recorded 64x64 view | each zoomed view.

Run: python -m data.zoom_check --config configs/zoom_check.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pandas as pd
import yaml

from envs.camera import project
from envs.constants import CAMERA_CONFIG, CONTEXT_FRAMES, FINGERTIP_XYZ, GOAL_XYZ, OBJECT_XYZ
from envs.pusher import PusherEnv

BRIGHT = 170  # a pixel above this in R, G and B is the can (or a light part of the fingertip)


def view_aim(v: dict, states: np.ndarray) -> tuple[tuple, float]:
    """(look-at point, distance) of a view for one episode; the height is the table surface (the can's start z)."""
    can0, goal = states[0, OBJECT_XYZ], states[0, GOAL_XYZ]
    xy = (can0[:2] + goal[:2]) / 2 if v["aim"] == "can_goal_midpoint" else v["aim"]
    return (float(xy[0]), float(xy[1]), float(can0[2])), float(v["distance"])


def render_episode(env: PusherEnv, ep: dict, seed: int, aim: tuple, distance: float) -> tuple[np.ndarray, float]:
    """Replay the episode's actions from its seed with the camera aimed as given; return (frames, max state diff)."""
    states = [env.reset(seed)]
    env.aim_camera(aim, distance)
    frames = [env.frame()]
    for a in ep["actions"]:
        s, _, _ = env.step(a)
        states.append(s)
        frames.append(env.frame())
    return np.array(frames), float(np.abs(np.array(states) - ep["states"]).max())


def measure(frames: np.ndarray, states: np.ndarray, aim: tuple, distance: float) -> dict:
    """Pushed-can pixels per frame (geometry), can size, visibility, and the geometry-vs-pixels check."""
    ang = (CAMERA_CONFIG["azimuth"], CAMERA_CONFIG["elevation"])
    can, tip = states[:, OBJECT_XYZ], states[:, FINGERTIP_XYZ]
    p = project(can, aim, distance, *ang)
    moving = np.linalg.norm(np.diff(can[:, :2], axis=0), axis=1) > 0.001
    bright = (frames > BRIGHT).all(-1)
    offsets = []  # bright-pixel centre minus projected can centre, when the fingertip is far from the can
    for t in range(len(frames)):
        ys, xs = np.nonzero(bright[t])
        if len(xs) and np.linalg.norm(tip[t, :2] - can[t, :2]) > 0.08:
            offsets.append([xs.mean() - p[t, 0], ys.mean() - p[t, 1]])
    f = frames.astype(int)
    red = ((f[..., 0] > 150) & (f[..., 1] < 80) & (f[..., 2] < 80)).any((1, 2))
    return dict(px_steps=np.linalg.norm(np.diff(p, axis=0), axis=1)[moving], can_px=bright.sum((1, 2)),
                can_seen=bright.any((1, 2)), goal_seen=red, offsets=np.array(offsets).reshape(-1, 2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    cfg = yaml.safe_load(open(parser.parse_args().config))
    data, out = Path(cfg["data_dir"]), Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(data / "episodes.csv")
    picks = pd.concat([index[(index.split == "val") & (index.brain == b)].head(cfg["episodes_per_brain"])
                       for b in cfg["brains"]])
    views = {"recorded 64x64": None, **cfg["views"]}
    results = {name: [] for name in views}

    env = PusherEnv()
    worst = 0.0
    for _, row in picks.iterrows():
        ep = dict(np.load(data / row["file"]))
        panels = []
        for name, v in views.items():
            if v is None:  # the recorded frames, measured the same way as the baseline
                frames, aim, dist = ep["frames"], tuple(CAMERA_CONFIG["lookat"]), CAMERA_CONFIG["distance"]
            else:
                aim, dist = view_aim(v, ep["states"])
                frames, diff = render_episode(env, ep, int(row["seed"]), aim, dist)
                worst = max(worst, diff)
            panels.append(frames)
            results[name].append(measure(frames, ep["states"], aim, dist))
        sep = np.zeros((len(panels[0]), 64, 2, 3), np.uint8)
        gif = np.concatenate([x for p in panels for x in (p, sep)][:-1], axis=2)
        imageio.mimsave(out / f"{Path(row['file']).stem}_{row['brain']}.gif",
                        [np.kron(g, np.ones((3, 3, 1), np.uint8)) for g in gif], duration=0.08, loop=0)
    env.close()
    print(f"{len(picks)} validation episodes replayed; worst state difference vs the recording {worst:.1e} "
          f"({'exact' if worst < 1e-5 else 'NOT exact'})")

    print(f"{'view':16s} {'pushed can px/frame':>19s} {'px over 4 frames':>16s} {'can pixels':>10s}"
          f" {'can seen':>8s} {'goal seen':>9s} {'geometry check: offset, spread (px)':>36s}")
    rows = []
    for name, rs in results.items():
        steps = np.concatenate([r["px_steps"] for r in rs])
        off = np.concatenate([r["offsets"] for r in rs])
        spread = float(np.sqrt(((off - off.mean(0)) ** 2).sum(1).mean()))
        row = dict(view=name, px_per_frame=float(np.median(steps)),
                   px_over_memory=float(np.median(steps)) * CONTEXT_FRAMES,
                   can_pixels=float(np.median(np.concatenate([r["can_px"] for r in rs]))),
                   can_seen=float(np.concatenate([r["can_seen"] for r in rs]).mean()),
                   goal_seen=float(np.concatenate([r["goal_seen"] for r in rs]).mean()),
                   offset_x=float(off.mean(0)[0]), offset_y=float(off.mean(0)[1]), spread=spread)
        rows.append(row)
        print(f"{name:16s} {row['px_per_frame']:19.2f} {row['px_over_memory']:16.2f} {row['can_pixels']:10.0f}"
              f" {row['can_seen']:8.0%} {row['goal_seen']:9.0%}"
              f"   ({row['offset_x']:+.1f}, {row['offset_y']:+.1f}), {spread:.1f}")
    pd.DataFrame(rows).to_csv(out / "zoom_summary.csv", index=False)
    print(f"saved {out / 'zoom_summary.csv'} and {len(picks)} GIFs in {out} (left: recorded view, then each zoomed view)")


if __name__ == "__main__":
    main()
