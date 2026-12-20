"""Re-render recorded episodes with the fixed zoomed camera (laptop only: all MuJoCo rendering happens here).

For every episode: reset the simulator to its seed, aim the camera, replay the saved actions, and save the zoomed
frames as <out>/<same file name> with one array, `frames_zoom` (101, 64, 64, 3) uint8. The replay must reproduce the
recorded states (checked on every episode). Files already done are skipped, so the job can be stopped and restarted.

Run: python -m data.render_zoom --config configs/data/render_zoom.yaml [--limit N]
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from envs.constants import OBJECT_XYZ
from envs.pusher import PusherEnv


def render_zoom(env: PusherEnv, ep: dict, seed: int, aim_xy, distance: float) -> tuple[np.ndarray, float]:
    """Zoomed frames of one episode and the largest state difference from the recording."""
    s0 = env.reset(seed)
    env.aim_camera((float(aim_xy[0]), float(aim_xy[1]), float(s0[OBJECT_XYZ][2])), distance)  # aim at the table surface
    states, frames = [s0], [env.frame()]
    for a in ep["actions"]:
        s, _, _ = env.step(a)
        states.append(s)
        frames.append(env.frame())
    return np.array(frames, dtype=np.uint8), float(np.abs(np.array(states) - ep["states"]).max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, default=None, help="only the first N episodes per folder (a quick test)")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    view = cfg["zoom_view"]
    env = PusherEnv()
    for src, dst in cfg["datasets"].items():
        src, dst = Path(src), Path(dst)
        dst.mkdir(parents=True, exist_ok=True)
        index = pd.read_csv(src / "episodes.csv")
        shutil.copy(src / "episodes.csv", dst / "episodes.csv")  # same split and brains as the original
        todo = index if args.limit is None else index.head(args.limit)
        start, done, worst = time.time(), 0, 0.0
        for i, row in enumerate(todo.itertuples()):
            out = dst / row.file
            if out.exists():
                continue
            ep = dict(np.load(src / row.file))
            frames, diff = render_zoom(env, ep, int(row.seed), view["aim"], view["distance"])
            assert diff < cfg["max_state_diff"], f"{row.file}: replay drifted {diff:.1e} from the recording"
            assert frames.shape == ep["frames"].shape, frames.shape
            np.savez_compressed(out, frames_zoom=frames)
            done, worst = done + 1, max(worst, diff)
            if done % 100 == 0:
                rate = (time.time() - start) / done
                print(f"  {src.name}: {i + 1}/{len(todo)} | {rate:.2f} s per episode | "
                      f"~{rate * (len(todo) - i - 1) / 60:.0f} min left", flush=True)
        print(f"{src.name}: rendered {done} new episodes (worst replay difference {worst:.1e}); "
              f"{len(list(dst.glob('ep_*.npz')))}/{len(index)} zoom files in {dst}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
