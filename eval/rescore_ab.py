"""Rankings A and B again, with exactly ranking C's start and score, so all three are comparable.

Run:  python -m eval.rescore_ab --config configs/eval/ranking_c.yaml --brains sac_960k random     (any split; saved per brain)
Start: reset + WARMUP_STEPS zero-torque steps, then 97 policy steps. Score: can-goal distance averaged over the last
`score_last` frames. A: the brain sees the true state. B: it sees reader v4's estimate of the real frames. The can's TRUE
position is scored in both. Saves outputs/headline_before/{brain}.npz: true states of A and B, plus B's frames for the first seeds (videos).
Sanity checks: the start frames equal the ones ranking C used, and replaying one episode gives identical states.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from envs.constants import ACTION_DIM, EVAL_SEEDS, GOAL_XYZ, OBJECT_XYZ, WARMUP_STEPS
from envs.pusher import PusherEnv
from models.reader import FrameWindow, ReaderBundle
from policies.pool import build_pool

N_VIDEO = 10   # seeds whose frames are kept


def play(policy, env: PusherEnv, seed: int, reader: ReaderBundle | None) -> tuple[np.ndarray, np.ndarray | None]:
    """One episode from the warm start -> true states (101, 23), and the frames (101, 64, 64, 3) if a reader is used."""
    states = [env.reset(seed)]
    policy.reset(seed)
    frames = [env.frame().copy()] if reader else None
    window = FrameWindow(reader.n_frames) if reader else None
    seen_frames = window.reset(frames[0]) if reader else None
    done, t = False, 0
    while not done:
        if t < WARMUP_STEPS:
            action = np.zeros(ACTION_DIM, dtype=np.float32)
        else:
            action = policy.act(reader.read(seen_frames) if reader else states[-1])
        obs, _, done = env.step(action); states.append(obs); t += 1
        if reader:
            frames.append(env.frame().copy()); seen_frames = window.push(frames[-1])
    return np.stack(states), np.stack(frames) if reader else None


def last_distance(states: np.ndarray, last: int) -> np.ndarray:
    """(N, 101, 23) -> can-goal distance (m, table plane) averaged over the last frames."""
    return np.linalg.norm((states[:, -last:, OBJECT_XYZ] - states[:, -last:, GOAL_XYZ])[..., :2], axis=-1).mean(1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True); p.add_argument("--brains", nargs="+"); p.add_argument("--out", default="outputs/headline_before")
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config)); pool_cfg = yaml.safe_load(open(cfg["pool_config"]))
    torch.set_num_threads(1)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    reader, env = ReaderBundle.load(cfg["reader"]), PusherEnv()
    pool = [b for b in build_pool(pool_cfg["pool"], Path(pool_cfg["run"])) if not args.brains or b.name in args.brains]
    for brain in pool:
        path = out / f"{brain.name}.npz"
        if path.exists():
            print(f"{brain.name}: already done, skipped"); continue
        a = np.stack([play(brain, env, s, None)[0] for s in EVAL_SEEDS])
        runs = [play(brain, env, s, reader) for s in EVAL_SEEDS]
        b, frames = np.stack([r[0] for r in runs]), np.stack([r[1] for r in runs[:N_VIDEO]])
        assert np.array_equal(play(brain, env, EVAL_SEEDS[0], reader)[0], b[0]), "B is not deterministic"
        ref = Path(cfg["out_dir"] + "_kaggle/ranking_c") / f"{brain.name}.npz"
        c = np.load(ref)
        assert np.array_equal(c["frames"][:N_VIDEO, :WARMUP_STEPS + 1], frames[:, :WARMUP_STEPS + 1]), "start differs from ranking C"
        assert np.allclose(c["start_states"], a[:, WARMUP_STEPS], atol=1e-6)
        np.savez_compressed(path, states_a=a, states_b=b, frames_b=frames, seeds=np.array(EVAL_SEEDS))
        print(f"{brain.name}: A {last_distance(a, cfg['score_last']).mean() * 100:.1f} cm | B {last_distance(b, cfg['score_last']).mean() * 100:.1f} cm", flush=True)
    env.close()


if __name__ == "__main__":
    main()
