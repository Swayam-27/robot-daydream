"""Ranking C. Every brain plays the 50 eval seeds INSIDE the dream; the simulator only gives the 4 start frames.

Run:  python -m eval.ranking_c --config configs/eval/ranking_c.yaml --brains sac_960k random     (any split; finished brains are skipped)
      python -m eval.ranking_c --config configs/eval/ranking_c.yaml --check sac_960k             (replay a brain: must be identical)
      python -m eval.ranking_c --config configs/eval/ranking_c.yaml --score                      (table from the saved dreams)
Kaggle GPU: notebooks/5_rank_policies.ipynb (adds --start-frames: no rendering there).
Test: add --train-seeds 8 --out-dir <scratch>   (TRAIN_SEEDS, so nothing is tried out on the exam)
Loop per step:  last 2 dream frames -> reader -> 23 estimated numbers -> brain -> action -> world model -> next dream frame.
Start: reset + WARMUP_STEPS zero-torque steps in the real simulator = 4 real frames, the same for every brain.
The dream's noise is fixed per (seed, step), so every brain meets the same luck and a rerun is identical.
"""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from envs.constants import (ACTION_DIM, CONTEXT_FRAMES, EPISODE_STEPS, EVAL_SEEDS, FRAME_SIZE, GOAL_XYZ, OBJECT_XYZ,
                            SUCCESS_DISTANCE, TRAIN_SEEDS, WARMUP_STEPS)
from envs.pusher import PusherEnv, object_goal_distance
from eval.dream_tracking import can_missing
from models.reader import ReaderBundle
from models.world_model import WorldModel
from policies.pool import build_pool, rank_table
from policies.score import spearman


def start_frames(seeds: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Real frames 0..3 of every seed (zero torque) -> (N, 4, 64, 64, 3) uint8, and the true state at frame 3."""
    env, frames, states = PusherEnv(), [], []
    for s in seeds:
        obs = env.reset(s); fr = [env.frame().copy()]
        for _ in range(WARMUP_STEPS):
            obs, _, _ = env.step(np.zeros(ACTION_DIM, dtype=np.float32)); fr.append(env.frame().copy())
        frames.append(np.stack(fr)); states.append(obs)
    env.close()
    return np.stack(frames), np.stack(states)


@torch.no_grad()
def play_in_dream(policy, model: WorldModel, reader: ReaderBundle, start: np.ndarray, seeds: list[int], cfg: dict,
                  device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One brain, all seeds as one batch -> dream frames (N, 101, 64, 64, 3), actions (N, 100, 7), reader estimates (N, 101, 23)."""
    n, k = len(seeds), start.shape[1]
    frames = np.zeros((n, EPISODE_STEPS + 1, FRAME_SIZE, FRAME_SIZE, 3), dtype=np.uint8)
    actions = np.zeros((n, EPISODE_STEPS, ACTION_DIM), dtype=np.float32)        # warm-up actions stay zero
    seen = np.zeros((n, EPISODE_STEPS + 1, len(reader.mean)), dtype=np.float32)
    frames[:, :k] = start
    brains = [copy.copy(policy) for _ in seeds]                                  # one random stream per seed
    for b, s in zip(brains, seeds):
        b.reset(s)
    gens = [torch.Generator().manual_seed(s) for s in seeds]                     # the dream's luck, per seed

    def read(t: int) -> np.ndarray:
        win = frames[:, t - reader.n_frames + 1:t + 1].transpose(0, 1, 4, 2, 3).reshape(n, -1, FRAME_SIZE, FRAME_SIZE)
        return reader.model(torch.from_numpy(win).to(device)).cpu().numpy() * reader.std + reader.mean

    for t in range(k - 1, EPISODE_STEPS):                                        # act on frame t, dream frame t+1
        seen[:, t] = read(t)
        actions[:, t] = [b.act(o) for b, o in zip(brains, seen[:, t])]
        ctx = torch.from_numpy(frames[:, t - CONTEXT_FRAMES + 1:t + 1].transpose(0, 1, 4, 2, 3).copy()).to(device)
        act = torch.from_numpy(actions[:, t - CONTEXT_FRAMES + 1:t + 1].copy()).to(device)
        noise = torch.stack([torch.randn(3, FRAME_SIZE, FRAME_SIZE, generator=g) for g in gens]).to(device)
        nxt = model.sample(ctx, act, steps=cfg["denoising_steps"], aug_level=cfg["aug_level"], noise=noise)
        frames[:, t + 1] = nxt.permute(0, 2, 3, 1).cpu().numpy()
    seen[:, EPISODE_STEPS] = read(EPISODE_STEPS)
    return frames, actions, seen


def dream_distance(seen: np.ndarray, last: int) -> np.ndarray:
    """Can-goal distance (m, table plane) the reader sees, averaged over the last frames -> one score per seed."""
    return np.linalg.norm(seen[:, -last:, OBJECT_XYZ][..., :2] - seen[:, -last:, GOAL_XYZ][..., :2], axis=-1).mean(1)


def score(out: Path, cfg: dict, names: list[str], seeds: list[int], save: bool) -> None:
    """Ranking C from the saved dreams, next to ranking A."""
    runs = {n: np.load(out / f"{n}.npz") for n in names}
    assert all(list(r["seeds"]) == list(seeds) for r in runs.values()), "saved dreams are for other seeds"
    ends = {n: dream_distance(r["seen"], cfg["score_last"]) for n, r in runs.items()}
    start = np.mean([object_goal_distance(s) for s in runs[names[0]]["start_states"]])
    table = rank_table(ends)
    table["success_rate"] = [(ends[n] < SUCCESS_DISTANCE).mean() for n in table["name"]]
    table["can_gone"] = [int(can_missing(runs[n]["frames"][:, -20:], cfg["can_bright"]).all(1).sum()) for n in table["name"]]
    a = pd.read_csv(Path(cfg["scores_dir"]) / "real_scores.csv").set_index("name")
    if save:
        table["rank_A"] = [int(a.loc[n, "rank"]) for n in table["name"]]
        table["end_mean_A_m"] = [a.loc[n, "end_mean_m"] for n in table["name"]]
        table.to_csv(Path(cfg["scores_dir"]) / "dream_scores.csv", index=False)
        pd.DataFrame([{"name": n, "seed": s, "final_distance_m": d} for n in names for s, d in zip(seeds, ends[n])]
                     ).to_csv(Path(cfg["scores_dir"]) / "dream_scores_per_seed.csv", index=False)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"yardstick: if the can never moved, every brain would score {start:.3f} m")
    if save:
        rho = spearman(list(a.sort_values("rank").index), list(table["name"]))
        print(f"preliminary Spearman(A, C) = {rho:.3f}  (eval/headline.py rescores A and B with the same warm-up and adds a 95% range)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--brains", nargs="+", help="brains to play (default: the whole pool)")
    parser.add_argument("--check", help="replay this brain and compare with its saved dream")
    parser.add_argument("--score", action="store_true", help="only make the table from the saved dreams")
    parser.add_argument("--train-seeds", type=int, help="test run on this many TRAIN_SEEDS (nothing in scores_dir is written)")
    parser.add_argument("--out-dir", help="override out_dir")
    parser.add_argument("--start-frames", help="use stored start frames (data/ranking_c_kit.py) instead of rendering them")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config)); pool_cfg = yaml.safe_load(open(cfg["pool_config"]))
    assert not args.train_seeds or args.out_dir, "a test run needs its own --out-dir"
    seeds = TRAIN_SEEDS[:args.train_seeds] if args.train_seeds else EVAL_SEEDS
    out = Path(args.out_dir or cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.deterministic = True                                    # GPU: the same dream on every rerun
    names = args.brains or [c["name"] for c in pool_cfg["pool"]]
    if args.score:
        return score(out, cfg, names, seeds, save=not args.train_seeds and not args.brains)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(cfg["checkpoint"], map_location="cpu", weights_only=False)
    assert ck["config"]["name"] == cfg["world_model"], f"config wants {cfg['world_model']}, got {ck['config']['name']}"
    model = WorldModel(ck["config"]); model.load_state_dict(ck["model"]); model.to(device).eval()
    reader = ReaderBundle.load(cfg["reader"], device)
    pool = {p.name: p for p in build_pool(pool_cfg["pool"], Path(pool_cfg["run"]))}
    if args.start_frames:                                                        # Kaggle: frames rendered on the laptop
        kit = np.load(args.start_frames)
        assert list(kit["seeds"]) == list(seeds), "start frames are for other seeds"
        start, states = kit["frames"], kit["states"]
    else:
        start, states = start_frames(seeds)
    assert start.shape[1] == CONTEXT_FRAMES, "the warm-up must fill the model's context"
    for name in [args.check] if args.check else names:
        path = out / f"{name}.npz"
        if path.exists() and not args.check:
            print(f"{name}: already done, skipped", flush=True); continue
        t0 = time.time()
        frames, actions, seen = play_in_dream(pool[name], model, reader, start, seeds, cfg, device)
        if args.check:
            old = np.load(path)
            assert np.array_equal(old["frames"], frames) and np.array_equal(old["actions"], actions), f"{name} changed on rerun"
            print(f"{name}: rerun identical ({len(seeds)} seeds, {time.time() - t0:.0f} s)"); continue
        tmp = path.with_suffix(".tmp.npz")                                       # a killed job never leaves half a file
        np.savez_compressed(tmp, frames=frames, actions=actions, seen=seen, seeds=np.array(seeds), start_states=states)
        tmp.replace(path)
        print(f"{name}: {len(seeds)} dreams in {time.time() - t0:.0f} s | end {dream_distance(seen, cfg['score_last']).mean() * 100:.1f} cm", flush=True)


if __name__ == "__main__":
    main()
