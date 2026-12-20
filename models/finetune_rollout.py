"""Teach the world model to recover from its OWN mistakes (the idea behind Self Forcing / DAgger, for frames).

Run:  python -m models.finetune_rollout --config configs/world_model/world_model_v1_rollout.yaml [--data-dir DIR] [--extra-data-dir DIR]
      [--limit N --max-steps N --batch-size N --rollouts N --eval-every N]   (quick laptop test)
Normal training only ever shows real context frames, but in a dream the context is the model's own drawings. So:
  1. roll out: from 4 real frames, dream `rollout.length` frames with the recorded actions (no gradients);
  2. train: context = the dreamed frames, target = the REAL next frame. If the can faded or lags behind, the loss says so;
  3. half of every batch stays ordinary real-context examples, so one-step quality is not forgotten.
Starts from a trained checkpoint (weights only, fresh optimizer). The rollouts are short because after many steps dream and
reality differ for reasons the model cannot see, and the target would then teach it to jump.
Judged every eval_every steps on FIXED validation windows dreamed `val_length` frames (step 0 = before fine-tuning):
  moving err  pixel error where the real frame differs from the window's start frame (mostly the arm)
  can overlap Dice score of can-bright pixels, dream vs real, over the second half of the window (1 = same place, 0 = lost or elsewhere)
best.pt = highest can overlap among checkpoints whose moving err is at most 2% above step 0.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from envs.constants import CONTEXT_FRAMES as K
from models.train_world_model import evaluate, fixed_val_batch, forever, save_ckpt
from models.world_model import WorldModel
from models.world_model_data import NextFrameDataset, load_split


def windows(ds: NextFrameDataset, n: int, length: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """n random clips: frames (n, 4 + length, C, 64, 64) uint8 and the actions (n, 3 + length, 7) between them."""
    ep = rng.integers(0, len(ds.frames), n)
    t0 = rng.integers(0, ds.steps + 1 - (K + length) + 1, n)                    # first context frame
    frames = np.stack([ds.frames[e, t:t + K + length] for e, t in zip(ep, t0)])
    actions = np.stack([ds.actions[e, t:t + K + length - 1] for e, t in zip(ep, t0)])
    return torch.from_numpy(frames).permute(0, 1, 4, 2, 3), torch.from_numpy(actions)


@torch.no_grad()
def rollout(model: WorldModel, frames: torch.Tensor, actions: torch.Tensor, steps: int, amp: bool) -> torch.Tensor:
    """Dream frames 4.. of each clip from its first 4 real frames. Returns the clip with the dreamed frames filled in."""
    was_training = model.training; model.eval()
    x = frames.clone(); x[:, K:] = 0                                            # the future is never visible
    for i in range(x.shape[1] - K):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            x[:, K + i] = model.sample(x[:, i:i + K], actions[:, i:i + K], steps=steps)
    model.train(was_training)
    return x


def own_examples(dreamed: torch.Tensor, real: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Every step of the clips as one example: context from the DREAM, target from REALITY, shuffled."""
    n = real.shape[1] - K
    ctx = torch.cat([dreamed[:, i:i + K] for i in range(n)])
    act = torch.cat([actions[:, i:i + K] for i in range(n)])
    tgt = torch.cat([real[:, K + i] for i in range(n)])
    order = torch.randperm(len(tgt), device=tgt.device)
    return ctx[order], act[order], tgt[order]


def judge(dreamed: torch.Tensor, real: torch.Tensor, bright: int) -> dict[str, float]:
    """The two rollout scores described at the top, plus how many can pixels the dream still draws (1 = as many as reality)."""
    d, r, start = dreamed[:, K:].float(), real[:, K:].float(), real[:, K - 1:K].float()
    moving = ((r - start).abs().amax(2, keepdim=True) > 10).expand_as(r)
    half = d.shape[1] // 2
    cd, cr = (x[:, half:].amin(2) > bright for x in (d, r))
    return {"moving_err": (d - r).abs()[moving].mean().item(), "can_overlap": (2 * (cd & cr).sum() / (cd.sum() + cr.sum()).clamp(min=1)).item(),
            "can_pixels": (cd.sum() / cr.sum().clamp(min=1)).item()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True); p.add_argument("--data-dir"); p.add_argument("--extra-data-dir", action="append")
    p.add_argument("--init", help="override init_checkpoint"); p.add_argument("--out-dir")
    for a in ("--limit", "--max-steps", "--batch-size", "--rollouts", "--eval-every", "--val-windows"):
        p.add_argument(a, type=int)
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config)); tr, ro = cfg["training"], cfg["rollout"]
    batch, n_roll = args.batch_size or tr["batch_size"], args.rollouts or ro["clips"]
    max_steps, eval_every = args.max_steps or tr["max_steps"], args.eval_every or tr["eval_every"]
    out = Path(args.out_dir or tr["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"]); rng = np.random.default_rng(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"; amp = tr["mixed_precision"] and device == "cuda"
    dirs = [Path(args.data_dir or cfg["data"]["data_dir"]), *map(Path, args.extra_data_dir or cfg["data"]["extra_data_dirs"])]
    train_ds, val_ds = (NextFrameDataset(*load_split(dirs, s, args.limit)) for s in ("train", "val"))
    print(f"train {len(train_ds):,} examples | val {len(val_ds):,} | device {device}")

    init = torch.load(args.init or cfg["init_checkpoint"], map_location="cpu", weights_only=False)
    assert init["config"]["name"] == cfg["init_name"], f"expected {cfg['init_name']}, got {init['config']['name']}"
    assert init["config"]["model"] == cfg["model"] and init["config"]["diffusion"] == cfg["diffusion"], "model settings changed"
    model = WorldModel(cfg); model.load_state_dict(init["model"]); model.to(device).train()
    print(f"starting from {cfg['init_name']}, step {init['step']:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"], eps=1e-8)
    warmup = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / tr["lr_warmup_steps"]))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    n_own = round(batch * ro["own_share"])
    real_batches = forever(DataLoader(train_ds, batch_size=batch - n_own, shuffle=True, drop_last=True))
    val_one = fixed_val_batch(val_ds, args.val_windows or tr["val_examples"])
    val_clips = [x.to(device) for x in windows(val_ds, args.val_windows or ro["val_windows"], ro["val_length"], np.random.default_rng(0))]
    steps = cfg["sampling"]["denoising_steps"]
    step, log, best, limit_err = 0, [], -1.0, None

    def checkpoint(name: str) -> None:
        save_ckpt(out / name, model=model.state_dict(), opt=opt.state_dict(), step=step, log=log, config=cfg)

    def run_eval() -> None:
        nonlocal best, limit_err
        with torch.random.fork_rng(devices=[0] if device == "cuda" else []):
            torch.manual_seed(1234)                                             # the same luck at every evaluation
            parts = [rollout(model, *(x[i:i + 64] for x in val_clips), steps, False) for i in range(0, len(val_clips[0]), 64)]
        s = judge(torch.cat(parts), val_clips[0], ro["can_bright"])
        s["one_step_moving_err"] = evaluate(model, val_one, steps, device, 64)["val/moving_err"]
        log.append({"step": step, **s}); pd.DataFrame(log).to_csv(out / "eval_log.csv", index=False)
        limit_err = limit_err or s["moving_err"] * 1.02
        keep = step > 0 and s["moving_err"] <= limit_err and s["can_overlap"] > best
        print(f"  eval step {step:,}: {ro['val_length']}-frame dreams: moving err {s['moving_err']:.2f} | can overlap {s['can_overlap']:.3f} | "
              f"can pixels {s['can_pixels']:.2f} | one-step moving err {s['one_step_moving_err']:.2f}{'  -> best.pt' if keep else ''}", flush=True)
        if keep:
            best = s["can_overlap"]; checkpoint("best.pt")

    run_eval()                                                                  # step 0: the model before fine-tuning
    t0 = t_ckpt = time.time(); losses, done = {"own": [], "real": []}, False
    while not done:
        clip, act = (x.to(device) for x in windows(train_ds, n_roll, ro["length"], rng))
        own = own_examples(rollout(model, clip, act, steps, amp), clip, act)
        for i in range(0, len(own[0]) - n_own + 1, n_own):
            real = [x.to(device) for x in next(real_batches)]
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                l_own, l_real = model.loss(*(x[i:i + n_own] for x in own)), model.loss(*real)
                loss = (l_own * n_own + l_real * (batch - n_own)) / batch
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr["max_grad_norm"])
            scaler.step(opt); scaler.update(); warmup.step(); step += 1
            losses["own"].append(l_own.item()); losses["real"].append(l_real.item())
            if step % tr["log_every"] == 0:
                print(f"step {step:,}: loss on own context {np.mean(losses['own']):.4f}, on real context {np.mean(losses['real']):.4f} | "
                      f"{(time.time() - t0) / 3600:.2f} h", flush=True); losses = {"own": [], "real": []}
            if step % eval_every == 0:
                run_eval()
            if step >= max_steps or time.time() - t0 > tr["max_hours"] * 3600:
                done = True; break
        if time.time() - t_ckpt > tr["checkpoint_every_minutes"] * 60:
            checkpoint("last.pt"); t_ckpt = time.time()
    if step % eval_every:
        run_eval()
    checkpoint("last.pt")
    if best < 0:
        print("WARNING: no checkpoint kept the arm as good as before; best.pt = last.pt"); checkpoint("best.pt")
    print(f"stopped at step {step:,} after {(time.time() - t0) / 3600:.2f} h | best can overlap {best:.3f} (before: {log[0]['can_overlap']:.3f})")


if __name__ == "__main__":
    main()
