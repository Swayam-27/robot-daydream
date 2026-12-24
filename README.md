# Robot Daydream

A diffusion world model that learns a robot arm from camera frames alone, then ranks 10 robot policies without the simulator. Its ranking matches reality with a Spearman correlation of **0.87** (95% range 0.72 to 0.92), up from 0.58 before one targeted fix.

In plain words: both the real simulator and the dream rank the same 10 robot policies by how close they push the can to the goal. Spearman correlation measures how well the two rankings agree: 1 means the same order, 0 means no connection.

**[Try the demo](https://huggingface.co/spaces/Swayam-27/robot-daydream)** · [How it works](#how-it-works) · [The fix](#the-fix) · [What flopped](#what-flopped) · [Limits](#limits)

![Left: the real simulator. Right: the world model's dream](results/real_vs_dream_sac_960k.gif)

Left: the physics simulator. Right: nothing is real. The model saw the first 4 frames and drew all the rest itself.

## Why

You have 10 versions of a robot's software. Which one is best? Testing each on a real robot is slow, and robots break. Writing a perfect simulator is slow too.

A newer option is a **world model**: a network that watches the robot until it can predict what the camera sees next. Then you test every version inside its imagination. 1X does this for humanoid robots. This is a small version on free Kaggle GPUs.

## The task

A 7-joint arm in MuJoCo (Pusher-v5) must push a white can onto a red goal. **Score = how far the can ends from the goal**, averaged over the last 5 of 100 frames, on 50 start positions never used in training.

10 policies play it: SAC checkpoints from one training run, noisy copies of the best one, and a random policy. Two of them were kept out of all training data, to test the model on policies it has never seen.

## How it works

```
  ┌─► dream frame ──► state reader ──► policy ──► world model ─┐
  │                    (23 numbers)    (action)                │
  └──────────────────────────── next frame ────────────────────┘
```

- **World model:** a DIAMOND-style diffusion U-Net (EDM, 4.5M parameters). From the last 4 frames (64x64 RGB) and 4 actions, it draws the next frame in 3 denoising steps.
- **State reader:** a small CNN that turns the last 2 frames into the 23 numbers a policy expects (joint angles, positions of the fingertip, can and goal). So the policy sees only pixels, like a real camera. It was retrained once on DAgger-style data, from episodes where the policies drove using its own estimates.
- **Loop:** frame → reader → policy → action → world model → next frame, for 100 frames.

Every policy is ranked three ways, so the reader's errors and the dream's errors can be told apart:

| Ranking | World | The policy sees | Spearman with A |
| --- | --- | --- | --- |
| A | Real simulator | True state | – |
| B | Real simulator | Reader on real frames | 0.99 |
| C | Dream | Reader on dream frames | 0.58 → **0.87** |

The reader alone keeps the order, so the order was being lost in the dream.

## The fix

The first dream lost the can: the arm reached for it, and the can vanished. In training the model always continued from real frames. In a dream it continues from its own slightly wrong drawings, and the errors keep on increasing.

The fix is **rollout fine-tuning** ([`models/finetune_rollout.py`](models/finetune_rollout.py)). The model dreams 12 frames without gradients, then trains to draw the *real* next frame from its own dreamed context. Half of each batch stays real context. It's like learning to drive by being allowed to drift a little, then correcting.

![Dream scores against real scores, before and after the fix](results/before_after.png)

| | Before | After | Change (95% range) |
| --- | --- | --- | --- |
| **Spearman, dream vs real** | 0.58 (0.20 to 0.75) | **0.87 (0.72 to 0.92)** | +0.29 (+0.06 to +0.63) |
| Mean gap, dream vs real score | 8.2 cm | 4.9 cm | -3.3 cm (-4.1 to -2.5) |
| Can lost (of 500 dreams) | 141 | 33 | -108 |
| Push too weak (of 500) | 140 | 88 | -52 |
| Pushed the wrong way (of 500) | 10 | 23 | +13 |

Ranges come from a paired bootstrap over start positions ([`eval/before_after.py`](eval/before_after.py)). The pass marks were written down before training. The first attempt (learning rate 1e-4) missed one, the second (1e-5) met every measurable one, and only then were the 50 test starts played again, once.

## What flopped

| What I tried | What happened |
| --- | --- |
| Train 4x longer | The arm improved, but the can vanished more often |
| Show pushing steps 3x as often | No lost cans, because the arm stopped moving |
| Record 999 extra pushing episodes | The arm reached the can and froze |
| Add a second, zoomed-in camera | The arm barely left its start pose |
| Noise on the context frames (GameNGen's anti-drift trick) | Tracked the arm worse here |

The second one taught me the most. The metric said 0 lost cans until I watched the videos. 

![Arm and can error over 100 dreamed frames, for every world model tried](results/dream_compare.png)

## Limits

- **Too optimistic for one weak policy.** In reality it only taps the can. In the dream the can sticks to its hand and rides to the goal: real rank 9, dream rank 5. This kind of error rose from 50 to 111 of 500 dreams.
- **Wild motion blurs.** When the arm flails, it melts into a grey blob.
- **Order, not exact scores.** The best policy really ends 6.5 cm from the goal; the dream says 14.4 cm.
- **Small evidence.** One task, one simulator, 10 policies, one training run per setting. The ranges cover start positions only. The bottom four dream scores are within 0.7 cm of each other. The fix also added 4 hours of training, so not all of the gain is proven to come from the dreamed frames.

![One example of each failure type, reality above and dream below](results/headline_after_failures.png)

Every experiment, including the failed ones, is in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

## Run it

```bash
git clone https://github.com/Swayam-27/robot-daydream.git
cd robot-daydream
pip install -r requirements.txt
python -m envs.check_env                                                    # simulator and camera work
python -m policies.train_sac --config configs/policies/sac_pusher_1m.yaml   # train the policies
python -m data.record --config configs/data/dataset.yaml                    # record the dataset
```

GPU training ran on free Kaggle T4s: the notebooks in [`notebooks/`](notebooks) clone this repo and call the scripts. My datasets and weights are private, so make your own with the commands above.

| Folder | What's in it |
| --- | --- |
| `envs/` | Simulator behind a small interface, camera, seeds |
| `policies/` | SAC training and the 10 policies |
| `data/` | Episode recording |
| `models/` | State reader, world model, the fix |
| `eval/` | Dream tests, the three rankings, before/after |
| `demo/` | The demo web page (plain HTML, CSS and JavaScript) |
| `configs/` | One settings file per experiment |
| `notebooks/` | The Kaggle GPU runs, in order |
| `docs/` | Every experiment and what it showed |
| `results/` | The numbers and figures behind this page |

## Built on

- [DIAMOND](https://github.com/eloialonso/diamond): the diffusion world model this builds on; its U-Net blocks are used here (MIT, [`models/DIAMOND_LICENSE`](models/DIAMOND_LICENSE)).
- GameNGen, Self Forcing and DAgger: ideas about drift and learning from your own mistakes.
- 1X World Model and GigaWorld-1: world models that judge robot policies.

## License

MIT, see [`LICENSE`](LICENSE).
