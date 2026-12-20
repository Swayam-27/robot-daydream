# Robot Arm World Model

**Can a neural network that learned only from videos and motor commands of a robot arm tell you which robot policy is best?** Mostly, yes: its ranking of 10 policies matches the real simulator with a **Spearman correlation of 0.87** (95% range 0.72 to 0.92).

![Real simulator on the left, the learned dream on the right](results/real_vs_dream_sac_960k.gif)

*Same policy, same start. Left: the real simulator (MuJoCo). Right: the world model, which gets 4 real frames and then draws the other 97 itself.*

## Result

![Dream score against real score for 10 policies, before and after the fix](results/before_after.png)

Each dot is one policy, averaged over 50 start positions that were never used in training. On the dashed line, the dream would give exactly the real score.

| | Before the fix | After | Change (95% range) |
| --- | --- | --- | --- |
| **Spearman, dream vs real ranking** | 0.58 | **0.87** | +0.29 (+0.06 to +0.63) |
| Average gap between dream and real score | 8.2 cm | **4.9 cm** | -3.3 (-4.1 to -2.5) |
| Dreams that lose the can (of 500) | 141 | **33** | -108 |
| Dreams that push too weakly (of 500) | 140 | **88** | -52 |
| Dreams that push the can the wrong way (of 500) | **10** | 23 | +13 |

## Why it matters

Testing every new robot policy on real hardware is slow, and hand-building an accurate simulator is hard. Companies such as 1X use learned world models to predict how a policy will perform before it touches a robot. This is a small version of that idea, with MuJoCo playing the role of reality so that every prediction can be checked.

## How it works

1. **World model:** a small diffusion U-Net (4.5M parameters, DIAMOND-style) sees the last 4 frames (64x64) and 4 actions, and draws the next frame.
2. **State reader:** a CNN turns the last 2 frames into the 23 numbers a policy needs. It is the policy's eyes.
3. **Closed loop:** dream frame -> reader -> policy -> action -> world model -> next dream frame, up to frame 100. The score is how far the can ends from the goal.

```mermaid
flowchart LR
    F[Dream frames] --> R[State reader] --> P[Policy] -->|action| W[World model] -->|next frame| F
```

To find out where errors come from, each policy is ranked three ways:

| Ranking | World | What the policy sees | Spearman with A |
| --- | --- | --- | --- |
| A | Real simulator | True state | – |
| B | Real simulator | Reader on real frames | 0.99 |
| C | Dream | Reader on dream frames | 0.58 -> **0.87** |

B is the control: the reader barely changes the order, so the order was lost in the dream.

## The fix: practise on your own dreams

In training, the model only ever saw perfect real frames. In a dream it works from its own slightly wrong drawings, so small errors grow until the can fades away. I fine-tuned it on its own short dreams: let it draw 12 frames, then train it to draw the **real** next frame from them ([`models/finetune_rollout.py`](models/finetune_rollout.py)). It is the same idea as DAgger, which also fixed the state reader.

Pass marks were written down before training. The first attempt (learning rate 1e-4) missed one of them; the second (1e-5) met all the measurable ones, and only then were the 50 test positions played again, once.

## What did not work

Each of these was tested on the same 100 validation dreams. The details are in [`docs/DECISIONS.md`](docs/DECISIONS.md).

| Attempt | What happened |
| --- | --- |
| Noise added to the context frames | Tracked the arm worse than training without it |
| Training 4x longer | Better arm, but more lost cans (24 -> 42 of 100) |
| Showing pushing steps 3x as often | "0 lost cans", but only because the arm stopped moving |
| 999 extra pushing episodes | The arm reached the can and froze |
| A second, zoomed camera view | The arm hardly left its start pose, and the two views disagreed |

The lesson: a metric can look perfect for the wrong reason, so I also checked the frames by eye every time.

![Arm and can error over 100 dreamed frames for every world model tried](results/dream_compare.png)

## Where it still fails

![One example of each failure type, reality above and dream below](results/headline_after_failures.png)

- **The dream can be too helpful.** One weak policy (`sac_100k`) only taps the can in reality, but in the dream the can sticks to the hand. It is really 9th and the dream ranks it 5th. Over all policies this happens in 111 of 500 dreams, up from 50 before the fix.
- **Wild motion blurs the arm**, most of all for the random policy.
- **Absolute scores are off:** the best policy ends 6.5 cm from the goal in reality and 14.4 cm in the dream. Most of that gap is the reader, which gives 15.8 cm even in the real simulator.

## Limitations

- One task, in a simulator, not a real robot.
- 10 policies and one training run per setting. The ranges cover the choice of start positions only.
- The four lowest-ranked policies in the dream are within 0.7 cm of each other, so their order is weak evidence.
- The fix also includes 4 more hours of training, so not all of the gain is proven to come from the dreamed frames.
- Two policies were kept out of all training data. The dream ranks one exactly right and the other 2 places too low.

## Run it

```bash
git clone https://github.com/Swayam-27/robot-world-model.git
cd robot-world-model
pip install -r requirements.txt "mujoco==3.17.0" "gymnasium==1.4.0"
python -m envs.check_env                                      # simulator and camera work
python -m policies.train_sac --config configs/sac_pusher_1m.yaml   # the policies
python -m data.record --config configs/dataset.yaml               # the dataset
```

Training ran on free Kaggle GPUs (T4): the notebooks in [`notebooks/`](notebooks) clone this repo and call the scripts. The datasets and weights are in private Kaggle datasets, so the notebooks need your own copies, made with the scripts above.

| Folder | What is in it |
| --- | --- |
| `envs/` | Simulator behind a small interface, camera, seeds |
| `policies/` | SAC training and the pool of 10 policies |
| `data/` | Episode recording |
| `models/` | State reader, world model, rollout fine-tuning |
| `eval/` | Dream tests, the three rankings, before/after |
| `results/` | The numbers and figures behind this page |
| [`docs/EXPLAIN.md`](docs/EXPLAIN.md) | The whole project as a simple story |

## Related work

- [DIAMOND](https://github.com/eloialonso/diamond): diffusion world model. Its U-Net blocks are used here (MIT license, [`models/DIAMOND_LICENSE`](models/DIAMOND_LICENSE)).
- GameNGen: noise augmentation against drift.
- 1X World Model and GigaWorld-1: world models as robot policy evaluators.
- DAgger and Self Forcing: training on your own mistakes.
