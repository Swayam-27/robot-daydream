# I taught a neural network to daydream about a robot arm

Then I let 10 robot "brains" loose inside the daydream, to see if it could tell me which one is best.

![Left: the real simulator. Right: the neural network's daydream](results/real_vs_dream_sac_960k.gif)

On the left is the real thing. On the right, **nothing is real**. The network saw the first 4 pictures, and then drew every other frame from its own imagination.

**[Play with the demo](https://huggingface.co/spaces/Swayam-27/robot-daydream)**: pick a robot brain and a starting point, and watch reality next to the daydream.

## Okay, but why would anyone want that?

Say you build robots, and you have 10 versions of the software that controls them. Which one is best?

You could try all 10 on a real robot. That's slow, and robots break. You could build a perfect simulator instead, but that's slow and hard too.

So here's a third idea: let a neural network watch a robot until it can *imagine* what happens next. Then test all 10 versions inside its imagination. Companies like 1X do this for real humanoid robots. This is my small version of it, built on free GPUs.

## The game

A robot arm has one job: **push the white can onto the red circle.** The closer the can ends up, the better the score.

I have 10 brains that play this game. Some are good, some are clumsy, and one just flails around at random. I know exactly how good each one is, because I can also play the game in a proper physics simulator.

So the question is simple: **if I only look at the daydream, do I get the same ranking?**

## Did it work?

Mostly, yes!

There's a number for "how similar are these two rankings", called the Spearman correlation. 1 means the same order, and 0 means no connection at all.

- My first try got **0.58**. Meh.
- After one fix, it got **0.87**.

![The dream's scores against the real scores, before and after the fix](results/before_after.png)

Each dot is a brain, and the number is its true rank. A good daydream has dots that climb from left to right. Before the fix they were almost flat, and the random brain came *4th*. After the fix, the top four are in exactly the right order and random is dead last, where it belongs.

## So what was the fix?

The first daydream had a funny problem: **the can kept disappearing.** The arm would reach for it, and poof, no more can. It's hard to score a game when the ball vanishes.

Here's why. In training, the network always saw perfect, real pictures. But in a daydream it has to continue from its *own* drawings, which are a tiny bit wrong. A small mistake leads to a bigger one, and soon the can is gone.

It's like learning to drive with an instructor who never lets the car drift. The first time you drift on your own, you have no idea what to do.

So I let it drift. The network dreams 12 frames, and then has to draw what *really* happened next, starting from its own messy pictures. Vanished cans went from 141 to 33, out of 500 dreams.

## Things I tried that flopped

The fix was not my first idea. These came before it:

| What I tried | What happened |
| --- | --- |
| Train it 4 times longer | The arm got better, but the can vanished even more |
| Show it the pushing parts 3 times as often | The can never vanished! Because the arm had stopped moving |
| Record 999 more pushing videos | The arm walked up to the can and froze |
| Add a second, zoomed-in camera | The arm barely left its starting pose |

The second one taught me the most. The score said "0 lost cans", which looked like a win until I watched the videos. Now I always look at the pictures, not just the numbers.

## What it still gets wrong

- **It's too nice.** One weak brain only taps the can in real life. In the daydream, the can sticks to its hand and rides along towards the goal. It's really 9th, and the dream thinks it's 5th.
- **It gets dizzy.** When the arm flails around wildly, it melts into a grey blob.
- **It knows the order, not the exact score.** The best brain really ends 6.5 cm from the goal. The dream says 14.4 cm.

And to be fair about the size of this: it's one game, in a simulator, with 10 brains. It's not a real robot (yet).

---

# For the technical crowd

Everything above, with the proper names.

## How the pieces fit

```mermaid
flowchart LR
    F[Dream frames] --> R[State reader] --> P[Policy] -->|action| W[World model] -->|next frame| F
```

- **World model:** a DIAMOND-style diffusion U-Net with EDM (4.5M parameters). It takes the last 4 frames (64x64 RGB) and 4 actions, and samples the next frame in 3 denoising steps.
- **State reader:** a small CNN that maps the last 2 frames to the 23-number observation the policies expect. It was retrained once with DAgger-style data.
- **Policies:** SAC checkpoints from one run, noisy copies of the best one, and a random policy, in MuJoCo Pusher-v5. Two of them were kept out of all training data.
- **Score:** can-to-goal distance, averaged over the last 5 of 100 frames, on 50 start positions never used in training.

## Where does the error come from?

Every policy is ranked three ways, so the reader's mistakes and the dream's mistakes can be told apart:

| Ranking | World | The policy sees | Spearman with A |
| --- | --- | --- | --- |
| A | Real simulator | True state | – |
| B | Real simulator | Reader on real frames | 0.99 |
| C | Dream | Reader on dream frames | 0.58 -> **0.87** |

The reader alone barely changes the order, so the order was being lost in the dream.

## Before and after

| | Before | After | Change (95% range) |
| --- | --- | --- | --- |
| **Spearman, dream vs real** | 0.58 (0.20 to 0.75) | **0.87 (0.72 to 0.92)** | +0.29 (+0.06 to +0.63) |
| Mean gap, dream vs real score | 8.2 cm | 4.9 cm | -3.3 cm (-4.1 to -2.5) |
| Can lost (of 500 dreams) | 141 | 33 | -108 |
| Push too weak (of 500) | 140 | 88 | -52 |
| Pushed the wrong way (of 500) | 10 | 23 | +13 |

The ranges come from a paired bootstrap over start positions ([`eval/before_after.py`](eval/before_after.py)).

The fix is rollout fine-tuning ([`models/finetune_rollout.py`](models/finetune_rollout.py)): dream 12 frames without gradients, then train on dreamed context with the real next frame as the target. Half of every batch stays ordinary real context.

## The fine print

- The pass marks were written down before training. The first attempt (learning rate 1e-4) missed one. The second (1e-5) met every measurable one, and only then were the 50 test starts played again, once.
- The ranges only cover the choice of start positions, not other policies or training runs. There is one training run per setting.
- The four lowest-ranked policies in the dream are within 0.7 cm of each other, so their order is weak evidence.
- The fix includes 4 more hours of training, so not all of the gain is proven to come from the dreamed frames.
- The "too nice" failure (the dream brings the can closer when reality doesn't) went up from 50 to 111 of 500 dreams.
- Adding noise to the context frames during training, which GameNGen found essential, tracked the arm worse here.

![Arm and can error over 100 dreamed frames, for every world model tried](results/dream_compare.png)

![One example of each failure type, reality above and dream below](results/headline_after_failures.png)

Every experiment, including the failed ones, is in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

## Run it

```bash
git clone https://github.com/Swayam-27/robot-daydream.git
cd robot-daydream
pip install -r requirements.txt
python -m envs.check_env                                           # simulator and camera work
python -m policies.train_sac --config configs/policies/sac_pusher_1m.yaml   # train the policies
python -m data.record --config configs/data/dataset.yaml                # record the dataset
```

The GPU training ran on free Kaggle T4s: the notebooks in [`notebooks/`](notebooks) clone this repo and call the scripts. My datasets and weights are private, so you need to make your own with the commands above.

| Folder | What's in it |
| --- | --- |
| `envs/` | The simulator behind a small interface, the camera, the seeds |
| `policies/` | SAC training and the 10 policies |
| `data/` | Episode recording |
| `models/` | State reader, world model, the fix |
| `eval/` | Dream tests, the three rankings, before/after |
| `demo/` | The demo web page: plain HTML, CSS and JavaScript |
| `configs/` | One settings file per experiment |
| `notebooks/` | The Kaggle GPU runs, in order |
| `docs/` | What was tried and what it showed |
| `results/` | The numbers and figures behind this page |

## Standing on the shoulders of

- [DIAMOND](https://github.com/eloialonso/diamond): the diffusion world model this builds on. Its U-Net blocks are used here (MIT, [`models/DIAMOND_LICENSE`](models/DIAMOND_LICENSE)).
- GameNGen, Self Forcing and DAgger: ideas about drift and learning from your own mistakes.
- 1X World Model and GigaWorld-1: world models that judge robot policies.

## License

MIT, see [`LICENSE`](LICENSE).
