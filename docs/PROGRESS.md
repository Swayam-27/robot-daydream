# Progress

**Current step:** Step 10 · Ship (Step 9 done 2026-12-20: Spearman 0.58 -> 0.87)
**Target:** resume-ready on 2027-01-04. Exams start Nov 30 (no project work during exams).

Tick boxes as work is finished. Step details are in `docs/BUILD_GUIDE.md`.

## Step 0 · Get ready (this week)
- [x] Port the Real vs AI Faces custom CNN to PyTorch (train, save, reload, log a loss curve) · Step 4a, `warmup/faces_cnn_torch.py` on Kaggle T4: 312,289 params, best val acc 0.858 at epoch 4 (val loss 0.311), reload matches exactly; loss printed per epoch (W&B curve still to do)
- [x] Create the GitHub repo from this folder and push it
- [x] Kaggle: phone verified, GPU on, first cell clones the repo · GPU T4 x2 used for readers v1-v4
- [x] Weights & Biases (or TensorBoard) logging works · reader runs logged from Kaggle via a Kaggle secret (project robot-world-model)

## Step 1 · Real world runs (Nov 3 to 9)
- [x] Pusher-v5 renders 64x64 frames headless on Kaggle
- [x] GIF of a random episode shows fingertip, object and goal in every frame
- [x] `object_goal_distance(obs)` helper written and tested
- [x] Same seed gives the same first frame

## Step 2 · Policies (Nov 3 to 9)
- [x] SAC trained on CPU with checkpoints · 1M steps, 50 checkpoints; best ~0.054 m from goal at 960k (train seeds)
- [x] Pool of about 10 policies (checkpoints, noisy copies, random) · 10 brains, 0.054 to 0.241 m on training seeds, no near-ties
- [x] Success threshold chosen by looking at frames · 3 cm (`SUCCESS_DISTANCE`); eval success: sac_960k 30%, sac_600k 24%, others 0%
- [x] `real_scores.csv` (ranking A) on the 50 eval seeds; ranking is stable when rerun · identical on rerun; 0.058 (sac_960k) to 0.245 m (random), no near-ties; same order as on training seeds (Spearman 1.0)

## Step 3 · Dataset (Nov 10 to 16)
- [x] About 2,000 episodes recorded on training seeds only · 2,000 episodes, 209 MB, recorded on the laptop (`data/record.py`)
- [x] 2 policies held out of the data entirely (optional, recommended) · sac_400k and sac_960k_n0.8
- [x] Split 90/10 by episode, uploaded as private Kaggle dataset · 1,800 / 200 balanced per brain; on Kaggle as `swayam006/robot-world-model-dataset`, all 2,000 files load; replay with pinned mujoco 3.17.0 matches physics within 0.3 mm (renderer differs ~3.6% of pixels, see DECISIONS)
- [x] Playback GIF confirms frames, actions and states line up (101 frames, 100 actions) · all 2,000 files checked; replay of 2 episodes per brain matches exactly (`data/playback.py`)

## Step 4 · State reader (Nov 10 to 16)
- [x] Reader trained; per-group validation errors recorded · v1 (2 frames, Kaggle T4, best epoch 6 of 11, overfits after ~epoch 3): mean error object 1.79 cm (p95 4.45), goal 0.006 cm, fingertip 3.89 cm, joint angles 9.4 deg, joint velocities 0.53 rad/s (`outputs/reader/val_errors.csv`, W&B run light-moon-1)
- [x] Ranking B computed (policies on reader estimates in the real sim) · v1 done but **policies fall apart**: sac_960k 5.8 -> 20.4 cm, every brain 0% success, Spearman(A, B) 0.745 with 8 of 9 neighbour gaps near-ties (`outputs/scores/ranking_b.csv`). Diagnosis on 50 training seeds (sac_960k, one group from the reader at a time): velocities +4.4 cm, object +2.9, joint angles +2.7, fingertip +0.9, all together +13.0 -> no single culprit, errors add up; reader v2 needed
  - v2 (3 frames, W&B vital-surf-2): no better on validation (velocities 0.54 rad/s, best epoch 4) and **worse** in closed loop: diagnosis all-from-reader +17.2 cm (v1 +13.0); ranking B v2 sac_960k 21.4 cm, Spearman 0.855 but all near-ties (`ranking_b_v2.csv`). Rejected, v1 stays the base
  - v3 = v1 + weight decay 0.05 (W&B rural-disco-3): val loss 0.2455, speeds fixed in closed loop but angles/can worse; diagnosis all-from-reader +16.2 cm; ranking B v3 good brains 17.7-22.4 cm, Spearman 0.855, near-ties (`ranking_b_v3.csv`). Not good enough
  - v4 = v1 + DAgger data: 1,050 episodes recorded through reader v1 (`outputs/dataset_dagger`, 117 MB, replay check 14/14). Trained on Kaggle (W&B northern-water-4). Diagnosis all-from-reader +10.8 cm (best yet). **Ranking B v4: Spearman(A, B) = 1.000**, held-out brains placed correctly, 4 of 9 gaps clear; sac_960k 14.6 cm (`outputs/scores/ranking_b_v4.csv`). **Reader v4 = the project's reader**

## Exams · from Nov 30 · pause

## Step 5 · World model (Dec 1 to 7)
- [x] DIAMOND world-model code read (Atari demo skipped, see DECISIONS) · U-Net copied to `models/diamond_blocks.py` (4.26M params at 64 channels); dataset `models/world_model_data.py` checked on 3 episodes per split per folder
- [x] Inputs adapted: 4 context frames, continuous actions via MLP · `models/world_model.py` (4.48M params), plus context-noise level as a hint; self-test overfits one batch and samples uint8 frames
- [x] Trained with noise augmentation; one-step predictions look right at contact
  - v1 first run (Kaggle T4, 3 h, 32k steps, W&B azure-butterfly-5): moving-pixel error 12.9 of 255 vs copy-last-frame 30.5; val loss 0.0033, no overfitting, still improving; grids sharp at the can. Contact check (`eval/contact_check.py`): on steps where the can moves > 1 mm, moving-pixel error 16.1 vs copy-last 28.0 (still steps 11.7): 1.37x harder, but predictions look the same as the real frames by eye. Longer training (resume) later if the dreams need it

## Step 6 · 100-step dream (Dec 1 to 7)
- [ ] Autoregressive replay of validation episodes
  - **Correction (2026-11-24):** the 8 test episodes below were all sac_960k and the can often vanishes, so the can numbers are not reliable; rerun with the fixed picker (DECISIONS)
  - first test (8 episodes, laptop): sharp frames but the dream drifts: fingertip 4.7 cm off at frame 10, 37.8 at 100; can 7.6 cm at 25, 25.8 at 100 (reader on real frames ~1 cm). No-augmentation ablation config ready for Kaggle. Dream-time aug_level 0.3: fingertip 27.8 cm at frame 100 (was 37.8; frozen yardstick 66.1), can 23.1 (was 25.8) but **worse than a can that never moves (19.6)**: pushing is the main problem
  - **100-episode test (2026-12-08, all 8 recorded brains, Kaggle GPU, tracking on the laptop):** fingertip error at frame 25 / 100: v1 aug 0 19.2 / 46.3 cm, v1 aug 0.3 16.6 / 45.9, **no-aug model 14.7 / 27.2** (reader floor 2.7 / 3.8, frozen 48.6 / 59.8). Can 6.0 / 12.5, 4.6 / 12.0, **4.2 / 10.6**, all **worse than frozen (7.3 at 100)**. Can gone in all of the last 20 frames: 38 / 37 / **24** of 100 dreams (real 1). v1 stays the official model, no-aug is the stronger candidate (DECISIONS)
  - **No-aug trained 9 h longer (2026-12-16, W&B worthy-mountain-7):** one-step moving-pixel error 11.70 -> 9.85 at step 114k, flattening. **100-episode dream test (2026-12-17):** arm better (fingertip 12.4 / 23.4 cm at 25 / 100), but the can is lost for good in **42** of 100 dreams (3 h: 24; paired test p = 0.003); can 5.5 / 10.0 cm, still worse than frozen. Longer training learned the arm, not the can (DECISIONS)
  - **Next change (2026-12-17):** pushing steps shown 3x as often, 3 h from scratch, then the same 100 dreams (`notebooks/step6_train_contact.ipynb`); compare with the 3 h no-aug model. **Result (2026-12-18): failed.** 0 of 100 cans lost, but only because the dreamed arm barely moves (fingertip 10.6 / 32.9 / 48.6 cm at 10 / 25 / 100, can error = frozen in every brain, frames break up into streaks from ~frame 30; action swap moves the arm 8.5 cm vs true 28). Rejected (DECISIONS)
  - **Option B (2026-12-18):** 999 extra pushing episodes recorded on the laptop (sac_960k, sac_600k, n0.6, sac_260k; TRAIN_SEEDS[3150:4149]; can moves in 73% of steps vs 40% in the main data; replay 8/8 exact), all train; Kaggle dataset `robot-world-model-push`; 3 h training + same 100 dreams queued (`notebooks/step6_train_push.ipynb`), compare with the 3 h no-aug model (24 lost cans). **Result (2026-12-18): failed.** 0 of 100 cans lost, but the dreamed arm reaches the can and freezes against it; can error = frozen in every brain; fingertip 17.6 / 34.7 cm at 25 / 100 (3 h 14.7 / 27.2); pixels moving per step at frames 60-100 0.10% (real 1.37%); action swap moves the arm 10.9 cm vs true 28.0. Rejected (DECISIONS)
  - **Zoom-camera check (2026-12-18, Swayam's idea):** a pushed can moves 0.08 px per frame in the 64x64 view (0.32 px over the 4-frame memory). A zoomed second camera (laptop re-render, `data/zoom_check.py`) gives 0.17-0.21 px/frame and a 5-8x bigger can; still under 1 px over 4 frames. Next: decide how to use the second view (DECISIONS)
  - **Two-view model (2026-12-19, Swayam's zoom idea):** every frame = recorded view + fixed zoomed view of the can and goal (6 channels). Zoom views re-rendered on the laptop for all 4,049 episodes (replay exact), uploaded as Kaggle dataset `robot-world-model-zoom` (44 bundles); 3 h training + the same 100 dreams running on Kaggle (`notebooks/step6_train_zoom.ipynb`, version 10). Judge against the 3 h no-aug model, criteria fixed in advance: the arm still moves (action swap close to the real 28 cm), the can is pushed (sac_960k / sac_600k can error at frame 100 below frozen 14.6 / 13.0 cm), fewer than 24 lost cans, frames checked by eye. **Result (2026-12-19): failed.** The recorded arm hardly leaves its start pose (swap moves it 7.8 cm vs true 28.0; fingertip 39.7 / 48.6 cm at 25 / 100), the can is not pushed in either view (zoomed can moves 1.2 px vs real 12.4), the two views disagree; 0 lost cans only because the arm is stuck. From a still start the model draws only 10% of the recorded arm's true movement in one step (3 h no-aug 73%, `eval/one_step_motion.py`). Rejected (DECISIONS)
  - **Mid-push test (2026-12-19):** started from 4 real frames in the middle of a push, the 12 h model dreams 0.65 of the true push over 15 frames (3 h 0.31, +999 pushing 0.44, two views 0.27; about half by a reader-free check). Pushing is partly learned; the arm's drift before contact is the bigger problem (`eval/push_test.py`, DECISIONS)
- [ ] Drift chart with and without noise augmentation
  - **Comparison chart (2026-12-17, 6 settings from 2026-12-18, 7 from 2026-12-19):** `outputs/dream_compare.png` (`eval/compare_dreams.py`): PSNR, fingertip and can error, % dreams with no can pixel, with frozen and reader-floor yardsticks
  - PSNR charts made (`outputs/dream_v1*/drift.png`): no-aug best to ~frame 60 (31.1 vs 28.4 dB at frame 10), then below frozen (23.0 vs 23.6 at 100). PSNR disagrees with the tracking, see DECISIONS
- [x] Action-following errors at steps 10, 50, 100
  - **100 episodes (2026-12-11):** fingertip following error at 10 / 50 / 100: v1 7.2 / 33.9 / 50.8 cm, **no-aug 5.5 / 20.9 / 27.7** (reader floor 2.8 / 3.9 / 5.3); cosine v1 0.70 / 0.22 / 0.15, no-aug 0.69 / 0.47 / 0.27
  - **two views (2026-12-19):** 14.1 / 41.5 / 48.7 cm, cosine 0.44 / 0.22 / 0.05 (swap moves the arm 7.8 cm vs true 28.0)
  - **+999 pushing episodes (2026-12-18):** 5.9 / 27.6 / 35.8 cm, cosine 0.69 / 0.20 / 0.22 (swap moves the arm 10.9 cm vs true 28.0)
  - **pushing 3x (2026-12-18):** 11.2 / 43.2 / 49.3 cm, cosine 0.59 / -0.05 / -0.13 (arm barely reacts: 8.5 cm vs true 28.0)
  - **no-aug 12 h (2026-12-17):** 4.7 / 19.3 / 24.0 cm, cosine 0.82 / 0.54 / 0.32; swap moves the dreamed fingertip 25.3 cm (true 28.0; 3 h model 17.6, too weak)
  - first test (8 episodes, laptop): fingertip following error 5.1 / 25.9 / 39.1 cm at 10 / 50 / 100; the dream reacts to changed actions in the right direction early (cosine 0.97 at frame 10), so the problem is drift, not ignored actions
- [ ] Side-by-side GIFs

## Step 7 · Policies in the dream (Dec 8 to 14)
- [x] Closed loop: dream frame -> reader -> policy -> action -> next frame · `eval/ranking_c.py`, 12 h no-aug world model, reader v4, 4 real start frames, 10 brains x 50 eval seeds on the Kaggle GPU (`notebooks/step7_ranking_c.ipynb`)
- [x] `dream_scores.csv` (ranking C), deterministic on rerun · **preliminary Spearman(A, C) = 0.576 (95% range 0.20 to 0.75)**; dream scores squeezed into 21.3-26.3 cm (real 5.8-24.5), 8 of 9 gaps near-ties, random ranks 4th because its can stays put or vanishes (`results/dream_behaviour.csv`, DECISIONS)
- [x] Real vs dream videos of the same seeds side by side · `outputs/step8/real_vs_dream_*.gif` (4 brains, first eval seed)

## Step 8 · Headline experiment (Dec 15 to 21)
- [x] A, B rescored with the same warm-up as C · `eval/rescore_ab.py`, same 97 policy steps and last-5-frames score
- [x] Spearman A-C, A-B, B-C with bootstrap ranges · **A-C 0.58 (0.20 to 0.75)**, A-B 0.99 (0.92 to 1.00), B-C 0.55 (0.19 to 0.73)
- [x] Absolute gap reported; held-out policies checked · mean A 15.7, B 19.8, C 23.4 cm; held-out brains 2 places off each (3 -> 5, 6 -> 8)
- [x] Failure analysis: top 3 failure types · 500 dreams: can lost 141, push too weak 140, pushed away 10 (`results/headline_failures.png`)
- [x] Headline scatter figure · `results/headline.png` (distances, not success rate: success is 0% in the dream)

## Step 9 · Fix one thing (Dec 22 to 28)
- [x] One targeted fix chosen and logged in DECISIONS.md · fine-tune the 12 h model on its own 12-frame dreams (`models/finetune_rollout.py`); `notebooks/step9_rollout.ipynb`
  - **First try, lr 1e-4 (2026-12-19): not passed.** Lost cans 42 -> 13 of 100, fingertip error at 100 23.4 -> 21.0 cm, action swap 26.0 cm, but mid-push share 0.60 (needed above 0.65), and the arm melts under wild actions (random brain). Eval seeds not played (DECISIONS)
  - **Second try, lr 1e-5 (2026-12-19):** only the learning rate changes, same pass criteria. **Result (2026-12-20): all numeric criteria pass.** Mid-push share 0.72 (needed above 0.65), lost cans 42 -> 12 of 100, action swap 22.8 cm, fingertip error at 100 23.4 -> 17.0 cm, can error 10.0 -> 6.5 cm (first model below frozen, 7.3). Wild actions still blur the arm (DECISIONS)
- [x] Steps 6 to 8 rerun; before/after table · **Spearman(A, C) 0.58 -> 0.87 (95% 0.72 to 0.92)**, paired change +0.29 (+0.06 to +0.63); lost cans 141 -> 33 of 500; new weakness: the dream pushes too willingly for sac_100k (real 9th, dream 5th) (`results/before_after.png`)

## Step 10 · Ship (Dec 29 to Jan 4)
- [ ] Gradio demo on Hugging Face Spaces · `demo/app.py` works on the laptop (2026-12-20): real, dream before and dream after side by side, 10 policies x 10 starts; left: upload to a Space
- [ ] README written (result first) · first version done 2026-12-20; left: a friend reads it cold, add the demo link
- [ ] Repo pinned, resume line added, LinkedIn post

---

## Session log

Newest first. One entry per session: date, what got done, what's next, blockers.

<!-- /end-session adds entries here -->

- **2026-11-21** · Step 4 done. Reader v1 broke the brains in closed loop (ranking B Spearman 0.745, all near-ties); diagnosis on training seeds showed errors in every group compounding. v2 (3 frames) and v3 (weight decay) only moved the error around. v4 = DAgger round 1 (1,050 episodes recorded through reader v1, true state saved) gave diagnosis +10.8 cm and **ranking B Spearman 1.000** (4 of 9 gaps clear). Results in `results/`. EXPLAIN chapter 5 (diffusion) written. Next: Step 5, read DIAMOND's denoiser/U-Net code, decide how to bring it in, write the world-model dataset. Blockers: laptop memory (long background jobs get stopped; run long jobs in your own terminal).

- **2026-11-04** · Step 0 repo pushed; Step 1 done. `PusherEnv` behind the `ArmEnv` interface, fixed camera C, `envs/check_env.py` passes locally and on Kaggle CPU (headless; both EGL and OSMesa work, EGL is the default), random-episode GIF looks right. Next: Step 2, SAC on Kaggle CPU. Blockers: none.
