# Results

Every file is produced by a script, never edited by hand. "Brain" means one of the 10 policies.

## Main results

| File | Made by | What it is |
| --- | --- | --- |
| `dream_compare.png` | `eval/compare_dreams.py` | Drift of all 9 world-model settings on the same 100 validation episodes |
| `before_after.csv/.png` | `eval/before_after.py` | **The main result**: Spearman A-C 0.58 -> 0.87 (95% 0.72 to 0.92), paired change +0.29 (+0.06 to +0.63), gaps and failure counts |
| `real_vs_dream_sac_960k.gif` | `eval/headline.py` | Real simulator and fine-tuned dream side by side, best policy, first eval seed |
| `headline_after_failures.png` | `eval/headline.py` | One example of each failure type after the fix (real above, dream below) |

## Details

In [`details/`](details).

| File | Made by | What it is |
| --- | --- | --- |
| `checkpoint_measure_1m.csv/.png` | `policies/measure_checkpoints.py` | Pushing skill of all 50 SAC checkpoints (1M-step run), 20 training seeds |
| `pool_screen.csv` | `policies/pool.py` | The 10 pool brains on 50 training seeds, with near-tie check |
| `pass_mark_sheet.png` | `policies/pass_mark_sheet.py` | Final frames by distance, used to choose the 3 cm pass mark |
| `real_scores.csv` | `policies/score.py` | **Ranking A**: the 10 brains on the 50 eval seeds (mean distance, rank, success rate) |
| `real_scores_per_seed.csv` | `policies/score.py` | Every brain x every eval seed |
| `episodes.csv` | `data/record.py` | Index of the 2,000-episode dataset (brain, seed, split, final distance) |
| `episodes_dagger.csv` | `data/record_dagger.py` | Index of the 1,050 DAgger episodes (brains playing through reader v1; brain, seed, split, final distance, reader can error) |
| `reader_v{1..4}_train_log.csv` | `models/train_reader.py` | Train/val loss and per-group errors per epoch for each state reader |
| `reader_v{1..4}_val_errors.csv` | `models/train_reader.py` | Best checkpoint's validation errors per group, in real units |
| `reader_v4_pred_vs_true.png` | `models/train_reader.py` | Reader v4 predictions vs truth on validation (can x, can y, joint 0 speed) |
| `reader_diagnosis{,_v2,_v3,_v4}.csv` | `eval/reader_diagnosis.py` | sac_960k on 50 TRAINING seeds, one group of the reader's numbers at a time (v1 has no suffix) |
| `ranking_b{,_v2,_v3,_v4}.csv` | `eval/ranking_b.py` | **Ranking B** per reader: the 10 brains on the 50 eval seeds seeing the reader's estimates, with rank A and change. v4 (DAgger): Spearman(A, B) = 1.000 |
| `ranking_b{,_v2,_v3,_v4}_per_seed.csv` | `eval/ranking_b.py` | Every brain x every eval seed, per reader |
| `world_model_v1_eval_log.csv` | `models/train_world_model.py` | World model v1 (Kaggle T4, 3 h, 32,202 steps): val loss and one-step pixel errors every 2,000 steps, whole image and moving pixels, vs copy-last-frame |
| `world_model_v1_samples_step{02000,32000}.png` | `models/train_world_model.py` | Same 8 validation examples at step 2,000 and 32,000: newest context, real next frame, prediction, error x4 |
| `world_model_v1_contact_check.csv/.png` | `eval/contact_check.py` | World model v1 one-step error on 128 validation steps where the can moved > 1 mm (contact) vs 128 where it did not, next to copy-last-frame; grid of the biggest pushes |
| `dream_scores.csv`, `dream_scores_per_seed.csv` | `eval/ranking_c.py` | **Ranking C**: the 10 brains on the 50 eval seeds inside the dream (12 h no-aug model, reader v4). Spearman(A, C) = 0.576 (A and B not yet rescored with the same warm start) |
| `dream_behaviour.csv/.png` | `eval/dream_behaviour.py` | What each brain does in its dreams: start, closest approach, can movement, lost cans, score with and without a visible can |
| `headline.csv/.png`, `headline_correlations.csv`, `headline_per_seed.csv` | `eval/headline.py` | Before the fix: A, B and C with the same start and score; Spearman A-C 0.58 (95% 0.20 to 0.75), A-B 0.99, B-C 0.55 |
| `headline_failures.csv/.png` | `eval/headline.py` | Failure types over the 500 dreams, and one example of each (real above, dream below) |
| `finetune_lr1e-4_eval_log.csv` | `models/finetune_rollout.py` | Fine-tuning, first attempt: scores of 15-frame validation dreams every 1,000 steps |
| `finetune_lr1e-5_eval_log.csv` | `models/finetune_rollout.py` | Fine-tuning, final model: the same scores |
| `headline_after.csv`, `headline_after_correlations.csv`, `headline_after_per_seed.csv`, `headline_after_failures.csv` | `eval/headline.py` | The same tables after the fix |
