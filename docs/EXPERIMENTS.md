# Experiments

What was tried, what happened and what it showed. One thing changed at a time, every model was judged on validation episodes, and the 50 evaluation start positions were kept out of all training and tuning.

**Words used here**

- **Brain:** one of the 10 policies.
- **Ranking A:** real simulator, true state. **Ranking B:** real simulator, seen through the state reader. **Ranking C:** the dream, seen through the state reader.
- **Frozen:** a baseline that assumes nothing ever moves.

## 1. State reader

The reader turns the last frames into the 23 numbers a policy needs. The error on stored frames was about the same for the first three versions, so they were judged by how much worse the best brain plays when it sees through them (50 training seeds).

| Version | Change | Extra distance from the goal | Outcome |
| --- | --- | --- | --- |
| v1 | 2 stacked frames | +13.0 cm | Small errors add up while playing |
| v2 | 3 stacked frames | +17.2 cm | Rejected |
| v3 | v1 + weight decay 0.05 | +16.2 cm | Rejected |
| **v4** | v1 + 1,050 episodes played through reader v1 (DAgger) | **+10.8 cm** | Used everywhere |

**Learned:** the reader had only seen poses reached by brains that know the true state. Tuning the training only moved the errors around; showing it the poses it causes itself helped. With v4, ranking B has the same order as ranking A, although the scores are compressed and 5 of the 9 neighbouring gaps are near-ties.

## 2. World model

Each model dreams the same 100 validation episodes from one real frame, with the recorded actions. "Fingertip" and "can" are position errors at frame 100, read off the dream by the state reader; when the can has vanished, its position is a guess. Frozen scores 59.8 cm and 7.3 cm.

| Model | Change | Fingertip | Can | Can lost for good |
| --- | --- | --- | --- | --- |
| `v1` | Noise added to the context frames | 46.3 cm | 12.5 cm | 38 of 100 |
| `v1_noaug` | No context noise | 27.2 cm | 10.6 cm | 24 |
| `v1_noaug_long` | 12 h of training instead of 3 | 23.4 cm | 10.0 cm | 42 |
| `v1_noaug_contact` | Pushing steps shown 3x as often | 48.6 cm | 8.4 cm | 0, but the arm barely moves |
| `v1_noaug_push` | 999 extra pushing episodes | 34.7 cm | 8.5 cm | 0, but the arm freezes at the can |
| `v1_noaug_zoom` | Second, zoomed camera | 48.6 cm | 9.1 cm | 0, but the arm stays at its start |
| `v1_rollout` | 12 h model fine-tuned on its own dreams, lr 1e-4 | 21.0 cm | 7.4 cm | 13 |
| **`v1_rollout_lr1e5`** | The same with lr 1e-5 | **17.0 cm** | **6.5 cm** | **12** |

**Learned**

- Context noise did not help against drift here, unlike in GameNGen. Telling the trained model about noise at dream time (`dream_v1_aug03`) made little difference at frame 100.
- Longer training improved the arm but not the can. The can is about 8 pixels, so the training error hardly notices it.
- "0 lost cans" looked like success three times, until the frames showed that the arm had stopped. Every result since is also checked by eye.
- Started in the middle of a push, the 12 h model already dreamed 0.65 of the true push, so drift before contact was the bigger problem. That led to fine-tuning on its own dreams.

## 3. Ranking the brains

Before fine-tuning was started, its pass marks were fixed: a mid-push share above 0.65, fewer than 42 lost cans, an arm that still follows the actions, and frames that look right.

| | Mid-push share | Lost cans | Fingertip | Verdict |
| --- | --- | --- | --- | --- |
| First try, lr 1e-4 | 0.60 | 13 | 21.0 cm | Failed the first mark; not ranked |
| Second try, lr 1e-5 | 0.72 | 12 | 17.0 cm | Met every numeric mark; ranked once |

By eye, the second try looked right for skilled brains, while wild motion still blurred the arm. Its gain in mid-push share over the 12 h model is within noise; the drop in lost cans is not.

| | Before | After |
| --- | --- | --- |
| **Spearman, A vs C** (95% range over start positions) | 0.58 (0.20 to 0.75) | **0.87 (0.72 to 0.92)** |
| Spearman, A vs B | 0.99 | 0.99 |
| Mean gap between dream and real score | 8.2 cm | 4.9 cm |

The paired change is +0.29 (+0.06 to +0.63).

**Still open**

- The dream now pushes too willingly. In 111 of 500 dreams (50 before) the can comes closer although it hardly does in reality. This hits `sac_100k` most: really 9th, dreamed 5th.
- This check was added after seeing the result; the failure types in `eval/headline.py` were fixed beforehand.
- One training run per setting, 10 brains, one task.
