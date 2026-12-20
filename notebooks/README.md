# Kaggle notebooks

The notebooks only clone this repo and call its scripts; all logic is in the `.py` files.

| Notebook | What it does | Runs on |
| --- | --- | --- |
| `1_policies_and_data` | Train the SAC policies, check the recorded episodes | CPU |
| `2_state_reader` | Train the network that reads the robot's state from frames | GPU |
| `3_world_model` | Train a world model and measure how far its dreams drift | GPU |
| `4_finetune_on_dreams` | The fix: fine-tune the world model on its own dreams | GPU |
| `5_rank_policies` | Play every policy inside the dream | GPU |

They tidy up the original step-by-step notebooks, which produced the published results.
Anything that renders MuJoCo frames for the project runs on a local machine, because Kaggle's renderer draws slightly different pixels.
