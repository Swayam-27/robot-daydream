"""The Gradio demo (Hugging Face Spaces, free CPU). Shows stored videos and scores; runs no model.

Run:  cd demo && ../.venv-demo/Scripts/python app.py      (after demo/build_assets.py)
"""
from pathlib import Path

import gradio as gr
import pandas as pd

HERE = Path(__file__).parent
REPO = "https://github.com/Swayam-27/robot-daydream"
SCORES = pd.read_csv(HERE / "scores.csv")
STARTS = 10
HELD_OUT = ("sac_400k", "sac_960k_n0.8")

MEANS = SCORES.groupby("name")[["real_true_state_cm", "dream_cm"]].mean()
RANKS = MEANS.rank().astype(int).sort_values("real_true_state_cm")


def label(name: str) -> str:
    """A readable policy name: what it is, then its real rank."""
    if name == "random":
        what = "Random actions"
    elif "_n" in name:
        what = f"Best policy + action noise {name.split('_n')[1]}"
    else:
        what = f"SAC, {name[4:]} training steps"
    return f"{RANKS.loc[name, 'real_true_state_cm']}. {what}" + (" (never in training data)" if name in HELD_OUT else "")


# Browsers only start a video before the first click if it is muted
PLAY = "() => setTimeout(() => document.querySelectorAll('video').forEach(v => { v.muted = true; v.play(); }), 800)"

CHOICES = [(label(n), n) for n in RANKS.index]


def show(name: str, start: int) -> tuple[str, str]:
    """The video of one policy from one start, and how far the can ended from the goal in reality and in the dream."""
    r = SCORES[SCORES["name"] == name].iloc[int(start) - 1]                      # rows are in seed order, as in build_assets
    text = (f"| Can's distance to the goal | Real simulator | Dream |\n|---|---|---|\n"
            f"| Start: {r.start_cm:.1f} cm. At the end: | **{r.real_cm:.1f} cm** | **{r.dream_cm:.1f} cm** |")
    return str(HERE / "videos" / f"{name}_{int(start)}.mp4"), text


def ranking_table() -> pd.DataFrame:
    """Every policy's rank in reality and in the dream, over all 50 starts."""
    t = pd.DataFrame({"Policy": [label(n).split(". ", 1)[1] for n in RANKS.index], "Real rank": RANKS["real_true_state_cm"].values,
                      "Dream rank": RANKS["dream_cm"].values,
                      "Real score (cm)": MEANS.loc[RANKS.index, "real_true_state_cm"].round(1).values,
                      "Dream score (cm)": MEANS.loc[RANKS.index, "dream_cm"].round(1).values})
    return t


with gr.Blocks(title="Robot Daydream") as demo:
    gr.Markdown(f"""# Robot Daydream
A neural network learned to imagine a robot arm from video frames and motor commands. Ten robot policies then play inside that imagination, and its ranking of them matches the real simulator with a **Spearman correlation of 0.87**. [Code and write-up]({REPO})""")
    with gr.Tab("Watch"):
        with gr.Row():
            policy = gr.Dropdown(CHOICES, value=RANKS.index[0], label="Policy (number = its real rank, 1 is best)")
            start = gr.Slider(1, STARTS, value=1, step=1, label="Start position")
        gr.Markdown("The arm should push the white can onto the red goal.")
        video = gr.Video(autoplay=True, loop=True, show_label=False, height=340)
        numbers = gr.Markdown()
        gr.Markdown("Both views start from the same 4 real frames. After that, the dream is drawn entirely by the world model. The distances "
                    "are averaged over the last 5 frames. In the dream, a network reads them off the picture, so if the can has vanished the number is a guess. "
                    "In the real view the policy also sees through that network, so it does a bit worse than in the Ranking tab, where it knows the exact state.")
        for box in (policy, start):
            box.change(show, [policy, start], [video, numbers], show_progress="hidden")
        demo.load(show, [policy, start], [video, numbers], show_progress="hidden").then(None, js=PLAY)
    with gr.Tab("Ranking"):
        gr.Image(str(HERE / "ranking.png"), show_label=False, interactive=False)
        gr.Markdown("Each dot is one policy; on the dashed line, the dream would give exactly the real score. Averages over 50 start positions that were never used in training. Lower scores are better.")
        gr.Dataframe(ranking_table(), interactive=False, show_label=False)
    with gr.Tab("How it works"):
        gr.Markdown(f"""1. **World model:** a small diffusion network sees the last 4 frames and actions, and draws the next frame.
2. **State reader:** a second network turns each dreamed picture into the numbers a policy needs.
3. **Loop:** picture -> reader -> policy -> action -> world model -> next picture, up to frame 100.

**What made it work:** besides real frames, the model also practised on its *own* dreamed frames, so small drawing errors don't pile up as quickly. The [write-up]({REPO}) tells how that came about.

**Where it still fails:** try policy 9. In reality it mostly taps the can, but the dream often carries the can towards the goal, so the dream ranks it too high. With random actions (policy 10) the arm blurs.

**Limits:** one task, in a simulator, with 10 policies and one training run per setting. The videos here are stored recordings; nothing is computed live.""")

if __name__ == "__main__":
    demo.launch()
