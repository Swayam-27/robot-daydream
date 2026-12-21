"""Make the demo's videos and score table from the stored episodes (laptop; nothing is simulated or dreamed here).

Run:  .venv-demo/Scripts/python -m demo.build_assets
One video per (policy, start): real simulator | dream, with the same policy, start and state reader. Real frames were stored for the first 10 eval seeds only, so the demo offers those 10 starts, not hand-picked ones.
Writes demo/videos/{policy}_{start}.mp4, demo/scores.csv and demo/ranking.png.
"""
import shutil
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

OUT, STARTS, SIZE, GAP, BAR, FPS = Path("demo"), 10, 320, 8, 32, 12
PANELS = {"Real simulator": ("outputs/headline_after", "frames_b"), "Dream": ("outputs/ranking_c_finetuned", "frames")}


def title_bar(width: int) -> np.ndarray:
    """The strip above the pictures that names each panel."""
    img = Image.new("RGB", (width, BAR), "black"); draw = ImageDraw.Draw(img); font = ImageFont.load_default(size=17)
    for i, name in enumerate(PANELS):
        draw.text((i * (SIZE + GAP) + SIZE // 2, BAR // 2), name, fill="white", font=font, anchor="mm")
    return np.asarray(img)


def main() -> None:
    (OUT / "videos").mkdir(exist_ok=True)
    scores = pd.read_csv("outputs/headline_after/per_seed.csv").drop(columns="type")
    scores = scores.rename(columns={"C_cm": "dream_cm", "B_cm": "real_cm", "A_cm": "real_true_state_cm"})
    scores.round(2).to_csv(OUT / "scores.csv", index=False)
    shutil.copy("outputs/headline_after/headline.png", OUT / "ranking.png")

    width = len(PANELS) * SIZE + (len(PANELS) - 1) * GAP; bar, zoom = title_bar(width), np.ones((1, SIZE // 64, SIZE // 64, 1), np.uint8)
    for name in scores["name"].unique():
        files = [(np.load(f"{folder}/{name}.npz"), key) for folder, key in PANELS.values()]
        assert all(np.array_equal(f["seeds"], files[0][0]["seeds"]) for f, _ in files), "the panels must share their starts"
        clips = [f[key][:STARTS] for f, key in files]
        assert all(np.array_equal(c[:, :4], clips[0][:, :4]) for c in clips), "all panels start from the same 4 real frames"
        for s in range(STARTS):
            video = np.zeros((clips[0].shape[1], BAR + SIZE, width, 3), np.uint8); video[:, :BAR] = bar
            for i, c in enumerate(clips):
                video[:, BAR:, i * (SIZE + GAP):i * (SIZE + GAP) + SIZE] = np.kron(c[s], zoom)
            imageio.mimwrite(OUT / "videos" / f"{name}_{s + 1}.mp4", video, fps=FPS, quality=8, macro_block_size=8)
        print(f"{name}: {STARTS} videos", flush=True)
    mb = sum(p.stat().st_size for p in (OUT / "videos").glob("*.mp4")) / 1e6
    print(f"{len(list((OUT / 'videos').glob('*.mp4')))} videos, {mb:.1f} MB, each {video.shape[2]}x{video.shape[1]}, {len(video) / FPS:.1f} s")


if __name__ == "__main__":
    main()
