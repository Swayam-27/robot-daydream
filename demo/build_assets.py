"""Make the web demo's videos and numbers from the stored episodes (laptop; nothing is simulated or dreamed here).

Run:  python -m demo.build_assets        then open demo/index.html in a browser
One video per (policy, start): real simulator on the left, dream on the right, with the same policy, start and state reader.
Real frames were stored for the first 10 eval seeds only, so the demo offers those 10 starts, not hand-picked ones.
Writes demo/videos/{policy}_{start}.mp4 and demo/data.js (every number on the page comes from there).
"""
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pandas as pd

OUT, STARTS, SIZE, GAP, FPS = Path("demo"), 10, 320, 8, 12
RESULTS = Path("outputs/headline_after")                        # rankings A, B and C with the final world model
PANELS = [(RESULTS, "frames_b"), (Path("outputs/ranking_c_finetuned"), "frames")]


def write_numbers() -> list[str]:
    """demo/data.js: each policy's scores per start, its averages and ranks, and the headline correlation."""
    d = pd.read_csv(RESULTS / "per_seed.csv")
    mean = d.groupby("name")[["A_cm", "C_cm"]].mean()
    rank = mean.rank().astype(int).sort_values("A_cm")
    policies = []
    for name in rank.index:
        first = d[d["name"] == name].sort_values("seed").head(STARTS)
        policies.append({"id": name, "realRank": int(rank.A_cm[name]), "dreamRank": int(rank.C_cm[name]),
                         "realMean": round(mean.A_cm[name], 1), "dreamMean": round(mean.C_cm[name], 1),
                         "start": first["start_cm"].round(1).tolist(), "real": first["B_cm"].round(1).tolist(),
                         "dream": first["C_cm"].round(1).tolist()})
    c = pd.read_csv(RESULTS / "correlations.csv").set_index("pair").loc["A-C"]
    data = {"spearman": round(c["spearman"], 2), "low": round(c["low95"], 2), "high": round(c["high95"], 2),
            "fps": FPS, "policies": policies}
    (OUT / "data.js").write_text("const DATA = " + json.dumps(data, indent=1) + ";\n", encoding="utf-8")
    print(f"data.js: {len(policies)} policies, Spearman {data['spearman']} ({data['low']} to {data['high']})")
    return list(rank.index)


def main() -> None:
    (OUT / "videos").mkdir(exist_ok=True)
    zoom = np.ones((1, SIZE // 64, SIZE // 64, 1), np.uint8)
    for name in write_numbers():
        files = [(np.load(folder / f"{name}.npz"), key) for folder, key in PANELS]
        assert np.array_equal(files[0][0]["seeds"], files[1][0]["seeds"]), "both panels must share their starts"
        real, dream = (f[key][:STARTS] for f, key in files)
        assert np.array_equal(real[:, :4], dream[:, :4]), "both panels start from the same 4 real frames"
        for s in range(STARTS):
            gap = np.zeros((real.shape[1], SIZE, GAP, 3), np.uint8)
            video = np.concatenate([np.kron(real[s], zoom), gap, np.kron(dream[s], zoom)], axis=2)
            imageio.mimwrite(OUT / "videos" / f"{name}_{s + 1}.mp4", video, fps=FPS, quality=8, macro_block_size=8,
                             output_params=["-movflags", "+faststart"])      # index first, so a browser needs one request
        print(f"{name}: {STARTS} videos", flush=True)
    files = list((OUT / "videos").glob("*.mp4"))
    print(f"{len(files)} videos, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB, {video.shape[2]}x{video.shape[1]}, {len(video)} frames")


if __name__ == "__main__":
    main()
