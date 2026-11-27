#!/usr/bin/env python3
"""Filmstrip of the final CrossTwirl policy (iteration 12000) on all six hands.

Each row is one deterministic rollout recorded with six_hand.play (300 hold steps followed
by 300 policy steps at 30 Hz) and rendered from the native visual meshes with six_hand.render.
We crop every row to the union bounding box of the hand and object across its keyframes.
"""
import json
from pathlib import Path

import imageio.v2 as iio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
SRC = Path("/tmp/qual")
ROWS = [
    ("revo3_axis_x", "Revo3", r"$-X$ roll", "stepped block"),
    ("wuji_axis_x", "Wuji", r"$-X$ roll", "die"),
    ("allegro_axis_y", "Allegro", r"$-Y$ pitch", "Rubik's cube"),
    ("shadow_axis_y", "Shadow", r"$-Y$ pitch", "corner block"),
    ("leap_world_z", "LEAP", r"$+Z$ yaw", "Rubik's cube"),
    ("sharpa_random_3d", "Sharpa", r"$SO(3)$", "brick"),
]
TIMES = [0.0, 1.5, 3.0, 4.5, 6.0]
INK = "#182d3a"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 6.6, "pdf.fonttype": 42})


def crop_box(frames, bg_tol=18, pad=10):
    bg = frames[0][2, 2].astype(int)
    mask = np.zeros(frames[0].shape[:2], bool)
    for f in frames:
        mask |= (np.abs(f.astype(int) - bg).sum(-1) > bg_tol)
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    return max(0, y0 - pad), min(mask.shape[0], y1 + pad), max(0, x0 - pad), min(mask.shape[1], x1 + pad)


rows = [r for r in ROWS if (SRC / r[0] / "replay.mp4").is_file()]
strips = []
for key, *_ in rows:
    reader = iio.get_reader(SRC / key / "replay.mp4")
    frames = [f for f in reader]
    picks = [frames[min(300 + int(t * 30), len(frames) - 1)] for t in TIMES]
    y0, y1, x0, x1 = crop_box(picks)
    h, w = y1 - y0, x1 - x0
    target = 1.45  # common aspect (w/h) per tile
    if w / h < target:
        extra = int(h * target) - w
        x0, x1 = max(0, x0 - extra // 2), min(picks[0].shape[1], x1 + extra - extra // 2)
    else:
        extra = int(w / target) - h
        y0, y1 = max(0, y0 - extra // 2), min(picks[0].shape[0], y1 + extra - extra // 2)
    strips.append([p[y0:y1, x0:x1] for p in picks])

n_r, n_c = len(strips), len(TIMES)
fig_w = 3.45
label_w = 0.5
tile_w = (fig_w - label_w) / n_c
tile_h = tile_w / 1.45
fig_h = n_r * tile_h + 0.14
fig = plt.figure(figsize=(fig_w, fig_h))
for r, ((key, hand, cmd, obj), tiles) in enumerate(zip(rows, strips)):
    for c, tile in enumerate(tiles):
        ax = fig.add_axes([(label_w + c * tile_w) / fig_w, 1 - (0.14 + (r + 1) * tile_h) / fig_h,
                           tile_w / fig_w * 0.985, tile_h / fig_h * 0.97])
        ax.imshow(tile, interpolation="lanczos")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.3); s.set_color("#c9d7de")
        if r == 0:
            ax.set_title(f"$t={TIMES[c]:.1f}$ s", fontsize=6.4, pad=1.5, color=INK)
    yc = 1 - (0.14 + (r + 0.5) * tile_h) / fig_h
    fig.text(0.02 / fig_w, yc + 0.012, hand, fontsize=6.8, fontweight="bold", color=INK, va="center")
    fig.text(0.02 / fig_w, yc - 0.035 * 6 / n_r, cmd, fontsize=6.2, color=INK, va="center")
fig.savefig(OUT / "qualitative.pdf", dpi=400)
fig.savefig(OUT / "qualitative.png", dpi=300)
info = {r[0]: json.loads((SRC / r[0] / "replay.json").read_text()) for r in rows}
(OUT / "qualitative.json").write_text(json.dumps(info, indent=1))
print("rows:", [r[0] for r in rows])
