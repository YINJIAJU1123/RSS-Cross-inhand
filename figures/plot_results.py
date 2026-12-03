#!/usr/bin/env python3
"""Render the results strip (Fig. 4) from results.json.

(a) OmniWhirl scaling across all three rotation axes (-X, -Y, +Z) on seen and unseen shapes,
(b) Single-hand specialist -> OmniWhirl shift per hand on Seen-30 vs. Unseen-38,
(c) Unseen-38 success by task (Single-hand specialists vs. OmniWhirl).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent
R = json.loads((OUT / "results.json").read_text())

TEAL, ORANGE = "#087765", "#ad501e"
SKY, RED, MINT = "#60C1E5", "#E00000", "#4ADD82"
SKY_TXT, RED_TXT, MINT_TXT = "#228AB2", "#C80000", "#1E9E52"
CREAM, AMBER = "#FFF2A5", "#EE6200"
CREAM_EDGE, AMBER_EDGE = "#B89A1C", "#B84B00"
INK, GREY = "#182d3a", "#8a99a3"
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.2,
    "axes.titlesize": 7.6,
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.0,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.5,
    "ytick.major.size": 2.2,
    "xtick.major.size": 2.2,
    "ytick.major.width": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})
NAMES = {"revo3": "Revo3", "leap": "LEAP", "allegro": "Allegro", "wuji": "Wuji", "shadow": "Shadow", "sharpa": "Sharpa"}

fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.94), gridspec_kw={"width_ratios": [1.26, 1.0, 1.0], "wspace": 0.40})

# ---------------- (a) scaling across -X, -Y, +Z ----------------
ax = axes[0]
pts = R["scaling"]
series = [
    ("s30_x", r"Seen $-X$", SKY, SKY_TXT, "-"),
    ("s30_y", r"Seen $-Y$", RED, RED_TXT, "-"),
    ("s30_z", r"Seen $+Z$", MINT, MINT_TXT, "-"),
    ("u38_x", r"Unseen $-X$", SKY, SKY_TXT, "--"),
    ("u38_y", r"Unseen $-Y$", RED, RED_TXT, "--"),
    ("u38_z", r"Unseen $+Z$", MINT, MINT_TXT, "--"),
]
for key, lab, col, _, ls in series:
    xy = [(p["transitions_B"], p[key], p["repeats"]) for p in pts if key in p]
    ax.plot([a for a, _, _ in xy], [b for _, b, _ in xy], ls, color=col, lw=1.25, zorder=2)
    for a, b, r in xy:
        ax.plot(a, b, "o", ms=2.15 if r == 50 else 1.7, mfc=col if r == 50 else "white", mec=col, mew=0.65, zorder=3)

nudge = {"s30_x": 2.0, "s30_y": 0.4, "s30_z": -1.5, "u38_x": 2.4, "u38_y": -2.4, "u38_z": 0.0}
for key, lab, _, tcol, _ in series:
    last = [p for p in pts if key in p][-1]
    ax.text(last["transitions_B"] + 0.08, last[key] + nudge[key], lab, color=tcol, fontsize=5.9, va="center")

ax.set_xlim(0, 4.45)
ax.set_xticks([0, 1, 2, 3])
ax.set_ylim(0, 100)
ax.set_xlabel("Training transitions (billions)")
ax.set_ylabel("Full-turn success (%)")
ax.set_title(r"(a) OmniWhirl scaling ($-X$, $-Y$, $+Z$)", loc="left", pad=3)
ax.grid(axis="y", lw=0.35, color="#dfe6ea")
ax.text(0.97, 0.04, "solid: Seen-30   dashed: Unseen-38\nfilled / hollow: 50 / 10 random starts", transform=ax.transAxes, va="bottom", ha="right", fontsize=5.2, color=GREY)

# ---------------- (b) specialist -> OmniWhirl (best converged) ----------------
ax = axes[1]
ph = R["per_hand"]


def seen(r):
    return (r["s30_axis_x_360"] + r["s30_axis_y_360"] + r["s30_world_z_360"]) / 3


def unseen(r):
    return (r["u38_axis_x_360"] + r["u38_axis_y_360"] + r["u38_world_z_360"]) / 3


hands = R["hands"]
# (dx, dy, ha, va) relative to each hand's OmniWhirl dot
label_pos = {
    "revo3": (0.6, -0.5, "left", "top"),
    "leap": (-0.8, 0.2, "right", "center"),
    "allegro": (-0.4, 1.15, "left", "bottom"),
    "wuji": (0.0, 1.15, "center", "bottom"),
    "shadow": (-0.25, 1.05, "center", "bottom"),
    "sharpa": (0.7, 1.15, "right", "bottom"),
}
sx, sy, gx, gy = [], [], [], []
for h in hands:
    s, g = ph["spec_10k"][h], ph["found_12k"][h]
    x0, y0, x1, y1 = seen(s), unseen(s), seen(g), unseen(g)
    sx.append(x0); sy.append(y0); gx.append(x1); gy.append(y1)
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.65, mutation_scale=6, shrinkA=2.3, shrinkB=2.5), zorder=2)
    ax.plot(x0, y0, "o", ms=3.3, mfc="white", mec=ORANGE, mew=0.9, zorder=3)
    ax.plot(x1, y1, "o", ms=3.4, color=TEAL, zorder=4)
    dx, dy, ha, va = label_pos[h]
    ax.text(x1 + dx, y1 + dy, NAMES[h], fontsize=5.9, color=INK, ha=ha, va=va)
mx0, my0, mx1, my1 = sum(sx) / len(sx), sum(sy) / len(sy), sum(gx) / len(gx), sum(gy) / len(gy)
mean_arrow = ax.annotate("", xy=(mx1, my1), xytext=(mx0, my0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.05, mutation_scale=7.5, shrinkA=3.2, shrinkB=3.6), zorder=5)
mean_arrow.arrow_patch.set_path_effects([pe.Stroke(linewidth=2.2, foreground="white"), pe.Normal()])
ax.plot(mx0, my0, "*", ms=6.2, mfc="white", mec=ORANGE, mew=0.9, zorder=6, path_effects=[pe.Stroke(linewidth=1.8, foreground="white"), pe.Normal()])
ax.plot(mx1, my1, "*", ms=6.4, color=TEAL, zorder=7, path_effects=[pe.Stroke(linewidth=1.6, foreground="white"), pe.Normal()])
ax.text(mx1 + 0.75, my1 - 0.85, "Mean", fontsize=6.0, color=INK, fontweight="bold")
ax.set_xlabel("Seen-30 3-axis full turn (%)")
ax.set_ylabel("Unseen-38 3-axis full turn (%)")
ax.set_title(r"(b) Specialist $\rightarrow$ OmniWhirl", loc="left", pad=3)
ax.set_xlim(73.5, 93.4)
ax.set_ylim(33.5, 63.0)
ax.grid(lw=0.35, color="#dfe6ea")
ax.text(0.97, 0.04, r"$\nearrow$ Better on both", transform=ax.transAxes, ha="right", va="bottom", fontsize=5.5, color=TEAL, style="italic")
ax.legend(handles=[
    Line2D([], [], marker="o", ls="", mfc="white", mec=ORANGE, mew=0.9, ms=3.5, label="Single-hand specialist"),
    Line2D([], [], marker="o", ls="", color=TEAL, ms=3.5, label="OmniWhirl (ours)"),
    Line2D([], [], marker="*", ls="-", color=INK, lw=0.95, mfc=INK, mec=INK, ms=4.8, label="Six-hand mean"),
], loc="upper left", frameon=False, borderaxespad=0.1, handlelength=1.4, handletextpad=0.35, labelspacing=0.28, fontsize=5.6)

# ---------------- (c) Unseen-38 gains by task ----------------
ax = axes[2]
ms, mg = R["macro"]["spec_10k"], R["macro"]["found_12k"]
metrics = [
    (r"$-X$" "\nFT", ms["u38_axis_x_360"], mg["u38_axis_x_360"]),
    (r"$-Y$" "\nFT", ms["u38_axis_y_360"], mg["u38_axis_y_360"]),
    (r"$+Z$" "\nFT", ms["u38_world_z_360"], mg["u38_world_z_360"]),
    (r"$90^\circ$" "\nturn",
     (ms["u38_axis_x_90"] + ms["u38_axis_y_90"] + ms["u38_world_z_90"]) / 3,
     (mg["u38_axis_x_90"] + mg["u38_axis_y_90"] + mg["u38_world_z_90"]) / 3),
    ("Chain",
     (ms["u38_ch_negx"] + ms["u38_ch_negy"]) / 2,
     (mg["u38_ch_negx"] + mg["u38_ch_negy"]) / 2),
]
w = 0.36
xs = list(range(len(metrics)))
spec = [m[1] for m in metrics]
gen = [m[2] for m in metrics]
ax.bar([x - w / 2 for x in xs], spec, w, color=CREAM, edgecolor=CREAM_EDGE, lw=0.75, label="Single-hand specialists")
ax.bar([x + w / 2 for x in xs], gen, w, color=AMBER, edgecolor=AMBER_EDGE, lw=0.6, label="OmniWhirl (ours)")
for x, s_val, g_val in zip(xs, spec, gen):
    diff = round(g_val, 1) - round(s_val, 1)
    ax.text(x + w / 2, g_val + 1.4, f"+{diff:.1f}", ha="center", va="bottom", fontsize=5.6, color=AMBER_EDGE, fontweight="bold")
ax.set_xticks(xs)
ax.set_xticklabels([m[0] for m in metrics], fontsize=6.4)
ax.set_ylabel("Unseen-38 success (%)")
ax.set_ylim(0, 86)
ax.set_title("(c) Unseen-38 gains over specialists", loc="left", pad=3)
ax.grid(axis="y", lw=0.35, color="#dfe6ea")
ax.legend(loc="upper left", frameon=False, borderaxespad=0.1, handlelength=1.15, ncol=1, fontsize=5.7)

fig.savefig(OUT / "results.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT / "results.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
print("wrote results.pdf")
