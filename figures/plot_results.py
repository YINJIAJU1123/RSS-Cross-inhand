#!/usr/bin/env python3
"""Render the results strip (Fig. results) from results.json.

(a) Generalist scaling with transitions, (b) per-hand specialist -> generalist shift at
identical per-hand experience (460.8 M transitions/hand), (c) per-hand drop rates.
Run with any Python that has matplotlib (e.g. ~/.cache/paperfig-venv/bin/python).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent
R = json.loads((OUT / "results.json").read_text())

TEAL, ORANGE, BLUE, VIOLET, INK, GREY = "#087765", "#ad501e", "#275f87", "#654b80", "#182d3a", "#8a99a3"
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.2,
    "axes.titlesize": 7.6,
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.1,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})
NAMES = {"revo3": "Revo3", "leap": "LEAP", "allegro": "Allegro", "wuji": "Wuji", "shadow": "Shadow", "sharpa": "Sharpa"}

fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.92), gridspec_kw={"width_ratios": [1.25, 1.0, 1.0], "wspace": 0.36})

# ---------------- (a) scaling ----------------
ax = axes[0]
pts = R["scaling"]
xs = [p["transitions_B"] for p in pts]
series = [
    ("s30_x", r"Seen $-X$ full turn", TEAL, "-"),
    ("s30_z", r"Seen $+Z$ full turn", BLUE, "-"),
    ("s30_chain", "Seen 3-stage chain", VIOLET, "-"),
    ("u38_x", r"Unseen-38 $-X$", TEAL, "--"),
    ("u38_z", r"Unseen-38 $+Z$", BLUE, "--"),
]
for key, lab, col, ls in series:
    xy = [(p["transitions_B"], p[key], p["repeats"]) for p in pts if key in p]
    ax.plot([a for a, _, _ in xy], [b for _, b, _ in xy], ls, color=col, lw=1.05, label=lab, zorder=2)
    for a, b, r in xy:
        ax.plot(a, b, "o", ms=2.1 if r == 50 else 1.7, mfc=col if r == 50 else "white", mec=col, mew=0.6, zorder=3)
short = {"s30_x": r"Seen $-X$", "s30_z": r"Seen $+Z$", "s30_chain": "Seen chain", "u38_x": r"Unseen $-X$", "u38_z": r"Unseen $+Z$"}
nudge = {"s30_x": 2.5, "s30_z": -3.5, "s30_chain": 1.5, "u38_x": 0.0, "u38_z": 0.0}
for key, lab, col, ls in series:
    last = [p for p in pts if key in p][-1]
    ax.text(last["transitions_B"] + 0.08, last[key] + nudge[key], short[key], color=col, fontsize=6.0, va="center")
ax.set_xlim(0, 4.35)
ax.set_xticks([0, 1, 2, 3])
ax.set_ylim(0, 100)
ax.set_xlabel("Training transitions (billions)")
ax.set_ylabel("Success rate (%)")
ax.set_title("(a) One policy, six hands: scaling", loc="left", pad=3)
ax.grid(axis="y", lw=0.35, color="#dfe6ea")
ax.text(0.97, 0.05, "dashed: unseen shapes\nfilled marker: 50 starts/cell\nhollow marker: 10 starts/cell", transform=ax.transAxes, va="bottom", ha="right", fontsize=5.4, color=GREY)

# ---------------- (b) specialist -> generalist ----------------
ax = axes[1]
ph = R["per_hand"]


def seen(r):
    return (r["s30_axis_x_360"] + r["s30_axis_y_360"] + r["s30_world_z_360"]) / 3


def unseen(r):
    return (r["u38_axis_x_360"] + r["u38_axis_y_360"] + r["u38_world_z_360"]) / 3


hands = R["hands"]
offsets = {"revo3": (0.5, -1.6), "leap": (0.55, -0.4), "allegro": (-0.9, -2.6), "wuji": (0.55, 0.6), "shadow": (0.5, -1.8), "sharpa": (-2.5, 1.3)}
sx, sy, gx, gy = [], [], [], []
for h in hands:
    s, g = ph["spec_10k"][h], ph["found_10k"][h]
    x0, y0, x1, y1 = seen(s), unseen(s), seen(g), unseen(g)
    sx.append(x0); sy.append(y0); gx.append(x1); gy.append(y1)
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.6, mutation_scale=6, shrinkA=2.2, shrinkB=2.4))
    ax.plot(x0, y0, "o", ms=3.4, mfc="white", mec=ORANGE, mew=0.9, zorder=3)
    ax.plot(x1, y1, "o", ms=3.4, color=TEAL, zorder=4)
    dx, dy = offsets[h]
    ax.text(x1 + dx, y1 + dy, NAMES[h], fontsize=6.0, color=INK)
mx0, my0, mx1, my1 = sum(sx) / len(sx), sum(sy) / len(sy), sum(gx) / len(gx), sum(gy) / len(gy)
m12x = sum(seen(ph["found_12k"][h]) for h in hands) / len(hands)
m12y = sum(unseen(ph["found_12k"][h]) for h in hands) / len(hands)
ax.annotate("", xy=(mx1, my1), xytext=(mx0, my0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.95, mutation_scale=7, shrinkA=3, shrinkB=3.4))
ax.plot(mx0, my0, "*", ms=6.2, mfc="white", mec=ORANGE, mew=0.9, zorder=5)
ax.plot(mx1, my1, "*", ms=6.2, color=TEAL, zorder=6)
ax.plot(m12x, m12y, "D", ms=3.5, color=BLUE, zorder=6)
ax.text(mx1 - 3.3, my1 - 1.1, "mean", fontsize=6.0, color=INK, style="italic")
ax.set_xlabel("Seen-30 full turn, 3-axis mean (%)")
ax.set_ylabel(r"Unseen-38 full turn (%)")
ax.set_title("(b) Specialist $\\rightarrow$ KinDex (461 M/hand)", loc="left", pad=3)
ax.set_xlim(75, 93)
ax.set_ylim(33, 63)
ax.grid(lw=0.35, color="#dfe6ea")
ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=ORANGE, mew=0.9, ms=3.5, label="Specialist (461 M/hand)"),
                   Line2D([], [], marker="o", ls="", color=TEAL, ms=3.5, label="KinDex (461 M/hand)"),
                   Line2D([], [], marker="D", ls="", color=BLUE, ms=3.2, label="KinDex mean (553 M)")],
          loc="upper left", frameon=False, borderaxespad=0.1, handletextpad=0.25, fontsize=5.6)

# ---------------- (c) unseen drop rates ----------------
ax = axes[2]
allh = R["hands"]
w = 0.26
xs = list(range(len(allh) + 1))
spec = [ph["spec_10k"][h]["u38_drop"] for h in allh] + [R["macro"]["spec_10k"]["u38_drop"]]
gen10 = [ph["found_10k"][h]["u38_drop"] for h in allh] + [R["macro"]["found_10k"]["u38_drop"]]
gen12 = [ph["found_12k"][h]["u38_drop"] for h in allh] + [R["macro"]["found_12k"]["u38_drop"]]
ax.bar([x - w for x in xs], spec, w, color="white", edgecolor=ORANGE, lw=0.8, label="Specialist (461 M)", hatch="////")
ax.bar(xs, gen10, w, color=TEAL, lw=0, label="KinDex (461 M)")
ax.bar([x + w for x in xs], gen12, w, color=BLUE, lw=0, label="KinDex (553 M)")
ax.text(xs[-1] - w - 0.06, spec[-1] + 0.5, f"{spec[-1]:.1f}", ha="center", va="bottom", fontsize=5.3, color=ORANGE)
ax.text(xs[-1] + w + 0.18, gen12[-1] + 0.4, f"{gen12[-1]:.1f}", ha="center", va="bottom", fontsize=5.3, color=BLUE, fontweight="bold")
ax.set_xticks(xs)
ax.set_xticklabels([NAMES[h] for h in allh] + ["Mean"], rotation=30, ha="right")
ax.get_xticklabels()[-1].set_fontweight("bold")
ax.set_ylabel("Unseen-38 drop rate (%)")
ax.set_ylim(0, 33)
ax.set_title("(c) Fewer unseen drops on 5 of 6 hands", loc="left", pad=3)
ax.grid(axis="y", lw=0.35, color="#dfe6ea")
ax.legend(loc="upper right", frameon=False, borderaxespad=0.1, handlelength=1.1, ncol=1, fontsize=5.6)

fig.savefig(OUT / "results.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT / "results.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
print("wrote results.pdf")
