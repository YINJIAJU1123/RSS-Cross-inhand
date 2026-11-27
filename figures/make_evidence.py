"""Reproduce the early v7 training diagnostic from a fixed snapshot of logged scalars.

Use --log to regenerate the anonymized CSV from the resumed rank-0 log.
The default reads the distributed CSV and rebuilds the vector PDF and PNG.
"""
import argparse
import csv
from pathlib import Path
import re
import subprocess

import matplotlib as mpl
mpl.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

HERE = Path(__file__).resolve().parent
CSV = HERE / "evidence-training.csv"
HANDS = ["revo3", "leap", "allegro", "wuji", "shadow", "sharpa"]
MODES = ["x", "y", "z", "3d"]
LABELS = ["X", "Y", "Z", "Random 3D"]
COLORS = ["#21628b", "#cc631e", "#018375", "#815b96"]
FIRST, LAST = 500, 689


def extract(log):
    chunks = re.split(r"Learning iteration (\d+)/20000", log.read_text())[1:]
    records = []
    keys = [f"Task/consec_{m}" for m in MODES]
    keys += [f"Hand/{h}/consec_{m}" for h in HANDS for m in MODES]
    keys += ["Task/drop_rate", *[f"Task/mode_{m}_frac" for m in MODES]]
    for label, text in zip(chunks[::2], chunks[1::2], strict=True):
        iteration = int(label)
        if not FIRST <= iteration <= LAST:
            continue
        row = {"iteration": iteration}
        metrics = dict(re.findall(r"^\s*(?:\x1b\[[0-9;]*m)?(Hand/[^:\n]+|Task/[^:\n]+):\s*([-\d.]+)\s*$", text, re.M))
        for key in keys:
            row[key] = metrics[key]
        records.append(row)
    if [r["iteration"] for r in records] != list(range(FIRST, LAST + 1)):
        raise ValueError("Missing or duplicate iteration in the selected run segment")
    with CSV.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def plot():
    with CSV.open() as stream:
        data = list(csv.DictReader(stream))
    if [int(r["iteration"]) for r in data] != list(range(FIRST, LAST + 1)):
        raise ValueError("Training CSV does not cover the expected interval")
    values = lambda key: np.array([float(row[key]) for row in data])
    mpl.rcParams.update({
        "pgf.texsystem": "pdflatex",
        "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{helvet}\pagestyle{empty}\renewcommand{\familydefault}{\sfdefault}",
        "pgf.rcfonts": False, "font.family": "sans-serif",
        "font.size": 8, "axes.linewidth": 0.45, "axes.edgecolor": "#566777",
        "text.color": "#1d2b3a", "axes.labelcolor": "#1d2b3a",
        "xtick.color": "#415264", "ytick.color": "#415264",
    })
    fig = plt.figure(figsize=(7.03, 2.30))
    a = fig.add_axes([0.064, 0.23, 0.45, 0.57])
    b = fig.add_axes([0.635, 0.22, 0.355, 0.58])
    fig.text(0.007, 0.937, r"\textbf{a}", fontsize=11)
    fig.text(0.035, 0.937, "Training after resumption", fontsize=10)
    fig.text(0.556, 0.937, r"\textbf{b}", fontsize=11)
    fig.text(0.585, 0.937, "Final 20 logged updates", fontsize=10)
    centers = values("iteration").reshape(-1, 10).mean(axis=1)
    styles = ["-", "-", "--", ":"]
    for mode, label, color, style in zip(MODES, LABELS, COLORS, styles, strict=True):
        y = values(f"Task/consec_{mode}").reshape(-1, 10).mean(axis=1)
        a.plot(centers, y, color=color, ls=style, lw=1.6, label=label)
    a.axvspan(670, 689, color="#e9edf2", lw=0, zorder=-2)
    a.set_xlim(FIRST, LAST)
    a.set_ylim(0, 0.53)
    a.set_xticks([500, 550, 600, 650, 689])
    a.set_yticks([0, 0.2, 0.4])
    a.grid(axis="y", color="#d2dce1", lw=0.45, zorder=0)
    a.spines[["top", "right"]].set_visible(False)
    a.set_xlabel("PPO iteration", labelpad=2)
    a.set_ylabel("Goals per episode", labelpad=2)
    a.tick_params(length=2)
    a.legend(ncol=4, loc="upper left", bbox_to_anchor=(-0.013, 1.225),
             frameon=False, fontsize=7.5, handlelength=1.25, handletextpad=0.34,
             borderaxespad=0, columnspacing=0.69)
    matrix = np.array([[values(f"Hand/{hand}/consec_{mode}")[-20:].mean()
                        for mode in MODES] for hand in HANDS])
    colors = LinearSegmentedColormap.from_list("navy", ["#f3f6f8", "#b7d5df", "#6297ab", "#1d506b"])
    b.imshow(matrix, aspect="auto", cmap=colors, vmin=0, vmax=0.62)
    b.set_xticks(range(4), ["X", "Y", "Z", "3D"])
    b.set_yticks(range(6), ["Revo3", "LEAP", "Allegro", "Wuji", "Shadow", "Sharpa"])
    b.tick_params(length=0, pad=2.5)
    b.spines[:].set_visible(False)
    for i, line in enumerate(matrix):
        for j, value in enumerate(line):
            b.text(j, i, f"{value:.2f}", ha="center", va="center",
                   fontsize=7.2, color="white" if value > 0.42 else "#153346")
    fig.savefig(HERE / "evidence.pdf", transparent=False)
    subprocess.run(["pdftoppm", "-png", "-singlefile", "-r", "240",
                    str(HERE / "evidence.pdf"), str(HERE / "evidence")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.log:
        extract(args.log)
    plot()
