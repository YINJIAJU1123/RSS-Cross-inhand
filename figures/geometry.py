"""Render the analytic palm-axis shaping diagram, independently of training data.

Run `python geometry.py` with NumPy, Matplotlib, pdflatex, and pdftoppm.
Reward definition: six_hand/env.py, _get_rewards (v7).
"""
from pathlib import Path
import subprocess

import matplotlib as mpl
mpl.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon
import numpy as np

OUT = Path(__file__).resolve().parent
mpl.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
    "pgf.preamble": r"\usepackage{helvet}\renewcommand{\sfdefault}{phv}\usepackage{amsmath}",
    "font.family": "sans-serif", "font.size": 8.4, "axes.linewidth": 0.55,
    "xtick.major.size": 2.4, "ytick.major.size": 2.4,
})
INK, MUTED = "#19323c", "#4d626b"
TEAL, ORANGE = "#00786f", "#af4c25"
FACES = ["#b3c7cd", "#d1e1e4", "#e5eef0"]
PALM_AXIS = np.array([1., 0., 0.])
# An orthographic camera above and to the side reveals all relevant faces.
CAM = np.array([0.41, -0.86, 0.30])
CAM /= np.linalg.norm(CAM)
RIGHT = np.cross([0., 0., 1.], CAM)
RIGHT /= np.linalg.norm(RIGHT)
UP = np.cross(CAM, RIGHT)
PROJ = np.stack((RIGHT, UP))

def rotate(axis, angle):
    angle = np.deg2rad(angle)
    axis = np.asarray(axis) / np.linalg.norm(axis)
    cross = np.cross(axis, np.eye(3)).T
    return np.eye(3) + np.sin(angle) * cross + (1. - np.cos(angle)) * cross @ cross

def draw_pose(ax, center, phase, tilt):
    """Draw visible faces of a rigid cuboid with a marker painted near its top."""
    rot = rotate([0, 1, 0], -tilt) @ rotate(PALM_AXIS, phase)
    center = np.asarray(center)
    def screen(points):
        return np.asarray(points) @ rot.T @ PROJ.T + center
    extent = np.array([.31, .27, .65])
    for axis in range(3):
        other = [j for j in range(3) if j != axis]
        for sign in (-1, 1):
            n = np.eye(3)[axis] * sign
            if CAM @ rot @ n <= 0:
                continue
            quad = np.tile(n * extent, (4, 1))
            quad[:, other] = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * extent[other]
            ax.add_patch(Polygon(screen(quad), closed=True, facecolor=FACES[axis],
                                 edgecolor="#557079", linewidth=.65))
            if axis != 2:
                band = quad.copy()
                band[:, 2] = np.where(band[:, 2] > 0, .50, .36)
                ax.add_patch(Polygon(screen(band), closed=True, facecolor="#eb9f70",
                                     edgecolor="none"))
    # Draw the commanded axis as a dashed world-frame line through the center.
    pr_axis = PROJ @ PALM_AXIS
    line = center + np.array([[-.74], [1.07]]) * pr_axis
    ax.plot(*line.T, color=MUTED, ls=(0, (2.3, 2.3)), lw=.83)
    # The body-fixed copy starts aligned with the palm axis at reset (R0 = I).
    end = center + .99 * (PROJ @ rot @ PALM_AXIS)
    ax.add_patch(FancyArrowPatch(center, end, arrowstyle="-|>", mutation_scale=9,
                                color=TEAL, lw=1.8, zorder=4, shrinkA=0, shrinkB=0))
    ax.scatter(*center, s=8, color=TEAL, zorder=5)
    return float(np.clip(PALM_AXIS @ rot @ PALM_AXIS, -1, 1))

def main():
    fig = plt.figure(figsize=(7.0, 2.12))
    art = fig.add_axes([.005, .16, .615, .66])
    art.set_aspect("equal")
    art.set_xlim(-.88, 6.41)
    art.set_ylim(-1.01, 1.15)
    art.axis("off")
    poses = [(0, 0), (90, 0), (180, 0), (180, 25)]
    for i, (phase, tilt) in enumerate(poses):
        x = 1.79 * i
        cosine = draw_pose(art, [x, 0.13], phase, tilt)
        assert np.isclose(cosine, np.cos(np.deg2rad(tilt)))
        label = rf"${phase}^\circ$"
        if tilt:
            label += r" + $25^\circ$ tilt"
        art.text(x, -.88, label, ha="center", va="center", color=INK)
    fig.text(.015, .94, "(a)  End-over-end turn about palm X", size=9.8, weight="bold", color=INK)
    fig.text(.015, .80, "Dashed palm axis", size=8.1, color=MUTED)
    fig.text(.265, .80, "Tracked body axis", size=8.1, color=TEAL)
    fig.text(.015, .055, r"The tracked axis stays aligned throughout the unperturbed turn.",
             color=INK, size=7.4)
    fig.add_artist(plt.Line2D([.63,.63],[.07,.97], transform=fig.transFigure,
                              color="#bacacc", lw=.65))
    fig.text(.65,.94,"(b)  Analytic tilt cost",size=9.8,weight="bold",color=INK)
    cost = fig.add_axes([.715,.235,.265,.53])
    tilt = np.linspace(0, 60, 241)
    for weight, label, color, style in [(2.6,"Z",ORANGE,"-"),(1.8,"X/Y",TEAL,"--")]:
        f = weight * (1.0 - np.cos(np.deg2rad(tilt)))
        cost.plot(tilt, f, color=color, lw=1.65, ls=style)
        target = weight * (1 - np.cos(np.deg2rad(25)))
        cost.plot(25, target, "o", color=color, ms=3.3)
        cost.annotate(label,(60,f[-1]),xytext=(-1, 2.4 if label=="Z" else -13.0),
                      textcoords="offset points",ha="right",color=color,fontsize=7.4)
    cost.axvline(25,ls=(0,(2,2)),lw=.7,color=MUTED,zorder=0)
    cost.set_xlim(0,61)
    cost.set_ylim(-.025,1.48)
    cost.set_yticks([0,.5,1.])
    cost.set_xticks([0,25,60])
    cost.set_xlabel(r"Axis tilt $\delta$ (deg)",labelpad=.6)
    cost.set_ylabel(r"$-r_{\mathrm{tilt}}$",labelpad=.3)
    for s in ["right","top"]:
        cost.spines[s].set_visible(False)
    cost.tick_params(labelsize=7.2,pad=2.0)
    fig.text(.65,.055,"Random-pose goals have zero tilt cost.",color=MUTED,size=7.4)
    fig.savefig(OUT / "geometry.pdf")
    subprocess.run(["pdftoppm", "-scale-to", "1800", "-singlefile", "-png",
                    str(OUT / "geometry.pdf"), str(OUT / "geometry")], check=True)

if __name__ == "__main__":
    main()
