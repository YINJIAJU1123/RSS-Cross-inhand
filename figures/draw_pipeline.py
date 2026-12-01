"""Render the KinDex overview figure (Fig. 1) as SVG, vector PDF, and PNG.

Layout, left to right: (a) any hand + palm-frame command -> (b) object-centric
observation -> (c) one shared policy -> (d) hand-specific actuator output, with a
training-only critic strip underneath. Hand thumbnails are studio renders of the
native visual meshes (hands/*.png, see hands/render_hands.py); surface points,
history traces, and slot values are schematics.

Requires: Python with Pillow and NumPy, plus Inkscape. Afterwards run
outline_fonts.sh so the paper embeds only Type 1 fonts.
"""
import base64
from io import BytesIO
from pathlib import Path
import subprocess
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
W, H = 1000, 352
FONT = "Liberation Sans,Arial,Helvetica"

INK, MUTED, FAINT = "#1d2b36", "#5b6b77", "#9aa7b0"
TEAL, TEAL_L = "#0b7a68", "#e2f2ee"
BLUE, BLUE_L = "#2a6496", "#e4edf6"
ORANGE, ORANGE_L = "#c0571f", "#fbeadf"
VIOLET, VIOLET_L = "#6a4c93", "#f3eff8"
CARD, CARD_STROKE = "#f7f9fa", "#dde5e9"

parts = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
         f'width="7.16in" height="{7.16*H/W:.4f}in" viewBox="0 0 {W} {H}">',
         '<title>KinDex overview</title>',
         '<defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" '
         'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker></defs>']


# ----------------------------------------------------------------- primitives
def rect(x, y, w, h, fill="none", stroke="none", r=0, sw=1, dash="", opacity=1):
    parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{sw}" stroke-dasharray="{dash or "none"}" opacity="{opacity}"/>')


def text(x, y, s, size=13, color=INK, bold=False, anchor="start", italic=False):
    parts.append(f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-family="{FONT}" '
                 f'font-weight="{700 if bold else 400}" font-style="{"italic" if italic else "normal"}" '
                 f'font-size="{size}" text-anchor="{anchor}">{s}</text>')


def t(x, y, s, *a, **k):
    text(x, y, escape(s), *a, **k)


def line(x1, y1, x2, y2, colour=FAINT, sw=1, dash=""):
    parts.append(f'<path d="M{x1:.1f},{y1:.1f} L{x2:.1f},{y2:.1f}" stroke="{colour}" stroke-width="{sw}" '
                 f'stroke-dasharray="{dash or "none"}" fill="none" stroke-linecap="round"/>')


def path(d, colour=INK, sw=1.4, fill="none", dash=""):
    parts.append(f'<path d="{d}" fill="{fill}" stroke="{colour}" stroke-width="{sw}" '
                 f'stroke-dasharray="{dash or "none"}" stroke-linecap="round" stroke-linejoin="round"/>')


def arrow(x1, y1, x2, y2, colour=INK, sw=1.5, head=6):
    v = np.array([x2 - x1, y2 - y1], float); u = v / np.linalg.norm(v)
    e = np.array([x2, y2]); b = e - head * u; n = np.array([-u[1], u[0]]) * head * .5
    line(x1, y1, *b, colour, sw)
    path(f'M{e[0]:.1f},{e[1]:.1f} L{b[0]+n[0]:.1f},{b[1]+n[1]:.1f} L{b[0]-n[0]:.1f},{b[1]-n[1]:.1f} Z', colour, 0, colour)


def dot(x, y, r, fill, stroke="none", sw=1):
    parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')


def image(img, x, y, w, h, rot=0):
    s = BytesIO(); img.save(s, format="PNG"); raw = base64.b64encode(s.getvalue()).decode()
    tr = f' transform="rotate({rot} {x+w/2:.1f} {y+h/2:.1f})"' if rot else ""
    parts.append(f'<image x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}"{tr} '
                 f'preserveAspectRatio="xMidYMid meet" xlink:href="data:image/png;base64,{raw}"/>')


def hand(name, size=360):
    """Hand render cropped to its alpha bounding box, flattened on white."""
    im = Image.open(OUT / "hands" / f"{name}.png").convert("RGBA")
    im = im.crop(im.split()[-1].getbbox())
    im.thumbnail((size, size), Image.LANCZOS)
    bg = Image.new("RGBA", im.size, (255, 255, 255, 0)); bg.alpha_composite(im)
    return bg


def card(x, y, w, h, letter, title):
    rect(x, y, w, h, CARD, CARD_STROKE, 7, 1)
    dot(x + 15, y + 17, 9.5, TEAL)
    t(x + 15, y + 21.6, letter, 12.5, "white", True, "middle")
    t(x + 30, y + 22, title, 15.5, INK, True)


def rot_icon(cx, cy, axis, colour):
    """Axis line with a circular arrow around it (foreshortened ellipse)."""
    if axis == "so3":
        for a in (0, 60, 120):
            parts.append(f'<ellipse cx="{cx}" cy="{cy}" rx="9.5" ry="3.6" fill="none" stroke="{colour}" '
                         f'stroke-width="1.2" transform="rotate({a} {cx} {cy})"/>')
        dot(cx, cy, 1.8, colour); return
    d = np.array({"x": (1, 0), "y": (.55, -.83), "z": (0, -1)}[axis], float); d /= np.linalg.norm(d)
    m = np.array([-d[1], d[0]]); c = np.array([cx, cy], float)
    arrow(*(c - 11 * d), *(c + 12 * d), colour, 1.3, 4.5)
    th = np.radians(np.linspace(40, 320, 40))
    pts = [c + 7.5 * m * np.cos(a) + 2.6 * d * np.sin(a) for a in th]
    path("M" + " L".join(f"{p[0]:.1f},{p[1]:.1f}" for p in pts), colour, 1.3)
    arrow(*pts[-3], *(pts[-1] + (pts[-1] - pts[-3]) * .6), colour, 1.3, 4.2)


# ---------------------------------------------------------------- background
rect(0, 0, W, H, "white")
TOP, BOT = 6, 262                      # panel band
PX = [(6, 222), (246, 228), (492, 262), (772, 222)]
for (x, w), (letter, title) in zip(PX, [("a", "Any hand, any command"), ("b", "Object-centric observation"),
                                          ("c", "One shared policy"), ("d", "Hand-specific actions")]):
    card(x, TOP, w, BOT - TOP, letter, title)
for (x0, w0), (x1, _) in zip(PX[:-1], PX[1:]):
    arrow(x0 + w0 + 3, 140, x1 - 3, 140, TEAL, 2.2, 8)

# ------------------------------------------------- (a) hands and commands
ax, aw = PX[0]
names = ["leap", "shadow", "allegro", "wuji", "revo3", "sharpa"]
tw_, th_, g_ = 64, 52, 6
gx = ax + (aw - 3 * tw_ - 2 * g_) / 2
for i, name in enumerate(names):
    x = gx + (i % 3) * (tw_ + g_); y = TOP + 34 + (i // 3) * (th_ + g_)
    rect(x, y, tw_, th_, "white", "#d4dde2", 5, 1)
    img = hand(name, 220); iw = tw_ - 6; ih = iw * img.height / img.width
    if ih > th_ - 6: ih = th_ - 6; iw = ih * img.width / img.height
    image(img, x + tw_ / 2 - iw / 2, y + th_ / 2 - ih / 2, iw, ih)
t(ax + aw / 2, TOP + 163, "4–5 fingers · 16–22 actuators", 12.5, MUTED, False, "middle")
t(ax + aw / 2, TOP + 178, "direct- and tendon-driven", 12.5, MUTED, False, "middle")
line(ax + 12, TOP + 186, ax + aw - 12, TOP + 186, CARD_STROKE, 1)
t(ax + 12, TOP + 201, "Palm-frame command", 13, INK, True)
chips = [("x", "−X roll"), ("y", "−Y pitch"), ("z", "+Z yaw"), ("so3", "SO(3)")]
cw = (aw - 24 - 9) / 4
for i, (axis, lab) in enumerate(chips):
    x = ax + 12 + i * (cw + 3)
    rect(x, TOP + 208, cw, 42, TEAL_L, "none", 5)
    rot_icon(x + cw / 2, TOP + 223, axis, TEAL)
    t(x + cw / 2, TOP + 245, lab, 11.2, TEAL, True, "middle")

# ------------------------------------------- (b) object-centric observation
bx, bw = PX[1]
c = np.array([bx + 54., TOP + 88.]); R = 35.
spin = np.array([0.15, 0.62, 0.77]); spin /= np.linalg.norm(spin)
golden = np.pi * (3 - np.sqrt(5)); P = []
for j in range(64):
    z = 1 - 2 * (j + .5) / 64; ph = j * golden; r = np.sqrt(1 - z * z)
    P.append(np.array([r * np.cos(ph), r * np.sin(ph), z]))
proj = lambda q: np.array([q[0], -q[1]])
tips = [np.array([-.80, -.35, .48]), np.array([-.55, -.75, .37])]
dot(*c, R + 6, "#eef3f6")
for i in np.argsort(np.array(P)[:, 2]):
    p = P[i]; q = c + R * proj(p)
    near = min(np.linalg.norm(p - tp) for tp in tips) < .55
    col = ORANGE if near else (BLUE if p[2] > 0 else "#a9c2d3")
    dot(*q, 1.5 + (p[2] + 1) * .55, col)
    if i in (9, 15, 22, 30, 37, 44, 51) and p[2] > -.1:
        v = proj(np.cross(spin, p)); arrow(*q, *(q + v * 16), TEAL, 1.4, 4.5)
for tp in tips:                       # schematic fingertips touching the object
    q = c + (R + 9) * proj(tp / np.linalg.norm(tp))
    parts.append(f'<ellipse cx="{q[0]:.1f}" cy="{q[1]:.1f}" rx="7" ry="4.5" fill="#cfd6db" stroke="{MUTED}" '
                 f'stroke-width="1" transform="rotate({np.degrees(np.arctan2(q[1]-c[1], q[0]-c[0])):.0f} {q[0]:.1f} {q[1]:.1f})"/>')
av = proj(spin); arrow(*(c + R * .2 * av), *(c + R * 1.62 * av), INK, 1.6, 6)
text(*(c + R * 1.62 * av + np.array([4, 4])), "ω", 14, INK, True, italic=True)
lx = bx + 104
dot(lx + 5, TOP + 58, 3.2, BLUE); t(lx + 15, TOP + 62, "surface points", 12.5, INK)
arrow(lx, TOP + 80, lx + 12, TOP + 74, TEAL, 1.4, 4.5); t(lx + 15, TOP + 81, "desired motion", 12.5, INK)
t(lx + 15, TOP + 96, "ω × (x − c)", 12, MUTED, italic=True)
dot(lx + 5, TOP + 112, 3.2, ORANGE); t(lx + 15, TOP + 116, "near a fingertip", 12.5, INK)
line(bx + 12, TOP + 146, bx + bw - 12, TOP + 146, CARD_STROKE, 1)
for j in range(4):                    # four-frame gait history
    x = bx + 14 + j * 15; y = TOP + 158 + (3 - j) * 2
    rect(x, y, 30, 26, "white", "#a8bcc7", 3, 1)
    path(f"M{x+3},{y+18} l6,-5 5,3 5,-10 6,6 3,-2", BLUE, 1.4)
t(bx + 104, TOP + 170, "Gait history", 13, INK, True)
t(bx + 104, TOP + 186, "4 frames + diffs", 12.5, MUTED)
t(bx + 14, TOP + 214, "+ proprioception, command, hand", 12.5, MUTED)
t(bx + 14, TOP + 229, "descriptor; all in the palm frame", 12.5, MUTED)
t(bx + bw / 2, TOP + 249, "PointNet + temporal encoder", 12.5, TEAL, True, "middle")

# ------------------------------------------------------ (c) shared policy
cx0, cwid = PX[2]
toks = ["G", "T", "I", "M", "R", "L"]; tw, gap = 27, 6
mid = cx0 + cwid / 2 + 22
x0 = mid - (len(toks) * tw + (len(toks) - 1) * gap) / 2
t(x0 - 8, TOP + 56, "finger", 12, MUTED, False, "end"); t(x0 - 8, TOP + 70, "tokens", 12, MUTED, False, "end")
for i, s_ in enumerate(toks):
    x = x0 + i * (tw + gap); masked = s_ == "L"
    rect(x, TOP + 44, tw, 26, "white" if masked else (BLUE_L if s_ == "G" else TEAL_L),
         FAINT if masked else (BLUE if s_ == "G" else TEAL), 4, 1.2, "3,2" if masked else "")
    t(x + tw / 2, TOP + 62, s_, 13, FAINT if masked else INK, True, "middle")
t(x0 + 5 * (tw + gap) + tw / 2, TOP + 82, "absent", 10.5, FAINT, False, "middle")
arrow(mid, TOP + 72, mid, TOP + 96, INK, 1.4, 5)
rect(mid - 80, TOP + 98, 160, 30, "white", INK, 5, 1.2)
t(mid, TOP + 117.5, "FiLM + attention ×2", 12.5, INK, True, "middle")
# embodiment vector conditions the tokens through FiLM
rect(cx0 + 12, TOP + 101, 40, 24, VIOLET_L, VIOLET, 4, 1)
text(cx0 + 32, TOP + 117, '<tspan font-style="italic">e</tspan><tspan font-size="9" dy="3" font-style="italic">h</tspan>',
     14, VIOLET, True, "middle")
t(cx0 + 32, TOP + 139, "hand", 10.5, VIOLET, False, "middle")
arrow(cx0 + 53, TOP + 113, mid - 81, TOP + 113, VIOLET, 1.3, 5)
# two action paths
arrow(mid - 30, TOP + 128, mid - 58, TOP + 146, INK, 1.3, 5)
arrow(mid + 30, TOP + 128, mid + 52, TOP + 146, INK, 1.3, 5)
rect(mid - 118, TOP + 147, 106, 34, BLUE_L, "none", 5)
t(mid - 65, TOP + 162, "42 functional", 12.5, BLUE, True, "middle")
t(mid - 65, TOP + 176, "motor roles", 12.5, BLUE, True, "middle")
rect(mid + 12, TOP + 147, 86, 34, ORANGE_L, "none", 5)
t(mid + 55, TOP + 162, "per-finger", 12.5, ORANGE, True, "middle")
t(mid + 55, TOP + 176, "residuals", 12.5, ORANGE, True, "middle")
path(f"M{mid-65},{TOP+181} L{mid-65},{TOP+193} L{mid-8},{TOP+193}", BLUE, 1.3)
path(f"M{mid+55},{TOP+181} L{mid+55},{TOP+193} L{mid+8},{TOP+193}", ORANGE, 1.3)
dot(mid, TOP + 193, 7.5, "white", MUTED, 1.1); t(mid, TOP + 197.5, "+", 14, INK, True, "middle")
arrow(mid, TOP + 200.5, mid, TOP + 210, INK, 1.3, 5)
rect(mid - 100, TOP + 211, 200, 26, "#edf1f3", "none", 5)
t(mid, TOP + 228.5, "cradle-anchored decoder", 12.5, INK, True, "middle")
t(cx0 + cwid / 2, TOP + 251, "zero output holds the grasp · 0.96 M params", 11.8, MUTED, False, "middle")

# --------------------------------------------- (d) hand-specific actions
dx0, dw = PX[3]
rows = [("leap", "4 fingers, direct drive", [4, 4, 4, 4, 0]),
        ("shadow", "5 fingers, tendons", [5, 3, 3, 3, 4]),
        ("sharpa", "5 fingers, 22 actuators", [5, 5, 4, 4, 4])]
rng = np.random.default_rng(3)
t(dx0 + dw / 2, TOP + 46, "25 padded slots → native joints", 12.5, MUTED, False, "middle")
cell = 5.2
for k, (name, lab, active) in enumerate(rows):
    y = TOP + 56 + k * 62
    img = hand(name, 200); ih = 40; iw = min(52, ih * img.width / img.height)
    ih = iw * img.height / img.width
    rect(dx0 + 10, y + 2, 56, 46, "white", "#d4dde2", 5, 1)
    image(img, dx0 + 38 - iw / 2, y + 25 - ih / 2, iw, ih)
    t(dx0 + 74, y + 12, lab, 11.5, INK, True)
    bx0 = dx0 + 74
    for f in range(5):                # five finger groups of five slots
        for s in range(5):
            x = bx0 + (f * 5 + s) * cell + f * 2.4; yb = y + 18
            if s < active[f]:
                h = 6 + 20 * abs(rng.normal(.45, .28))
                h = min(h, 26)
                rect(x, yb, cell - 1, 28, "#f0f4f6", "none", 0)
                rect(x, yb + 28 - h, cell - 1, h, TEAL, "none", 0)
            else:
                rect(x + .5, yb + .5, cell - 2, 27, "white", "#c9d3d9", 0, .8, "1.5,1.2")
t(dx0 + dw / 2, TOP + 250, "dashed = masked slot, held at zero", 11.8, MUTED, False, "middle")

# ------------------------------------------------- training-only critic
y0 = BOT + 10
rect(6, y0, W - 12, H - y0 - 6, VIOLET_L, "#e2dbea", 7, 1)
t(20, y0 + 30, "TRAINING", 12, VIOLET, True); t(20, y0 + 46, "ONLY", 12, VIOLET, True)
line(100, y0 + 14, 100, y0 + 62, "#d8cfe3", 1)
t(116, y0 + 32, "Critic", 14, INK, True); t(116, y0 + 49, "same encoder design", 12.5, MUTED)
arrow(248, y0 + 38, 276, y0 + 38, VIOLET, 1.5, 6)
hc = ["#9fb7c6", "#93b8b1", "#b5a5cb", "#dcb894"]
for r in range(4):
    for col in range(6):
        rect(290 + col * 9, y0 + 18 + r * 9, 7, 7, hc[r], "none", 1)
t(352, y0 + 32, "One value head per", 14, INK, True)
t(352, y0 + 49, "(hand, command): 6 × 4", 12.5, MUTED)
arrow(510, y0 + 38, 538, y0 + 38, VIOLET, 1.5, 6)
t(552, y0 + 32, "Advantages normalized per group", 14, INK, True)
t(552, y0 + 49, "easy pairs cannot drown out hard ones", 12.5, MUTED)
arrow(800, y0 + 38, 828, y0 + 38, VIOLET, 1.5, 6)
t(842, y0 + 32, "PPO update", 14, VIOLET, True)
t(842, y0 + 49, "of the shared policy", 12.5, MUTED)

parts.append('</svg>')
svg = OUT / 'pipeline.svg'; svg.write_text('\n'.join(parts))
for ext in ('pdf', 'png'):
    cmd = ['inkscape', str(svg), '--export-area-page', f'--export-filename={OUT / ("pipeline." + ext)}']
    cmd.append('--export-text-to-path' if ext == 'pdf' else '--export-width=2400')
    subprocess.run(cmd, check=True, capture_output=True)
print("wrote", svg)
