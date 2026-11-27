#!/usr/bin/env python3
"""Re-flow the 10x3 labelled object plate (objects.pdf) into a compact 15x2 strip.

Each cell of objects.pdf is 80x82 pt with a 17 pt label band; we keep the image band,
drop the label, and lay the 30 thumbnails out in two rows for a short full-width figure.
"""
from pathlib import Path

import fitz
from PIL import Image

OUT = Path(__file__).resolve().parent
SCALE = 6
src = fitz.open(OUT / "objects.pdf")
pix = src[0].get_pixmap(matrix=fitz.Matrix(SCALE, SCALE))
sheet = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
cw, ch, img_h = 80, 82, 65
cells = []
for i in range(30):
    u, v = (i % 10) * cw, (i // 10) * ch
    cells.append(sheet.crop((u * SCALE, v * SCALE, (u + cw) * SCALE, (v + img_h) * SCALE)))
cols, gap = 15, 2 * SCALE
w, h = cells[0].size
strip = Image.new("RGB", (cols * w, 2 * h + gap), "white")
for i, im in enumerate(cells):
    strip.paste(im, ((i % cols) * w, (i // cols) * (h + gap)))
strip.save(OUT / "objects-strip.png", optimize=True)
doc = fitz.open()
page = doc.new_page(width=strip.width / SCALE, height=strip.height / SCALE)
page.insert_image(page.rect, filename=str(OUT / "objects-strip.png"))
doc.save(OUT / "objects-strip.pdf", deflate=True)
print(strip.size)
