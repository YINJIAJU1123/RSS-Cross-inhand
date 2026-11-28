# KinDex: A Cross-Hand Motor Foundation Policy for Multi-Axis In-Hand Manipulation

Anonymous RSS 2027 Stage 1 manuscript (5 pages + 1 page of references).

## Build
```
tectonic paper.tex        # or: latexmk -pdf paper.tex
```

## Figures (all regenerated from data / renders)
| File | Script | Source |
|---|---|---|
| `figures/pipeline*.pdf` | `figures/draw_pipeline.py` (SVG) → `cairosvg` | method schematic |
| `figures/objects-strip.pdf` | `figures/objects_strip.py` | 30 training objects |
| `figures/qualitative*.pdf` | `figures/plot_qualitative.py` | `six_hand.play` rollouts of `model_12000.pt` |
| `figures/results*.pdf` | `figures/plot_results.py` | `figures/results.json` |
| `figures/results.json` | `figures/collect_results.py` | frozen-checkpoint evaluations (50 starts / cell) |

Run `figures/outline_fonts.sh` after regenerating figures so the PDF embeds only Type 1 fonts.

## Placeholders
Everything highlighted in **yellow** (`\todo{}` / `\todotext{}` in `paper.tex`) is a placeholder
for the physical LEAP / Revo3 study (Table VI, Fig. 5, and the corresponding sentences).
All six single-hand specialists in Table III and Fig. 4 are evaluated at their completed 10k-update checkpoints (460.8 M transitions/hand, 50 starts/cell).
