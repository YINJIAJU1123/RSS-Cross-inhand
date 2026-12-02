# OmniWhirl: A Cross-Hand Motor Foundation Policy for Multi-Axis In-Hand Manipulation

Anonymous RSS 2027 Stage 1 manuscript (5 pages + 1 page of references).

## Build
```
tectonic paper.tex        # or: latexmk -pdf paper.tex
```

## Figures
| File | Source |
|---|---|
| `figures/fig1-pipeline-outlined.pdf` | slide 27 of `figures/OmniWhirl-Figs.pptx` (method overview) |
| `figures/fig2-rollouts-outlined.pdf` | slide 24 of `figures/OmniWhirl-Figs.pptx` (qualitative rollouts) |
| `figures/results*.pdf` | `figures/plot_results.py` from `figures/results.json` |

Export slides with LibreOffice (`soffice --headless --convert-to pdf`), then outline fonts with Ghostscript
(`-dNoOutputFonts`) so the paper embeds only Type 1 fonts. `figures/outline_fonts.sh` handles the plot figures.

## Real-robot study
Table VII: LEAP and Revo3, rubber duck, 30 trials per command, zero-shot student with ViserDex pose.
