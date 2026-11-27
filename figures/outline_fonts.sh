#!/usr/bin/env bash
# Convert figure text to outlines so the manuscript embeds only Type 1 fonts from LaTeX.
set -euo pipefail
cd "$(dirname "$0")"
for f in pipeline results qualitative; do
  [ -f "$f.pdf" ] || continue
  gs -q -dBATCH -dNOPAUSE -dSAFER -sDEVICE=pdfwrite -dNoOutputFonts -dCompatibilityLevel=1.5 \
     -sOutputFile="$f-outlined.pdf" "$f.pdf"
  echo "outlined $f.pdf"
done
