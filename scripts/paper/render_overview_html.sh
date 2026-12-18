#!/bin/zsh
# Figure 1: print paper/figures/overview.html (frames from paper/figures/frames/) to a vector PDF.
# Run from anywhere: scripts/paper/render_overview_html.sh
D=${0:A:h}/../../paper/figures
CH="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
"$CH" --headless=new --disable-gpu --no-pdf-header-footer --no-margins \
  --print-to-pdf="$D/overview.pdf" "file://${D:A}/overview.html" 2>/dev/null
if (( $+commands[pdftoppm] )); then
  pdftoppm -r 200 -png -singlefile "$D/overview.pdf" "$D/overview"
else
  gs -q -dNOPAUSE -dBATCH -sDEVICE=png16m -r200 -dTextAlphaBits=4 -dGraphicsAlphaBits=4 \
    -sOutputFile="$D/overview.png" "$D/overview.pdf"
fi
