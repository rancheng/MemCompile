#!/bin/bash
# usage: figures/preview.sh fig_a fig_b ...   (run from paper/); writes /tmp/mcfig/prev-N.png
cd "$(dirname "$0")/.." && mkdir -p /tmp/mcfig && rm -f /tmp/mcfig/prev*
F=""; for f in "$@"; do F="$F\\showfig{$f}"; done
pdflatex -interaction=nonstopmode -output-directory=/tmp/mcfig "\def\FIGS{$F}\input{figures/_preview}" > /tmp/mcfig/log.txt 2>&1
grep -n "^!" -A6 /tmp/mcfig/log.txt | head -30
pdftoppm -r 170 -png /tmp/mcfig/_preview.pdf /tmp/mcfig/prev
ls /tmp/mcfig/*.png
