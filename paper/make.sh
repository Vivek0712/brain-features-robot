#!/bin/sh
# Numbers, figures, paper. `sh make.sh --fresh` also reads the finished main and confirmation tests; without it their numbers stay pending.
set -eu
cd "$(dirname "$0")"; PY=${PY:-$HOME/c2microduck/brain-lab/.venv/bin/python}
$PY -B figures/numbers.py "$@"; for f in figures/fig_*.py; do $PY -B "$f" "$@"; done
tectonic --keep-intermediates main.tex
