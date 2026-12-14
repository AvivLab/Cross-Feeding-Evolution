#!/usr/bin/env bash
# Rebuild every figure and table from data/ into output/.
#   figures/make_figures.sh                                                 # from the top folder
#   CF_DATA=results/data CF_OUT=results/figures figures/make_figures.sh     # from a folder written by collect.py
# CF_DATA and CF_OUT are relative to where the command is run; it works from any folder.
# AI-WRITTEN (Claude Code, 2026-12), new.
set -euo pipefail
if [ -n "${CF_DATA:-}" ]; then   # a missing folder must stop here, not fall back to data/
  [ -d "$CF_DATA" ] || { echo "make_figures.sh: CF_DATA folder not found: $CF_DATA" >&2; exit 1; }
  CF_DATA="$(cd "$CF_DATA" && pwd)"; export CF_DATA
fi
if [ -n "${CF_OUT:-}" ]; then mkdir -p "$CF_OUT"; CF_OUT="$(cd "$CF_OUT" && pwd)"; export CF_OUT; fi
cd "$(dirname "$0")/.."                           # the top folder
PYTHON="${PYTHON:-python3}"
OUTDIR="${CF_OUT:-$PWD/output}"
mkdir -p "$OUTDIR"
figures/tikz/build.sh                             # Figs. 1 and 2, Extended Data Fig. 1
for f in fig3 fig4 ed_fig2 ed_fig3 ed_fig5 ed_fig7; do   # ed_fig3, ed_fig5, ed_fig7 simulate if not kept
  "$PYTHON" "figures/$f.py"
done
"$PYTHON" figures/tables.py       # Extended Data Tables 3 and 4, hit rates: tables.txt
"$PYTHON" figures/size_test.py    # Extended Data Fig. 5, and size_test.txt
echo "Wrote $OUTDIR"
