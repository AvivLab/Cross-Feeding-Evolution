#!/usr/bin/env bash
# Build the three diagrams (Figs. 1 and 2, Extended Data Fig. 1) into output/.
# Needs latexmk with pdfLaTeX, and PyMuPDF for cropping.
# Writes to CF_OUT instead if it is set.
# AI-WRITTEN (Claude Code, 2026-12), condensed from scripts/build_*_figure.sh.
set -euo pipefail
if [ -n "${CF_OUT:-}" ]; then mkdir -p "$CF_OUT"; CF_OUT="$(cd "$CF_OUT" && pwd)"; fi
cd "$(dirname "$0")"
OUT="${CF_OUT:-$(cd ../.. && pwd)/output}"
mkdir -p "$OUT"
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD" chemostat_snap chemostat_snap_export_body.tex' EXIT   # build files, and the snapshots below
PYTHON="${PYTHON:-python3}"

compile() {  # source name, output file, margins (left top right bottom, points)
  latexmk -pdf -interaction=nonstopmode -output-directory="$BUILD" -jobname=figure -g "$1" >"$BUILD/log.txt" 2>&1 \
    || { tail -30 "$BUILD/log.txt"; exit 1; }
  "$PYTHON" crop.py --margins "$3" "$BUILD/figure.pdf" "$2"
}

compile mccp_chain_standalone.tex "$OUT/fig1.pdf" "2 2 2 2"
compile mccp_nine_conditions_standalone.tex "$OUT/fig2.pdf" "3 10 3 3"

# Extended Data Fig. 1 embeds one small chemostat picture per step.
mkdir -p chemostat_snap
for v in init inflow taskA taskB death dup dupmut mut outflow endgen score collapse energy energy_noeq; do
  case $v in
    energy) body='\ChemostatSnapEnergyPanel' ;;
    energy_noeq) body='\ChemostatSnapEnergyPanelNoEq' ;;
    *) body="\\ChemostatSnapshot{}{$v}" ;;
  esac
  printf '%s\n' "$body" > chemostat_snap_export_body.tex
  compile chemostat_snap_standalone.tex "chemostat_snap/$v.pdf" "1 1 1 1"
done
compile simulation_loop_combined_standalone.tex "$OUT/ed_fig1.pdf" "2 2 2 2"
