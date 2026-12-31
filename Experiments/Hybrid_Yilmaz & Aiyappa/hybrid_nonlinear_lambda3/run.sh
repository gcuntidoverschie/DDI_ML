#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=/home/renku/work/data/results_GCD
python_bin=/home/renku/work/.venv/bin/python
mkdir -p "$base"
"$python_bin" -u nonlinear.py --out "$base/hybrid_nonlinear_lambda3" \
  --previous "$base/hybrid_bin_sensitivity" "$@" 2>&1 | tee -a "$base/hybrid_nonlinear_lambda3.log"
