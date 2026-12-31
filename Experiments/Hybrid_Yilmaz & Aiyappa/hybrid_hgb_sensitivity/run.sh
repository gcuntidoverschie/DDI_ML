#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=/home/renku/work/data/results_GCD
mkdir -p "$base"
exec 9>"$base/hybrid_hgb_sensitivity.lock"
flock -n 9 || { echo "Cannot lock the output. Check for another active run."; exit 1; }
python_bin=/home/renku/work/.venv/bin/python
"$python_bin" -u sweep.py --out "$base/hybrid_hgb_sensitivity" \
  --previous "$base/hybrid_nonlinear_lambda3" "$@" 2>&1 | tee -a "$base/hybrid_hgb_sensitivity.log"
