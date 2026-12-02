#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
python_bin="${PYTHON:-$project_dir/.venv/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$project_dir/results/cache/matplotlib"
export TMPDIR="$project_dir/results/cache/tmp"
mkdir -p "$TMPDIR" "$project_dir/experiments/banking77_8shot_final_test/results" "$project_dir/experiments/banking77_8shot_final_test/logs"
stage="${1:-from-scratch}"
case "$stage" in all|from-scratch|resources|prepare|validation|train|test|report) ;; *) echo 'Usage: run_8shot.sh {all|from-scratch|resources|prepare|validation|train|test|report}';exit 2;; esac
if [[ "$stage" != resources && "$stage" != prepare && "$stage" != report ]]; then
 "$python_bin" -c 'import torch; assert torch.backends.mps.is_available(), "Native macOS MPS unavailable; run in Terminal. No full CPU fallback."'
fi
if [[ "$stage" == all || "$stage" == from-scratch || "$stage" == resources ]]; then
 "$python_bin" scripts/download_resources.py
fi
if [[ "$stage" == all || "$stage" == from-scratch || "$stage" == prepare ]]; then
 "$python_bin" scripts/prepare.py all
fi
if [[ "$stage" == all || "$stage" == from-scratch || "$stage" == validation ]]; then
 "$python_bin" -u scripts/validation.py
fi
if [[ "$stage" == from-scratch || "$stage" == train ]]; then
 # Same original 2000-row likelihood targets and original CV/holdout settings.
 "$python_bin" -u -m src.meta_scoring --limit 32
 "$python_bin" -u -m src.meta_scoring
 "$python_bin" -u -m src.meta_training logistic_regression
 "$python_bin" -u -m src.meta_training tabpfn_v2 --device mps
fi
if [[ "$stage" == all || "$stage" == from-scratch || "$stage" == validation || "$stage" == train ]]; then
 "$python_bin" scripts/evaluate_validation.py
fi
if [[ "$stage" == from-scratch || "$stage" == train ]]; then
 "$python_bin" -c 'from src.phase3_analysis import analyze; analyze()'
fi
if [[ "$stage" == all || "$stage" == from-scratch || "$stage" == test ]]; then
 "$python_bin" -m pytest -q tests -o cache_dir=experiments/banking77_8shot_final_test/cache/pytest --basetemp=experiments/banking77_8shot_final_test/cache/pytest_tmp --junitxml=experiments/banking77_8shot_final_test/results/tests.xml
 for phase in prepare features selectors smoke infer seal report; do
  "$python_bin" -u experiments/banking77_8shot_final_test/run.py "$phase" 2>&1 | tee -a "experiments/banking77_8shot_final_test/logs/$phase.log"
 done
fi
if [[ "$stage" == report ]]; then "$python_bin" experiments/banking77_8shot_final_test/run.py report; fi
