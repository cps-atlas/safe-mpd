#!/bin/bash
# run_demo.sh [demo|full|shield|plans]
#   demo    5 parking plans with the shield and 5 with the naive penalty (default)
#   full    Table I without the projection column, 9 cells of 100 trials
#   shield  random rollouts through the shield of acc_tt2d, released and patched (CPU is enough)
#   plans   the plans that collide in our runs, released and patched (GPU)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${OUT_DIR:-$(mktemp -d)}"
mode="${1:-demo}"
export MPLBACKEND=Agg XLA_PYTHON_CLIENT_PREALLOCATE=false
case "$mode" in
  demo)
    python "$here/run_table1.py" --models tt --methods safe naive \
      --trials "${TRIALS:-5}" --samples "${SAMPLES:-20000}" --out "$out"
    python "$here/check_safety.py" "$out" --judge demo ;;
  full)
    python "$here/run_table1.py" --trials "${TRIALS:-100}" --out "$out"
    python "$here/check_safety.py" "$out" --judge full ;;
  shield)
    for code in /workspace /opt/patched; do
      SAFE_MPD_ROOT=$code PYTHONPATH=$code python "$here/check_shield.py"
    done ;;
  plans)
    for code in /workspace /opt/patched; do
      export SAFE_MPD_ROOT=$code PYTHONPATH=$code
      run=(python "$here/run_table1.py" --models acc_tt --methods safe)
      dir="$out/$(basename "$code")"
      "${run[@]}" --only 11 55 --out "$dir/seed42"
      "${run[@]}" --only 55 --planner-seed 43 --out "$dir/seed43"
      "${run[@]}" --only 67 --weights september --out "$dir/september"
    done ;;
  *) echo "unknown mode: $mode" >&2; exit 2 ;;
esac
