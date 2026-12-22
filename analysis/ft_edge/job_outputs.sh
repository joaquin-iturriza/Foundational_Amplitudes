#!/bin/bash
# ft_edge step 22 Part A: trajectory.py --outputs-only on each run dir given (relative to the checkout), one json (+ .npz)
# per run in runs/ftedge_s22_outputs/; a run with its json already there is skipped, so a killed job resubmitted continues.
#   bash analysis/ft_edge/job_outputs.sh <run_dir>...
cd "${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)}"
OUT=runs/ftedge_s22_outputs; mkdir -p "$OUT"
RC=0
for d in "$@"; do
    o="$OUT/$(basename "$(dirname "$d")")_$(basename "$d").json"
    if [ -e "$o" ]; then echo "OUTS_SKIP $d"; continue; fi
    t0=$(date +%s)
    python analysis/ft_edge/trajectory.py "$d" --outputs-only --out "$o" || { echo "OUTS_FAIL $d"; RC=1; }
    echo "OUTS_TIME $d $(( $(date +%s) - t0 )) s"
done
exit $RC
