#!/bin/bash
# ft_edge step 22 Part A: trajectory.py --outputs-only on each run dir given (relative to the checkout), one json (+ .npz)
# per run in runs/ftedge_s22_outputs/; a run with its json already there is skipped, so a killed job resubmitted continues.
#   bash analysis/ft_edge/job_outputs.sh <run_dir>...
#SBATCH --job-name=ft_edge_outs
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=%x_%j.out
# run as a GPU job (site submit; the site's mem 32G): as a CC CPU job (2G per CPU) the first run was OOM-killed (FA-ccin2p3-9321fae0)
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
OUT=runs/ftedge_s22_outputs; mkdir -p "$OUT"
RC=0
for d in "$@"; do
    o="$OUT/$(basename "$(dirname "$d")")_$(basename "$d").json"
    if [ -e "$o" ]; then echo "OUTS_SKIP $d"; continue; fi
    t0=$(date +%s)
    python analysis/ft_edge/trajectory.py "$d" --outputs-only --out "$o"; r=$?
    [ "$r" -eq 137 ] && { echo "OUTS_OOM $d: the job stops (every later run would fail alike)"; exit 137; }
    [ "$r" -eq 0 ] || { echo "OUTS_FAIL $d rc $r"; RC=1; }
    echo "OUTS_TIME $d $(( $(date +%s) - t0 )) s"
done
exit $RC
