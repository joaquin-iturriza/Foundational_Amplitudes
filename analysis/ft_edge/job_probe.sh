#!/bin/bash
# ft_edge step 22 Part A: the one-step probe (trajectory.py --probe, n = 10 optimizer steps from each kept checkpoint),
# one json per run in runs/ftedge_s22_probe/; a run with its json there is skipped, so a killed job resubmitted continues.
# An argument steps=<k1,k2,...> sets the checkpoints probed in the runs that follow it.
#   bash analysis/ft_edge/job_probe.sh steps=5164,7528,15996,23320 <run_dir>... steps=1291,1882,3999,5830 <run_dir>...
# or, as site submit passes no arguments: --env PROBE_ARGS=<a committed file of those arguments>
#SBATCH --job-name=ft_edge_probe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=%x_%j.out
# a GPU job, as job_outputs.sh (a CC CPU job's 2G per CPU ran out of memory, FA-ccin2p3-9321fae0)
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
[ $# -eq 0 ] && [ -n "$PROBE_ARGS" ] && set -- $(cat "$PROBE_ARGS")
[ $# -gt 0 ] || { echo "PROBE_FAIL no arguments (give them or PROBE_ARGS)"; exit 2; }
OUT="${PROBE_OUT:-runs/ftedge_s22_probe}"; mkdir -p "$OUT"   # PROBE_OUT: a separate dir for a rerun of a run already probed (the skip is by name)
RC=0; STEPS=""
for d in "$@"; do
    case "$d" in steps=*) STEPS="${d#steps=}"; STEPS="${STEPS//,/ }"; continue;; esac
    [ -n "$STEPS" ] || { echo "PROBE_FAIL $d: no steps= before it"; RC=1; continue; }
    o="$OUT/$(basename "$(dirname "$d")")_$(basename "$d").json"
    if [ -e "$o" ]; then echo "PROBE_SKIP $d"; continue; fi
    t0=$(date +%s)
    python analysis/ft_edge/trajectory.py "$d" --probe --steps $STEPS --out "$o"; r=$?
    [ "$r" -eq 137 ] && { echo "PROBE_OOM $d: the job stops (every later run would fail alike)"; exit 137; }
    [ "$r" -eq 0 ] || { echo "PROBE_FAIL $d rc $r"; RC=1; }
    echo "PROBE_TIME $d $(( $(date +%s) - t0 )) s"
done
exit $RC
