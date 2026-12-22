#!/bin/bash
# ft_edge step 22 revision 7's check (a GPU job on CC; CC CPU jobs OOM at 2 GB per CPU): for each Part C continuation dir
# given, on its read/ dir (the original's config.yaml, the kept checkpoints 23320..34000): the one-step probe (n = 1,
# with its no-step floor) at the kept pairs' first steps 24388 28660 33000, and the outputs-only read (d_out_rms between
# the kept pairs, cpu_gpu_rel against the continuation's own trajectory.json, copied into read/ when absent).
# Outputs runs/ftedge_s22_check/<arm dir>_<trial>_{probe,outs}.json; a run with both is skipped (a resubmit continues).
#     site submit ccin2p3 FA analysis/ft_edge/job_check.sh ... -- <continuation dir> ...
#SBATCH --job-name=ft_edge_check
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=%x_%j.out
# a GPU job: the probe's fused AdamW step has no CPU kernel (FA-ccin2p3-8462d5dc ran without a GPU and timed out)
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
[ $# -eq 0 ] && [ -n "$CHECK_ARGS" ] && set -- $(cat "$CHECK_ARGS")
[ $# -gt 0 ] || { echo "CHECK_FAIL no continuation dirs (give them or CHECK_ARGS)"; exit 2; }
OUT="${CHECK_OUT:-runs/ftedge_s22_check}"; mkdir -p "$OUT"   # revision 11 F3': its own dir, CHECK_MODES=outs, CHECK_REPEAT=10
RC=0
for c in "$@"; do
    r="$c/read"; n="$(basename "$(dirname "$c")")_$(basename "$c")"
    [ -d "$r/models" ] || { echo "CHECK_FAIL $c: no read/models (the continuation did not end)"; RC=1; continue; }
    [ -e "$r/trajectory.json" ] || cp "$c/trajectory.json" "$r/trajectory.json" || { echo "CHECK_FAIL $c: no trajectory.json"; RC=1; continue; }
    for mode in ${CHECK_MODES:-probe outs}; do
        o="$OUT/${n}_$mode.json"
        [ -e "$o" ] && { echo "CHECK_SKIP $o"; continue; }
        if [ "$mode" = probe ]; then
            python analysis/ft_edge/trajectory.py "$r" --probe --probe-n 1 --steps 24388 28660 33000 --out "$o"; x=$?
        else
            python analysis/ft_edge/trajectory.py "$r" --outputs-only --repeat "${CHECK_REPEAT:-1}" --out "$o"; x=$?
        fi
        [ "$x" -eq 137 ] && { echo "CHECK_OOM $c: the job stops"; exit 137; }
        [ "$x" -eq 0 ] || { echo "CHECK_FAIL $c $mode rc $x"; RC=1; }
    done
done
exit $RC
