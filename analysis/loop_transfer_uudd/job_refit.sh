#!/bin/bash
#SBATCH --job-name=ltu_refit
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:45:00
# time: six reads; step 35's in-job read took 5.7 min per run (submit_edge.py W_B2 note), 6 x 6 min + room
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
# loop_transfer_uudd step 37 (design rev 3.3 (4)): step 0 and best of finished runs by analysis/ft_edge/trajectory.py
# --best-only (P_T's frozen-trunk ridge refit); a GPU job because the read OOMs
# in the CC CPU partition's memory (FA-ccin2p3-23b5e79d, 2026-12-21). Each read writes into this job's own directory
# ($SCRATCH/zz_ltu_refit_<job id>/<run name>.json, its work dir beside it): trajectory.py refuses a work dir that exists,
# so a job killed mid-read (as 23b5e79d) never blocks the next one (FA-ccin2p3-3f466f9e).
#   job_refit.sh <finished run dir> ...   (or LTR_REFIT_DIRS="<dir> ..." in the environment)
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
[ $# -eq 0 ] && set -- $LTR_REFIT_DIRS   # site submit passes no arguments: the run dirs come by --env LTR_REFIT_DIRS="<dir> ..."
OUT="$SCRATCH/zz_ltu_refit_${SLURM_JOB_ID:-$$}"; mkdir -p "$OUT"
for d in "$@"; do
    # one dir per run, named by sweep and trial: two sweeps' trial_0080 shared trajectory.py's work dir (FA-ccin2p3-539d7c76)
    o="$OUT/$(basename "$(dirname "$d")")__$(basename "$d")"; mkdir -p "$o"
    python analysis/ft_edge/trajectory.py "$d" --best-only --out "$o/refit.json" || exit $?
    echo "REFIT_DONE $d $o/refit.json"
done
