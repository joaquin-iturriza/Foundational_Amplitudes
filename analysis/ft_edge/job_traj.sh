#!/bin/bash
#SBATCH --job-name=ft_edge_traj
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:50:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
# Plan ft_edge step 2: one run (sweep/run_trial.py --detached, its arguments after the run dir), then the
# per-checkpoint read of that run (analysis/ft_edge/trajectory.py) in the same job, on the same GPU.
#   job_traj.sh <run_dir relative to the checkout> [--keep-steps] [--source <trial dir>] [--also <finished run dir>]... -- <run_trial.py arguments>
# The step checkpoints go to the job's transient scratch (training.save_model_at_steps_dir), read there; the reader
# keeps the first and the last in <run_dir>/models. --also: the step-0 and best CKA of a finished run (the design's
# range check), written to <run_dir>/cka_<its name>.json. --keep-steps: every step checkpoint is kept gzipped in
# <run_dir>/models (ft_edge step 17: later reads of the same run need them; trajectory.py reads .pt.gz).
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
RUN_DIR="$1"; shift
SOURCE=(); ALSO=(); KEEP=0
while [ "$1" != "--" ] && [ $# -gt 0 ]; do
    case "$1" in
        --source) SOURCE=(--source "$2"); shift 2 ;;
        --also) ALSO+=("$2"); shift 2 ;;
        --keep-steps) KEEP=1; shift ;;
        *) echo "job_traj.sh: unknown argument $1"; exit 2 ;;
    esac
done
[ "$1" = "--" ] && shift
# run_trial.py would train in <run dir>_r1 while this script writes its steps and trajectory into <run dir> (a requeued or duplicate job)
[ -e "$RUN_DIR" ] && { echo "job_traj.sh: $RUN_DIR exists: a rerun takes a new trial index"; exit 4; }
# two starts within seconds both pass the line above: mkdir is atomic, one of them gets the claim (beside run_trial.py's own)
CLAIM="$(dirname "$RUN_DIR")/.claims/$(basename "$RUN_DIR").job"
mkdir -p "$(dirname "$CLAIM")" && mkdir "$CLAIM" || { echo "job_traj.sh: $CLAIM not claimed (taken by another start of this run): a rerun takes a new trial index"; exit 4; }
# Jean Zay's TMPDIR is the node's shared /tmp, which filled up under 19 of 21 step-9/10 runs (2026-12-14, "file write
# failed" at the per-step checkpoints): there the per-job Lustre JOBSCRATCH (removed with the job) holds them
STEPDIR="${JOBSCRATCH:-${TMPDIR:-$SCRATCH}}/ft_edge_steps_${SLURM_JOB_ID:-$$}"
echo "site=${CCORCH_SITE:-?} host=$(hostname) run_dir=$RUN_DIR stepdir=$STEPDIR args: $*"
python sweep/run_trial.py "$@" --hp "training.save_model_at_steps_dir=$STEPDIR"; RC=$?
# kept before the read: a job killed at the wall during the read keeps the steps (design-reviewer 2026-12-21)
if [ "$KEEP" -eq 1 ]; then
    for f in "$STEPDIR"/model_run*_step*.pt; do
        [ -e "$f" ] || continue
        g="$RUN_DIR/models/$(basename "$f").gz"
        [ -e "$g" ] || gzip -c "$f" > "$g" || { echo "job_traj.sh: keeping $f failed"; rm -f "$g"; KEEPFAIL=1; }
    done
fi
# a run that blows up is still read on the checkpoints it saved before the blow-up (listed apart, never dropped)
python analysis/ft_edge/trajectory.py "$RUN_DIR" --ckpt-dir "$STEPDIR" "${SOURCE[@]}"; TRC=$?
rm -rf "$STEPDIR"     # transient reader inputs of this job only; the read and the kept steps are in the run dir
[ "$TRC" -eq 0 ] || exit "$TRC"
[ "$RC" -eq 0 ] || exit "$RC"   # the training failure stays the job's state
[ -z "$KEEPFAIL" ] || exit 3    # the step checkpoints asked for were not all kept
for d in "${ALSO[@]}"; do
    python analysis/ft_edge/trajectory.py "$d" --best-only --out "$RUN_DIR/cka_$(basename "$d").json" || exit $?
done
