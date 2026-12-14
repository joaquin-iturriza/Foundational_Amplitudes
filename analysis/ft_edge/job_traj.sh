#!/bin/bash
#SBATCH --job-name=ft_edge_traj
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:50:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
# Plan ft_edge step 2: one run (sweep/run_trial.py --detached, its arguments after the run dir), then the
# per-checkpoint read of that run (analysis/ft_edge/trajectory.py) in the same job, on the same GPU.
#   job_traj.sh <run_dir relative to the checkout> [--source <trial dir>] [--also <finished run dir>]... -- <run_trial.py arguments>
# The step checkpoints go to the job's transient scratch (training.save_model_at_steps_dir), read there; the reader
# keeps the first and the last in <run_dir>/models. --also: the step-0 and best CKA of a finished run (the design's
# range check), written to <run_dir>/cka_<its name>.json.
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
RUN_DIR="$1"; shift
SOURCE=(); ALSO=()
while [ "$1" != "--" ] && [ $# -gt 0 ]; do
    case "$1" in
        --source) SOURCE=(--source "$2"); shift 2 ;;
        --also) ALSO+=("$2"); shift 2 ;;
        *) echo "job_traj.sh: unknown argument $1"; exit 2 ;;
    esac
done
[ "$1" = "--" ] && shift
# Jean Zay's TMPDIR is the node's shared /tmp, which filled up under 19 of 21 step-9/10 runs (2026-12-14, "file write
# failed" at the per-step checkpoints): there the per-job Lustre JOBSCRATCH (removed with the job) holds them
STEPDIR="${JOBSCRATCH:-${TMPDIR:-$SCRATCH}}/ft_edge_steps_${SLURM_JOB_ID:-$$}"
echo "site=${CCORCH_SITE:-?} host=$(hostname) run_dir=$RUN_DIR stepdir=$STEPDIR args: $*"
python sweep/run_trial.py "$@" --hp "training.save_model_at_steps_dir=$STEPDIR"; RC=$?
# a run that blows up is still read on the checkpoints it saved before the blow-up (listed apart, never dropped)
python analysis/ft_edge/trajectory.py "$RUN_DIR" --ckpt-dir "$STEPDIR" "${SOURCE[@]}"; TRC=$?
rm -rf "$STEPDIR"     # transient reader inputs of this job only; the read and the kept steps are in the run dir
[ "$TRC" -eq 0 ] || exit "$TRC"
[ "$RC" -eq 0 ] || exit "$RC"   # the training failure stays the job's state
for d in "${ALSO[@]}"; do
    python analysis/ft_edge/trajectory.py "$d" --best-only --out "$RUN_DIR/cka_$(basename "$d").json" || exit $?
done
