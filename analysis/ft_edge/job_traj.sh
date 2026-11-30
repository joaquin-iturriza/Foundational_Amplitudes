#!/bin/bash
#SBATCH --job-name=ft_edge_traj
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:50:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
# Plan ft_edge step 2: one run (sweep/run_trial.py --detached, its arguments after the run dir), then the
# per-checkpoint read of that run (analysis/ft_edge/trajectory.py) in the same job, on the same GPU.
#   job_traj.sh <run_dir relative to the checkout> [--prune] -- <run_trial.py arguments>
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
RUN_DIR="$1"; shift
PRUNE=""
if [ "$1" = "--prune" ]; then PRUNE="--prune"; shift; fi
[ "$1" = "--" ] && shift
echo "site=${CCORCH_SITE:-?} host=$(hostname) run_dir=$RUN_DIR args: $*"
python sweep/run_trial.py "$@" || exit $?
python analysis/ft_edge/trajectory.py "$RUN_DIR" $PRUNE
