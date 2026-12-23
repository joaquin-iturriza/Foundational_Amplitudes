#!/bin/bash
# ft_edge step 22 Part C: one step-21 run continued from its step-23320 checkpoint to 34000 in a new run dir, gated,
# then its trajectory read (analysis/ft_edge/cont_run.py; exit 3: the gate refused, nothing trained).
#   bash analysis/ft_edge/job_cont.sh <step-21 run dir> <new run dir runs/ftedge_s22_cont_<arm>_ee_ttbar_nlo/trial_<idx>> [cont_run.py options]
#SBATCH --job-name=ft_edge_cont
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=%x_%j.out
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
# the loop's step checkpoints on the job's transient scratch, as job_traj.sh's (kept gzipped in <new>/read/models)
export CONT_STEPDIR="${JOBSCRATCH:-${TMPDIR:-$SCRATCH}}/ft_edge_cont_${SLURM_JOB_ID:-$$}"
echo "site=${CCORCH_SITE:-?} host=$(hostname) orig=$1 new=$2 stepdir=$CONT_STEPDIR"
python analysis/ft_edge/cont_run.py "$@"; RC=$?
rm -rf "$CONT_STEPDIR"   # this job's transient inputs only
exit $RC
