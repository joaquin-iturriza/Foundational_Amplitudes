#!/bin/bash
#SBATCH --job-name=gpu_cmd
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=gpu_cmd_%j.out
#SBATCH --error=gpu_cmd_%j.out
# One GPU: runs its arguments in the checkout (site env active), for a one-off GPU command (a short re-read, not training).
#   site submit <site> FA scripts/job_gpu_cmd.sh --item ITEM -- python run.py <overrides>
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$PROJECT_DIR"
"$@"
