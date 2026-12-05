#!/bin/bash
#SBATCH --job-name=cpu_cmd
#SBATCH --cpus-per-task=1
#SBATCH --time=04:00:00
#SBATCH --output=cpu_cmd_%j.out
#SBATCH --error=cpu_cmd_%j.out
# CPU only: runs its arguments in the checkout (site env active), for a CPU command on a site with no `site run --job`
# (lxplus).   site submit <site> FA scripts/job_cpu_cmd.sh --item ITEM -- python tools/<tool>.py <args>
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$PROJECT_DIR"
"$@"
