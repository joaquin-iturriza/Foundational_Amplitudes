#!/bin/bash
#SBATCH --job-name=eval_delta_cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
# tools/eval_delta.py as a CPU job with 8 GB (a 1-CPU `site run --job` has 2 GB: a D_train = 10^4 HETEROSC run exceeds it
# at its train sigma read, CC job 65511976; a GPU eval can queue for hours).
#     site submit <site> FA scripts/job_eval_delta_cpu.sh -- --out-dir '$SCRATCH/<dir>' <run_dir> [<run_dir> ...]
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
python tools/eval_delta.py "$@"
