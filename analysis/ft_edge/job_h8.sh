#!/bin/bash
#SBATCH --job-name=ft_edge_h8
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:30:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
# ft_edge step 18 premise: analysis/ft_edge/h8_read.py on the kept step-17 checkpoints of the run dirs given.
#   job_h8.sh <run_dir relative to the checkout> ...
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
echo "site=${CCORCH_SITE:-?} host=$(hostname) runs: $*"
python analysis/ft_edge/h8_read.py "$@"
