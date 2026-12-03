#!/bin/bash
#SBATCH --job-name=target_hists_cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.out
# analysis/preproc_settle/target_hists.py as a CPU job (its maitre-remote step rebuilds trained runs: more than the
# 2 GB of a 1-CPU `site run --job`):
#     site submit <site> FA scripts/job_target_hists_cpu.sh -- maitre-remote <python target_hists.py maitre-spec>
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
python analysis/preproc_settle/target_hists.py "$@"
