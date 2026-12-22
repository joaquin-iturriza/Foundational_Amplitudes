#!/bin/bash
#SBATCH --job-name=ft_edge_h20
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
# ft_edge step 20 (analysis/ft_edge/step20_design.txt, revision 2): h8_read.py --hess (Hessian and Gauss-Newton Lanczos) at
# the step-1 checkpoints of the fitted-head (LPmu) and parent's-head (Cmu) fine-tunes on the squared error.
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
echo "site=${CCORCH_SITE:-?} host=$(hostname)"
python analysis/ft_edge/h8_read.py --hess \
  runs/ftedge_s18_ft_ee_ttbar_nlo/trial_1151{0,1,2} runs/ftedge_s18_ft_ee_ttbar_nlo/trial_1152{0,1,2}
