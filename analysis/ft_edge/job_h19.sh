#!/bin/bash
#SBATCH --job-name=ft_edge_h19
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
# ft_edge step 19 (analysis/ft_edge/step19_design.txt, revision 3): h8_read.py --step1 on the fitted-head fine-tune on
# the squared error (LPmu), its parent's-head counterpart (Cmu), from scratch (Smu) and the fitted head on the NLL (LP).
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
echo "site=${CCORCH_SITE:-?} host=$(hostname)"
python analysis/ft_edge/h8_read.py --step1 \
  runs/ftedge_s18_ft_ee_ttbar_nlo/trial_1151{0,1,2} runs/ftedge_s18_ft_ee_ttbar_nlo/trial_1152{0,1,2} \
  runs/ftedge_s18_scr_ee_ttbar_nlo/trial_1153{0,1,2} runs/ftedge_s17_ft_ee_ttbar_nlo/trial_1130{0,1,2}
