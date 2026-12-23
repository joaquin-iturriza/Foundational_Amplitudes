#!/bin/bash
# ft_edge step 24, read 8: rounding_read.py on each continuation dir given, one process per run; the results are the ROUNDING lines
#SBATCH --job-name=ft_edge_rounding
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=%x_%j.out
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
RC=0
for d in ${ROUND_RUNS:?}; do python analysis/ft_edge/rounding_read.py "$d" || { echo "ROUNDING_FAIL $d"; RC=1; }; done
exit $RC
