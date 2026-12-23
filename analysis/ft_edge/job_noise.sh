#!/bin/bash
# ft_edge step [19]: event_noise.py on each run dir given, one process per run; the results are the log's EVNOISE lines
#SBATCH --job-name=ft_edge_evnoise
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=%x_%j.out
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
RC=0
for d in ${NOISE_RUNS:?}; do python analysis/ft_edge/event_noise.py "$d" || { echo "EVNOISE_FAIL $d"; RC=1; }; done
exit $RC
