#!/bin/bash
# ft_edge step 26 B and C: s26_start.py start, then momentum, each on the runs of a committed args file (one line of run dirs).
#   site submit ... --env S26_START=<file> --env S26_MOMENTUM=<file> [--env S26_OUT=<dir>]
#SBATCH --job-name=ft_edge_s26
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=%x_%j.out
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
OUT="${S26_OUT:-runs/ftedge_s26_start}"; RC=0
[ -n "$S26_START$S26_MOMENTUM" ] || { echo "S26_FAIL no args file"; exit 2; }
if [ -n "$S26_START" ]; then python analysis/ft_edge/s26_start.py start "$OUT" $(cat "$S26_START") || RC=1; fi
if [ -n "$S26_MOMENTUM" ]; then python analysis/ft_edge/s26_start.py momentum "$OUT" $(cat "$S26_MOMENTUM") || RC=1; fi
exit $RC
