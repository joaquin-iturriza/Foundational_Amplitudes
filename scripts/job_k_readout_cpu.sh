#!/bin/bash
#SBATCH --job-name=k_readout
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=k_readout_%j.out
#SBATCH --error=k_readout_%j.out
# plan loop_r: a V/B run and a V/B/K run on the same pool (e.g. two job_config_smoke_cpu.sh run dirs) predicted by
# tools/eval_delta.py on CPU, then analysis/loop_r/check_k_readout.py: does the K run's evaluation give back V/B?
#     site submit <site> FA scripts/job_k_readout_cpu.sh -- <V/B run dir> <V/B/K run dir>
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
O="$SCRATCH/zz_kread_${SLURM_JOB_ID:-$$}"
python tools/eval_delta.py --out-dir "$O/a" "$1" && python tools/eval_delta.py --out-dir "$O/b" "$2" \
  && python analysis/loop_r/check_k_readout.py "$(ls -d "$O"/a/*/ | head -1)" "$(ls -d "$O"/b/*/ | head -1)"   # eval_delta writes <out>/<sweep>__<trial>/
RC=$?; echo "KREAD_EXIT $RC"; exit $RC
