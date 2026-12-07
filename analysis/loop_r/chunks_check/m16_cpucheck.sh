#!/bin/bash
#SBATCH --job-name=m16_cpucheck
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=m16_cpucheck_%j.out
#SBATCH --error=m16_cpucheck_%j.out
# loop_r step 16 CPU launch-path check (D395) of data.target_loop_subtract, one run line per job: the CPU config smoke
# (2 steps, predictions saved), eval_delta on its run dir (frozen stats), then analysis/loop_r/sub_check.py.
#   site submit <site> FA analysis/loop_r/chunks_check/m16_cpucheck.sh --item loop_r -- <chunk.txt> <probe>
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"; set -o pipefail
read -r CFG NAME STEPS HP < "$1"; PROBE=$2
out=$(bash scripts/job_config_smoke_cpu.sh "$CFG" 2 $HP evaluation.save_predictions=true 2>&1); rc=$?
echo "$out" | grep -E "target_loop_subtract|SMOKE|Error|error" | tail -20
[ $rc = 0 ] || exit $rc
RD=$(echo "$out" | grep -o 'RUN_DONE .*' | cut -d' ' -f2)
EV="$SCRATCH/zz_delta/zz_m16check_$(basename "$RD")"
python tools/eval_delta.py --out-dir "$EV" "$RD" 2>&1 | grep -E "target_loop_subtract|Saved|Error" | tail -8 || exit 1
python analysis/loop_r/sub_check.py "$PROBE" "$RD" "$EV" || exit 1
echo "RUN_DONE m16_cpucheck $NAME"   # the supervisor's end marker (projects.toml end_markers)
