#!/bin/bash
#SBATCH --job-name=fa_u2_cpucheck
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=fa_u2_cpucheck_%j.out
#SBATCH --error=fa_u2_cpucheck_%j.out
# D395 CPU launch-path check of data.target_loop_subtract=U2 (plan kit_twoloop_data steps 12, 16: scratch and fine-tune configs): per sweep config, the
# 2-step smoke (scripts/job_config_smoke.sh: composition, U2 sidecar built and subtracted, forward, backward, evaluation
# with U2 added back), then tools/eval_delta.py --kit-hard on that run (the hard_test pool with its U2 sidecar).
#   site submit <site> FA scripts/job_u2_cpucheck.sh --item kit_twoloop_data -- sweep/sweep_config_ho2_scrU2_<t>_n<D>.yaml ...
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
export SMOKE_PRE="data.train_subsample=100 data.eval_subsample=2000 training.batchsize=64 evaluation.batchsize=64"
ok=0
for CFG in "$@"; do
    out=$(bash scripts/job_config_smoke.sh "$CFG" 2 2>&1); rc=$?
    echo "$out" | grep -E "SMOKE|target_loop_subtract|Error|Traceback" | tail -20
    run=$(echo "$out" | sed -n 's/^RUN_DONE //p')
    [ "$rc" = 0 ] && [ -n "$run" ] || { echo "U2CHECK_FAIL smoke $CFG rc=$rc"; continue; }
    python tools/eval_delta.py --out-dir "$SCRATCH/zz_u2check/$(basename "$run")" --kit-hard "$run" 2>&1 \
        | grep -E "EVAL_DELTA|target_loop_subtract|Error|Traceback|assert" | tail -10
    rc_ed=${PIPESTATUS[0]}
    # the readout: every preds file scored the exact truth and carries U2 as its offset (step 16 design review)
    python -c "
import glob, sys, numpy as np
fs = sorted(glob.glob(sys.argv[1] + '/**/preds_*.npz', recursive=True) + glob.glob(sys.argv[2] + '/preds_*.npz'))
bad = 0
for f in fs:
    z = np.load(f); k = str(z['truth_kind']) if 'truth_kind' in z else 'rebuilt'; off = 'offset' in z and bool(np.any(z['offset'] != 0))
    print('PREDS', f, k, 'offset' if off else 'NO_OFFSET'); bad += k != 'exact' or not off
sys.exit(1 if bad or not fs else 0)" "$SCRATCH/zz_u2check/$(basename "$run")" "$run"; rc_pr=$?
    [ "$rc_ed" = 0 ] && [ "$rc_pr" = 0 ] && ok=$((ok + 1)) && echo "U2CHECK_OK $CFG" || echo "U2CHECK_FAIL eval_delta/preds $CFG"
done
echo "U2CHECK_DONE $ok/$#"
[ "$ok" = "$#" ] && echo "RUN_DONE u2check"
