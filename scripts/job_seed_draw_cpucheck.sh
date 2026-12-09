#!/bin/bash
#SBATCH --job-name=fa_seed_draw_cpucheck
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=fa_seed_draw_cpucheck_%j.out
#SBATCH --error=fa_seed_draw_cpucheck_%j.out
# D395 CPU launch-path check of data.train_draw=seed (D907, plan kit_twoloop_data): per sweep config, the 2-step smoke
# (scripts/job_config_smoke.sh: composition, model build, forward, backward, evaluation) at seeds 42 and 43 with
# predictions saved, then the train pool rows each seed trained on (preds_train.npz pool_row) and whether val and test
# hold the same rows at both seeds.
#   site submit <site> FA scripts/job_seed_draw_cpucheck.sh --item kit_twoloop_data -- sweep/sweep_config_A.yaml ...
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
export SMOKE_PRE="data.train_subsample=100 data.eval_subsample=2000 training.batchsize=64 evaluation.batchsize=64"
ok=0
for CFG in "$@"; do
    runs=()
    for S in 42 43; do
        out=$(SMOKE_SUFFIX=_s$S bash scripts/job_config_smoke.sh "$CFG" 2 seed=$S evaluation.save_predictions=true 2>&1); rc=$?
        echo "$out" | grep -E "SMOKE|train split cut|Error|Traceback" | tail -8
        run=$(echo "$out" | sed -n 's/^RUN_DONE //p')
        [ "$rc" = 0 ] && [ -n "$run" ] && runs+=("$run") || echo "SEEDDRAW_FAIL smoke $CFG seed=$S rc=$rc"
    done
    [ "${#runs[@]}" = 2 ] || continue
    python - "$CFG" "${runs[@]}" <<'EOF' && ok=$((ok + 1))
import sys, numpy as np
cfg, a, b = sys.argv[1:]
z = {(r, s): np.load(f"{r}/preds_{s}.npz") for r in (a, b) for s in ("train", "val", "test")}
ta, tb = (np.sort(np.ravel(z[(r, "train")]["pool_row"])) for r in (a, b))
print("TRAIN_ROWS seed42", len(ta), ta[:20].tolist())
print("TRAIN_ROWS seed43", len(tb), tb[:20].tolist())
same = {s: np.array_equal(np.ravel(z[(a, s)]["pool_row"]), np.ravel(z[(b, s)]["pool_row"]))
        and np.array_equal(np.ravel(z[(a, s)]["raw_truth"]), np.ravel(z[(b, s)]["raw_truth"])) for s in ("val", "test")}
shared = len(set(ta.tolist()) & set(tb.tolist()))
print(f"SEEDDRAW {cfg}: train rows shared {shared}/{len(ta)}, prefix 0..{len(ta) - 1}: "
      f"{np.array_equal(ta, np.arange(len(ta)))}/{np.array_equal(tb, np.arange(len(tb)))}, val same {same['val']}, "
      f"test same {same['test']}")
sys.exit(0 if shared < len(ta) and same["val"] and same["test"] else 1)
EOF
    [ $? = 0 ] && echo "SEEDDRAW_OK $CFG" || echo "SEEDDRAW_FAIL rows $CFG"
done
echo "SEEDDRAW_DONE $ok/$#"
[ "$ok" = "$#" ] && echo "RUN_DONE seed_draw_check"
