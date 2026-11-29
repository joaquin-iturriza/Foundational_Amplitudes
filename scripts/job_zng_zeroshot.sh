#!/bin/bash
#SBATCH --job-name=zng_zeroshot
#SBATCH --cpus-per-task=4   # lxplus GPU slots take <= 4 CPUs (5 left FA-lxplus-42c1645f unmatched)
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=zng_zeroshot_%j.out
#SBATCH --error=zng_zeroshot_%j.out
#
# zng_uq_benchmark step 3: the catalog_v4 pretraining (trial 1262, its sigma stage: mu frozen, sigma calibrated, D70)
# zero-shot on the UQ repo's q qbar -> Z+1..4g test events (Zenodo 16793011, their split; no Z+ng in its catalog),
# each event's prediction kept (tools/zero_shot_parent.py --save-dir; t, q, s in ln|M|^2), read by
# analysis/zng_uq/benchmark.py collect.
#   site submit ccin2p3 FA scripts/job_zng_zeroshot.sh --item zng_uq_benchmark -- [n test events, default 1000000]
# preproc_settle's Z+ng parents n<=k (one (mu, sigma) pooled over their n, data.shared_standardization): --env
# ZNG_PARENT=<run dir>/sigma_stage ZNG_OUT=runs/kit/zng_joint_<parent>_n<NTEST> ZNG_PROCS="zg .. <k+1 gluons>": each n
# of its recipe and n=k+1 zero-shot, all at the parent's pooled statistics
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
NTEST="${1:-1000000}"
P="${ZNG_PARENT:-runs/catalog_v4_long/best_cov_v4_long_hpo8_cc_68224_trial_1262/sigma_stage}"
OUT="${ZNG_OUT:-runs/kit/zng_zeroshot_1262_n${NTEST}}"
# a parent trained elsewhere and site-copied needs its training recipe too (runs/kit/recipes/<run>.yaml, job_kit.sh)
PR=$(python -c "import sys,siteconf;from omegaconf import OmegaConf as O;print(siteconf._expand_str(str(O.load(sys.argv[1]).data.get('processes_file'))))" "$P/config.yaml")
[ "$PR" = None ] || [ -f "$PR" ] || { echo "ZNG_ZEROSHOT_FAIL parent recipe $PR missing: site copy it with the parent"; exit 1; }
R="$OUT/recipes"; mkdir -p "$R" "$OUT/preds"
for p in ${ZNG_PROCS:-zg zgg zggg zgggg}; do
    printf 'processes:\n- name: kit_uq_%s__me2\n  sqrts: [1000, 1000]\n  n_train: 500000\n  n_val: 100000\n  n_test: %s\n' \
        "$p" "$NTEST" > "$R/kit_uq_${p}__me2.yaml"
done
python tools/zero_shot_parent.py --parent "$P" --split test --eval-subsample "$NTEST" --save-dir "$OUT/preds" \
    --allow-physics-mismatch "Zenodo 16793011 events: |M|^2 equals our MadGraph d d~ > Z+ng to 1.4e-14 (FA-ccin2p3-32145d4b)" \
    $(for p in ${ZNG_PROCS:-zg zgg zggg zgggg}; do echo "$R/kit_uq_${p}__me2.yaml"; done) || exit 1
echo "ZNG_ZEROSHOT_DONE $OUT"
