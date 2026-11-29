#!/bin/bash
#SBATCH --job-name=pre_h5
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=pre_h5_%j.out
#SBATCH --error=pre_h5_%j.out
#
# preproc_settle (D624-D626): one catalog H5 one-loop run, fine-tuned from a catalog cell parent or from scratch on
# that parent's config, on the 28 held-out one-loop classes of recipes/catalog_v4_heldout_H5.yaml at D_ft training
# events per class, 50 epochs at the parent's batch, validation and test on the first 2000 events per class (the
# zero-shot reads' count, tools/catalog_ft.py's convention). The parent's config is the base, so every key not set here
# (its arm's target keys, the sign head, in memory) is the parent's.
#     site submit <site> FA scripts/job_pre_h5.sh --item preproc_settle -- <parent run dir> <D_ft> <ft|scratch> <tag> [key=value ...]
# ft: the parent's best weights, target and off-shellness statistics own, lr 0.1 x the parent's (fine_tune.lr_scale);
# scratch: the same config with no weights, at the parent's lr. Run dir runs/catalog_v4_long/pre_h5_<tag>.
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
PARENT="$1"; D="$2"; MODE="$3"; TAG="$4"; shift 4
[ -e "$PARENT/config.yaml" ] || { echo "no parent config $PARENT/config.yaml"; exit 2; }
[[ "$D" =~ ^[0-9]+$ ]] || { echo "D_ft is an integer"; exit 2; }
case "$TAG" in ""|*[!a-z0-9_]*) echo "tag: lower-case letters, digits, _"; exit 2 ;; esac
RECIPE="$PROJECT_DIR/recipes/catalog_v4_heldout_H5.yaml"
OUT="$PROJECT_DIR/runs/catalog_v4_long/pre_h5_$TAG"
# 50 epochs (D563) of the run's training events at the parent's batch
T=$(python -c "import math, sys, yaml
n = len(yaml.safe_load(open(sys.argv[1]))['processes']); b = yaml.safe_load(open(sys.argv[2]))['training']['batchsize']
print(math.ceil(50 * n * int(sys.argv[3]) / b))" "$RECIPE" "$PARENT/config.yaml" "$D") || exit 2
T="${PRE_H5_STEPS:-$T}"   # the D395 smoke's ~50 steps (site submit --env PRE_H5_STEPS=50)
case "$MODE" in
    ft) PT=; for f in model_run0_best.pt model_run0_best.pt.gz; do [ -z "$PT" ] && [ -e "$PARENT/models/$f" ] && PT="$PROJECT_DIR/$PARENT/models/$f"; done
        [ -n "$PT" ] || { echo "ft: no model_run0_best.pt in $PARENT/models"; exit 2; }
        FT=(fine_tune.pretrained_path="$PT" fine_tune.target_stats=own fine_tune.offshell_stats=own fine_tune.lr_scale=0.1) ;;
    scratch) FT=(fine_tune.pretrained_path=null) ;;
    *) echo "mode ft or scratch"; exit 2 ;;
esac
echo "PRE_H5 parent=$PARENT D_ft=$D steps=$T mode=$MODE args: $*"
python run.py --config-path "$PROJECT_DIR/$PARENT" --config-name config run_dir="$OUT" run_name=null warm_start_idx=null \
    base_dir="$PROJECT_DIR" training.is_dyhpo_run=false training.increment_steps=null training.iterations="$T" \
    training.result_path="$OUT/result.json" data.processes_file="$RECIPE" ++data.train_subsample="$D" \
    ++data.eval_subsample=2000 "${FT[@]}" "$@"
RC=$?
# the supervisor's clean-end marker, only on success
[ "$RC" -eq 0 ] && echo "RUN_DONE $OUT"
exit $RC
