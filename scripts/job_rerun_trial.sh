#!/bin/bash
#SBATCH --job-name=rerun_trial
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --gres=gpu:1
# Rerun a pruned trial from its own config.yaml (sweep/prune.py keeps every trial's config; CLAUDE.md: "Need
# another trial's model? Rerun it from its config"), cold, into <trial>_rerun next to it; then its Delta eval.
#     site submit <site> FA scripts/job_rerun_trial.sh -- runs/<sweep>/trial_N [<parent checkpoint>|-] [<n>]
# The optional third argument n reruns it again into <trial>_rerun<n> (a repeat of a rerun off its record).
# The optional second argument re-points fine_tune.pretrained_path (a trial copied from another site names that
# site's parent path), relative to the checkout.
# Anything after the third argument is passed to run.py as Hydra overrides (e.g. another recipe for a parent built on
# this trial's config: data.processes_file=recipes/<r>.yaml, re-rooted on this checkout; training.iterations=50 for a
# smoke); with overrides, n names the run directory (<trial>_rerun<n>).
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
T="$PROJECT_DIR/$1"
test -f "$T/config.yaml" || { echo "no $T/config.yaml"; exit 1; }
R="${T}_rerun${3:-}"
P2="${2:-}"   # the parent re-point, read before the shift below clears the positionals
shift 3 2>/dev/null || shift $#
EXTRA=("${@/#data.processes_file=recipes\//data.processes_file=$PROJECT_DIR/recipes/}")
if [ -e "$R" ] || [ -L "$R" ]; then
    # a failed start of this same rerun (no stats, no checkpoint, untouched for 15 min): our own debris, removed with a
    # manifest line so the resubmission runs (2026-12-09: 78 starts that died on incomplete parents); anything else stays
    RL=$(readlink -f "$R")
    if [ ! -e "$RL/data_stats.json" ] && [ -z "$(find "$RL" -name '*.pt*' -print -quit 2>/dev/null)" ] \
        && [ -z "$(find "$RL" -newermt '-15 min' -print -quit 2>/dev/null)" ]; then
        mkdir -p "$SCRATCH/zz_cc_disk"
        printf '%s\t%s\t%s\n' "$(date -Is)" "$(du -sb "$RL" 2>/dev/null | cut -f1)" "$RL" >> "$SCRATCH/zz_cc_disk/deleted_failed_starts.tsv"
        echo "removing failed start $R ($RL): $(find "$RL" -type f 2>/dev/null | wc -l) files"
        rm -rf "$RL"; rm -f "$R"
    else
        echo "$R exists"; exit 1
    fi
fi
PARENT=()
# a copied trial names the other site's recipe path: re-root it on this checkout
PF=$(grep -m1 "processes_file:" "$T/config.yaml" | sed "s/.*processes_file: *//")
[ -n "$PF" ] && [ ! -e "$PF" ] && ! grep -q "^data.processes_file=" <<<"$(printf '%s\n' "${EXTRA[@]}")" && PARENT+=(data.processes_file="$PROJECT_DIR/recipes/${PF##*/recipes/}")
[ -n "$P2" ] && [ "$P2" != "-" ] && PARENT+=(fine_tune.pretrained_path="$PROJECT_DIR/$P2")
# a trial moved from another site (site copy) names its parent under that site's checkout: re-root it under runs/ here
PP=$(grep -m1 "pretrained_path:" "$T/config.yaml" | sed "s/.*pretrained_path: *//")
{ [ -z "$P2" ] || [ "$P2" = "-" ]; } && [ -n "$PP" ] && [ "$PP" != null ] && [ ! -e "$PP" ] && PARENT+=(fine_tune.pretrained_path="$PROJECT_DIR/runs/${PP##*/runs/}")
# the effective parent must be a whole run (data_stats.json, tokenizer), not a checkpoint-only copy: fail before
# any run dir is made, so a resubmit after completing the parent is not refused by "$R exists" (2026-12-09: 78
# redo825 fine-tunes on Jean Zay, parents ltu_pre_maitre_T/TL3, ltu_pre_vb_TL1 holding only models/)
PT=$(printf '%s\n' "${PARENT[@]}" "${EXTRA[@]}" | sed -n 's/^fine_tune.pretrained_path=//p' | tail -1); PT="${PT:-$PP}"
[ -n "$PT" ] && [ "$PT" != null ] && { test -f "$(dirname "$(dirname "$PT")")/data_stats.json" || { echo "parent $(dirname "$(dirname "$PT")") has no data_stats.json (incomplete copy?)"; exit 1; }; }
# D746 carried to a fine-tune searched before it (target_stats: own, refused by experiment.refuse_per_process_std):
# the target takes the parent's pooled statistics, as every later fine-tune config writes (2026-12-09: the 147
# ltumk_slim_ft* reruns of the fixed-batch study)
grep -q "pretrained_path:" "$T/config.yaml" && grep -qE "^\s*target_stats: *own\s*$" "$T/config.yaml" \
    && ! printf '%s\n' "${EXTRA[@]}" | grep -q "fine_tune.target_stats=" \
    && { echo "D746: target_stats own -> parent_shared"; PARENT+=(fine_tune.target_stats=parent_shared); }
# a fine-tune from before the head map (2026-11-12) loaded the parent's readout unchanged: rerun it the same way
grep -q "pretrained_path:" "$T/config.yaml" && ! grep -q "map_head:" "$T/config.yaml" && PARENT+=(+fine_tune.map_head=false)
# a seed rerun is a new run: it draws its training rows by its seed (D907; run.py sets it on a pre-D907 config) unless
# the overrides set data.train_draw; a rerun with no seed override rebuilds the trial itself and keeps its config's rows
# (a pre-D907 config: the first rows, set here because run.py would otherwise draw them by seed)
if ! printf '%s\n' "${EXTRA[@]}" | grep -qE "^\+*(seed|data\.train_draw)=" && ! grep -q "train_draw:" "$T/config.yaml"; then
    PARENT+=(+data.train_draw=prefix)
fi
# FA_RUNS_ON_SCRATCH=1 (site submit --env): the run dir lives under $SCRATCH/runs/ and runs/ holds a symlink to it,
# one WORK file instead of ~34 (Jean Zay WORK out of inodes, 2026-12-09); archived to STORE once read, before the
# SCRATCH purge (scripts/archive_runs.sh, item jz_archive_store)
RR="$R"
if [ "${FA_RUNS_ON_SCRATCH:-0}" = 1 ]; then
    RR="$SCRATCH/${R#$PROJECT_DIR/}"
    test -e "$RR" && { echo "$RR exists"; exit 1; }
    mkdir -p "$(dirname "$RR")" && ln -s "$RR" "$R" || { echo "cannot link $R -> $RR"; exit 1; }
fi
# Hydra's own files (.hydra/, run.log) on the node's local disk: EOS refused new files there twice (I/O error 5,
# FA-lxplus-9f778f21, 4b765eb0, a18ab984) before the run started
python run.py --config-path "$T" --config-name config run_dir="$RR" warm_start_idx=null \
    hydra.run.dir="${_CONDOR_SCRATCH_DIR:-${TMPDIR:-/tmp}}/hydra_rerun_$$" \
    base_dir="$PROJECT_DIR" training.is_dyhpo_run=false plot=true training.result_path="$RR/result.json" training.allow_tf32=false \
    "${PARENT[@]}" "${EXTRA[@]}"   # TF32 off whatever the trial's own config says (D829)
OUT=$(python tools/eval_delta.py --out-dir "$SCRATCH/zz_delta" "$R"); echo "$OUT"
# the supervisor's end marker: RUN_SUMMARY carries no rc field, so a clean rerun says so here
grep -q "^EVAL_DELTA_DONE 1/1" <<<"$OUT" && echo RUN_DONE
