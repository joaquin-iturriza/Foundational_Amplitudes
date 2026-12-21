#!/bin/bash
#SBATCH --job-name=zero_shot_parent
#SBATCH --cpus-per-task=3
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=zero_shot_parent_%j.out
#SBATCH --error=zero_shot_parent_%j.out
#
# Real zero-shot of one or more pretrainings on the multiplicity probes (D55; tools/zero_shot_parent.py), each built
# from the pretraining's own config: u dbar -> W+ 4g (one emission past rung 9's W+3g) and the Z+ng probes.
#   site submit <site> FA scripts/job_zero_shot_parent.sh --env PARENTS=runs/tp3_jcaus_r9/trial_0073,runs/tp3_gstd_r9/trial_0073
# PARENTS: comma-separated pretraining run dirs (relative to the checkout or absolute; also accepted as arguments).
# PROBES: comma-separated probe names (default below), each recipes/transfer_probe_<probe>.yaml.

_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
TMPDIR="${TMPDIR:-/tmp}"
PROBES=${PROBES:-udbar_Wgggg,uubar_Zg,uubar_Zgg,uubar_Zggg,uubar_Zgggg,uubar_Zggggg}
recipes=$(for p in ${PROBES//,/ }; do echo recipes/transfer_probe_$p.yaml; done)
# PROBE_RECIPES: comma-separated recipe paths, in place of PROBES (e.g. the data-saving targets)
[ -n "${PROBE_RECIPES:-}" ] && recipes=${PROBE_RECIPES//,/ }
for parent in ${PARENTS//,/ } "$@"; do
  # a missing parent fails the job (it exited 0 before, design-reviewer 2026-12-21)
  [ -f "$parent/data_stats.json" ] || { echo "ZERO_SHOT_MISSING $parent"; rc=1; continue; }
  # ZS_ARGS: extra zero_shot_parent.py flags (e.g. --split test --eval-subsample 10000); ZS_SAVE: per-probe npz under $SCRATCH
  # ZS_SAVE_PER_PARENT=1: each parent its own folder $SCRATCH/$ZS_SAVE/<run name>, the folder under runs/ (several parents
  # read on the same probes would overwrite each other's <probe>.npz in one folder)
  save=${ZS_SAVE:+$SCRATCH/$ZS_SAVE}
  [ -n "${ZS_SAVE_PER_PARENT:-}" ] && [ -z "$save" ] && { echo "ZS_SAVE_PER_PARENT needs ZS_SAVE"; exit 2; }
  [ -n "${ZS_SAVE_PER_PARENT:-}" ] && save="$save/$(echo "$parent" | sed -E 's#^(.*/)?runs/([^/]+)/.*#\2#')"
  python tools/zero_shot_parent.py --parent "$parent" ${ZS_ARGS:-} ${save:+--save-dir "$save"} $recipes | tee "$TMPDIR/zs_$$.out"
  # a probe that errors makes the job fail (2026-12-02: 65 of 65 refused at lap_pe_basis and the job ended exit 0)
  grep '^ZERO_SHOT ' "$TMPDIR/zs_$$.out" | grep -q '"error"' && { echo "ZERO_SHOT_ERRORS $parent"; rc=1; }
done
exit ${rc:-0}
