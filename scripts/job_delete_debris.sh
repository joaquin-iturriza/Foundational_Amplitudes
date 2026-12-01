#!/bin/bash
#SBATCH --job-name=delete_debris
#SBATCH --cpus-per-task=1
#SBATCH --time=04:00:00
#SBATCH --output=delete_debris_%j.out
#SBATCH --error=delete_debris_%j.out
#
# CPU only: deletes our own debris under D550 (tools/delete_debris.py: old smokes and probes, old-format memmap keys no
# live job names, scratch run dirs older than 3 days; never the scheduler logs, which analyses parse). Manifest first, in $SCRATCH/zz_cc_disk/deleted.tsv. DEBRIS_ARGS="--dry-run" lists only; DEBRIS_ARGS="--classes preds" DEBRIS_MANIFEST=deleted_preds.tsv deletes the stale zero-shot prediction dirs (D605); DEBRIS_CLASSES=run_preds the per-event predictions in run dirs (D678).

_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
mkdir -p "$SCRATCH/zz_cc_disk"
[ -n "$DEBRIS_VERIFIED" ] && echo "${DEBRIS_VERIFIED//,/ }" > "$SCRATCH/zz_cc_disk/runs_from_lxplus.verified"   # "<files>,<bytes>" checked on lxplus (D676)
eval "$(python -c 'import siteconf; print("export RESULTS_DIR=%s SWEEP_DIR=%s" % (siteconf.RESULTS_DIR, siteconf.SWEEP_DIR))')"   # run_preds roots
space() { df -B1M "$SCRATCH" | tail -1; command -v eos >/dev/null && eos root://eosuser.cern.ch quota "$PROJECT_DIR" 2>&1 | grep -E "^ project" | sed "s/\x1b\[[0-9;]*m//g"; }
space
python tools/delete_debris.py --manifest "$SCRATCH/zz_cc_disk/${DEBRIS_MANIFEST:-deleted.tsv}" ${DEBRIS_CLASSES:+--classes $DEBRIS_CLASSES} ${DEBRIS_ARGS:-}
rc=$?
space
exit $rc
