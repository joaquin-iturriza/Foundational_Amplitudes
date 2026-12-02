#!/bin/bash
#SBATCH --job-name=audit_pools
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --output=audit_pools_%j.out
#SBATCH --error=audit_pools_%j.out
#
# CPU only: one shard of tools/audit_pools.py over the recipes in AUDIT_RECIPES (space-separated; default catalog_case's
# training recipes and probes), AUDIT_SHARD=K/N; per-pool lines also in $SCRATCH/audit_pools/shard_<crc>_K_N.jsonl.
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$PROJECT_DIR"
# training recipes: every role; held-out and probe recipes: the val and test pools the zero-shot reads load
R=${AUDIT_RECIPES:-"recipes/catalog_v4_train.yaml recipes/catalog_daniel_train_nob.yaml recipes/catalog_daniel_heldout_nob.yaml:val,test $(ls recipes/catalog_case_probes/*_nob.yaml | sed 's/$/:val,test/' | tr '\n' ' ')"}
# a standalone pruned after generation (D208) is rebuilt node-local for the label and card checks, then removed
export AUDIT_BUILD_DIR="${TMPDIR:-$SCRATCH}/audit_mg_${SLURM_JOB_ID:-$$}"
trap 'rm -rf "$AUDIT_BUILD_DIR"' EXIT
python tools/audit_pools.py $R --shard "${AUDIT_SHARD:-0/1}" ${AUDIT_ARGS:-}
rc=$?
[ $rc -eq 3 ] && { echo "AUDIT_JOB_DONE: pools failed (listed above; a result, not a job failure)"; exit 0; }
exit $rc
