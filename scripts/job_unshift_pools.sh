#!/bin/bash
#SBATCH --job-name=unshift_pools
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --tmp=8G                  # node-local $TMPDIR for the rebuild mode's MadEvent run dirs
#SBATCH --output=unshift_pools_%j.out
#SBATCH --error=unshift_pools_%j.out
#
# CPU only (plan ladder_data_check, D111 on every pool): share UNSHIFT_PART of UNSHIFT_OF of the stored one-loop pools
# that carry the mass-scheme shift: Born sidecar (MadLoop re-evaluation where none matches), the pool corrected to
# stored - delta x Born, a re-evaluation check, the original deleted on a pass (tools/unshift_pools.py run).
# UNSHIFT_MODE: run (default), inventory, trace (analysis/transfer/unshift_trace.py), revert-failed, rebuild.
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SETUPTOOLS_USE_DISTUTILS=stdlib
cd "$PROJECT_DIR"
case "${UNSHIFT_MODE:-run}" in
  inventory)     python tools/unshift_pools.py inventory || exit 1 ;;
  trace)         python analysis/transfer/unshift_trace.py || exit 1 ;;
  revert-failed) python tools/unshift_pools.py revert-failed || exit 1 ;;
  rebuild)       # regenerate with the fixed generator the pools of UNSHIFT_SPEC named in UNSHIFT_REBUILD (roles UNSHIFT_ROLES;
                 # the old files go to datasets/quarantine), as the batch's non-reproducing pools are;
                 # MadEvent run dirs on node-local $TMPDIR, never the shared /sps (D180, as job_lhe_parts.sh)
                 [ -n "$TMPDIR" ] && [ -d "$TMPDIR" ] && export AMP_LHE_WORK_DIR="${AMP_LHE_WORK_DIR:-$TMPDIR/lhe_work_${SLURM_JOB_ID:-$$}}"
                 python prebuild_recipes.py "$UNSHIFT_SPEC" --workers "${SLURM_CPUS_PER_TASK:-8}" --rebuild-roles "${UNSHIFT_ROLES:-val,test}" \
                   $(for n in $UNSHIFT_REBUILD; do echo --rebuild "$n"; done) || exit 1
                 python tools/write_own_alphas.py "$UNSHIFT_SPEC" || exit 1 ;;
  run)           python tools/unshift_pools.py run --part "${UNSHIFT_PART:-0}" --of "${UNSHIFT_OF:-1}" ${UNSHIFT_ONLY:+--only "$UNSHIFT_ONLY"} || exit 1 ;;
  *)             echo "unknown UNSHIFT_MODE=$UNSHIFT_MODE (inventory|trace|revert-failed|rebuild|run)"; exit 2 ;;
esac
echo "UNSHIFT_POOLS_DONE"
