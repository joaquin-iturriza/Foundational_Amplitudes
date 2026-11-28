#!/bin/bash
#SBATCH --job-name=unshift_pools
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=unshift_pools_%j.out
#SBATCH --error=unshift_pools_%j.out
#
# CPU only (plan ladder_data_check, D111 on every pool): share UNSHIFT_PART of UNSHIFT_OF of the stored one-loop pools
# that carry the mass-scheme shift: Born sidecar (MadLoop re-evaluation where none matches), the pool corrected to
# stored - delta x Born, a re-evaluation check, the original deleted on a pass (tools/unshift_pools.py run).
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SETUPTOOLS_USE_DISTUTILS=stdlib
cd "$PROJECT_DIR"
[ "${UNSHIFT_MODE:-run}" = inventory ] && { python tools/unshift_pools.py inventory || exit 1; echo "UNSHIFT_POOLS_DONE"; exit 0; }
python tools/unshift_pools.py run --part "${UNSHIFT_PART:-0}" --of "${UNSHIFT_OF:-1}" ${UNSHIFT_ONLY:+--only "$UNSHIFT_ONLY"} || exit 1
echo "UNSHIFT_POOLS_DONE"
