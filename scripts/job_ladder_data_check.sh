#!/bin/bash
#SBATCH --job-name=ladder_data_check
#SBATCH --cpus-per-task=6
#SBATCH --time=02:00:00
#SBATCH --output=ladder_data_check_%j.out
#SBATCH --error=ladder_data_check_%j.out
#
# CPU only (plan ladder_data_check): MadLoop re-evaluates every event of the ladder's one-loop pools ee_dd_nlo and
# ee_bb_nlo (train, val, test; six subprocesses at once), the stored target checked and c0, delta and the Born kept
# (analysis/transfer/ladder_data_check.py job). Writes $SCRATCH/zz_ldc, the pools' Born sidecars, the two standalones.
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SETUPTOOLS_USE_DISTUTILS=stdlib
cd "$PROJECT_DIR"
python analysis/transfer/ladder_data_check.py job || exit 1
echo "LADDER_DATA_CHECK_DONE"
