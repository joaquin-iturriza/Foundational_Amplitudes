#!/bin/bash
#SBATCH --job-name=ltu_refit
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:45:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
# loop_transfer_uudd step 37 (design rev 3.3 (4)): step 0 and best of finished runs by analysis/ft_edge/trajectory.py
# --best-only (P_T's frozen-trunk ridge refit), each into <run_dir>/trajectory.json; a GPU job because the read OOMs
# in the CC CPU partition's memory (FA-ccin2p3-23b5e79d, 2026-12-21).
#   job_refit.sh <finished run dir> ...
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
for d in "$@"; do
    python analysis/ft_edge/trajectory.py "$d" --best-only || exit $?
    echo "REFIT_DONE $d"
done
