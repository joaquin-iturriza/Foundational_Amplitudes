#!/bin/bash
#SBATCH --job-name=catalog_norm_cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.out
# scripts/job_catalog_norm.sh on a CPU slot, for its FA_CPU_CHECK mode (D734). 16G: the 1348-process build at 64 events
# per process fits in 12 GB (lxplus 13278551 reached training before its hold, which came from the batch, fixed there)
#   site submit <site> FA scripts/job_catalog_norm_cpu.sh --env FA_HOLDOUT=swaptth --env FA_SMOKE_STEPS=10 \
#       --env FA_CPU_CHECK=64 -- DlessIn short
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
[ -n "${FA_CPU_CHECK:-}" ] || { echo "job_catalog_norm_cpu.sh is for FA_CPU_CHECK"; exit 1; }
exec bash "$_CCORCH_ROOT/scripts/job_catalog_norm.sh" "$@"
