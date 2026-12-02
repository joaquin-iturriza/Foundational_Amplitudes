#!/bin/bash
#SBATCH --job-name=fa_smoke_cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=fa_smoke_cpu_%j.out
#SBATCH --error=fa_smoke_cpu_%j.out
# scripts/job_config_smoke.sh as a CPU job with host memory (a 1-CPU `site run --job` has 2 GB: the LLoCa Z+4g config
# smoke, which loads its recipe's 1e6 training events before subsampling, was killed there with rc 137):
#   site submit <site> FA scripts/job_config_smoke_cpu.sh -- sweep/sweep_config_X.yaml [STEPS] [extra overrides...]
exec bash "${CCORCH_PROJECT_DIR:-$SLURM_SUBMIT_DIR}/scripts/job_config_smoke.sh" "$@"
