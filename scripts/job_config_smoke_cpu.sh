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
# A few events and small batches by default (the D749 Z+1g checks at the GPU batch 1024 / eval 16384 were OOM-killed at
# 16 GB at their first validation, FA-ccin2p3-9d285903, -455208e7); overrides passed after STEPS still win.
export SMOKE_STEPS=${SMOKE_STEPS:-2}
export SMOKE_PRE="data.train_subsample=2000 data.eval_subsample=2000 training.batchsize=64 evaluation.batchsize=64"
exec bash "${CCORCH_PROJECT_DIR:-$SLURM_SUBMIT_DIR}/scripts/job_config_smoke.sh" "$@"
