#!/bin/bash
#SBATCH --job-name=fg_prebuild
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=fg_prebuild_%j.out
#SBATCH --error=fg_prebuild_%j.out
#
# CPU: the shared memmap cache's derived inputs for one chunk line's target (fg_preproc [14]; compose_cache.py).
#     site submit ccin2p3 FA analysis/fg_preproc/job_prebuild.sh --hdr=--mem=16G --env CHUNK=<chunk>
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
PYTHONPATH=. python analysis/fg_preproc/compose_cache.py "$CHUNK" && echo RUN_DONE
