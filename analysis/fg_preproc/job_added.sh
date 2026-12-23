#!/bin/bash
#SBATCH --job-name=fg_added
#SBATCH --cpus-per-task=5
#SBATCH --time=05:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=fg_added_%j.out
#SBATCH --error=fg_added_%j.out
#
# fg_preproc [14]: one pretraining of a chunk line; with the 10 added processes its memmap cache is composed in the
# node's memory (compose_cache.py: about 21 GB, counted in the job's --mem) and removed at the end. A resubmission
# composes it again.
#     site submit ccin2p3 FA analysis/fg_preproc/job_added.sh --env CHUNK=analysis/fg_preproc/chunks/fgadd_plus_R.txt
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
[ -f "$CHUNK" ] || { echo "job_added: no chunk $CHUNK"; exit 2; }
D=$(grep -o 'data.memmap_dir=[^ ]*' "$CHUNK" | cut -d= -f2)
if [ -n "$D" ]; then      # none: the catalogue as it was, on the cache already on the site
    case "$D" in /dev/shm/fa_fgadd_*) ;; *) echo "job_added: $D is no /dev/shm/fa_fgadd_* folder"; exit 2 ;; esac
    trap 'rm -rf "$D"' EXIT TERM INT
    rm -rf "$D"
    python analysis/fg_preproc/compose_cache.py "$CHUNK" || exit 1
    du -sh "$D"
fi
bash scripts/job_seed_batch.sh "$CHUNK"
