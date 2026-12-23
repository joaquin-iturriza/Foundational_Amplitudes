#!/bin/bash
#SBATCH --job-name=fg_added
#SBATCH --cpus-per-task=5
#SBATCH --time=05:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=fg_added_%j.out
#SBATCH --error=fg_added_%j.out
#
# fg_preproc [14]: one pretraining of a chunk line, its memmap cache composed in the node's memory (compose_cache.py:
# about 21 GB, counted in the job's --mem) and removed at the end. A resubmission composes it again.
#     site submit ccin2p3 FA analysis/fg_preproc/job_added.sh --hdr=--mem=64G --item fg_preproc \
#         --env CHUNK=analysis/fg_preproc/chunks/fgadd_base_R.txt
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
[ -f "$CHUNK" ] || { echo "job_added: no chunk $CHUNK"; exit 2; }
D=$(grep -o 'data.memmap_dir=[^ ]*' "$CHUNK" | cut -d= -f2)
case "$D" in /dev/shm/fa_fgadd_*) ;; *) echo "job_added: '$D' is no /dev/shm/fa_fgadd_* folder"; exit 2 ;; esac
# bash runs a trap only once its foreground child ends, so each step runs in the background and is waited on: a killed
# job stops its child and frees the node's memory at once
trap 'rm -rf "$D"' EXIT
trap 'kill $P 2>/dev/null; wait $P 2>/dev/null; exit 143' TERM INT
rm -rf "$D"
python analysis/fg_preproc/compose_cache.py "$CHUNK" & P=$!
wait $P || exit 1
du -sh "$D"
bash scripts/job_seed_batch.sh "$CHUNK" & P=$!
wait $P
