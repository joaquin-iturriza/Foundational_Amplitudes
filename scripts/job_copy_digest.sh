#!/bin/bash
#SBATCH --job-name=copy_digest
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --output=copy_digest_%j.out
#SBATCH --error=copy_digest_%j.out
#
# CPU only: size+md5 of every file of catalog_case's copy lists ($SCRATCH/zz_catcase_copy_{data,cache}.txt) under this
# site's data root and train cache, to $SCRATCH/zz_catcase_digest_{data,cache}_<site>.json (tools/copy_digest.py).
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
S=${CCORCH_SITE:-site}
python tools/copy_digest.py digest "$DATA_DIR" "$SCRATCH/zz_catcase_copy_data.txt" "$SCRATCH/zz_catcase_digest_data_$S.json" &&
python tools/copy_digest.py digest "$SCRATCH/amp_data_cache" "$SCRATCH/zz_catcase_copy_cache.txt" "$SCRATCH/zz_catcase_digest_cache_$S.json" &&
echo "COPY_DIGEST_DONE"
