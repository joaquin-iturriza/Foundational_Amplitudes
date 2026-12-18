#!/bin/bash
#SBATCH --job-name=cc_cache_census
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --output=cc_cache_census_%j.out
#SBATCH --error=cc_cache_census_%j.out
#
# CPU only (cc_disk, D676): the cache census of job_ccdisk_d556.sh without its model deletion: who reads the caches
# (cache_readers.py) and the amp_data_cache manifest (cache_census.py) into $SCRATCH/zz_cc_disk/census_d676.tsv.
# Reads only. CENSUS_APPLY=1 then deletes the manifest's `delete` rows (analysis/storage/delete_from_manifest.py).
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
O="$SCRATCH/zz_cc_disk"; mkdir -p "$O"
echo "DF start $(df -B1M "$SCRATCH" | tail -1)"
if [ -z "$CENSUS_APPLY" ]; then
python analysis/storage/cache_readers.py --days 14 --plan plan/plan.yaml > "$O/cache_readers_d676.txt" || { cat "$O/cache_readers_d676.txt"; echo READERS_FAILED; exit 1; }; cat "$O/cache_readers_d676.txt"
INUSE="$(grep '^INUSE' "$O/cache_readers_d676.txt" | cut -f2)"
set -f
python analysis/storage/cache_census.py --in-use $INUSE --days 14 --workers 4 > "$O/census_d676.tsv" 2> "$O/census_d676.err"
tail -3 "$O/census_d676.err"
awk -F'\t' 'NR>1 {s[$8]+=$2; n[$8]++} END {for (k in s) printf "CENSUS %s %d files %.2f GiB\n", k, n[k], s[k]/2^30}' "$O/census_d676.tsv"
else
python analysis/storage/delete_from_manifest.py "$O/census_d676.tsv" --apply
fi
echo "DF end $(df -B1M "$SCRATCH" | tail -1)"
echo D676_CENSUS_DONE
