#!/bin/bash
#SBATCH --job-name=ltu_ew_pools
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --output=ltu_ew_pools_%j.out
#SBATCH --error=ltu_ew_pools_%j.out
#
# CPU only (plan loop_transfer_uudd, D639): recipes/loop_transfer_uudd_ew_pools.yaml.
#   1. the cause of ee_dd_ew_nlo's non-reproduction: 200 rows of its stored val pool re-read by born_of_pool with a
#      copy of today's standalone whose card has the pre-7b00eb21 widths (WZ 2.48883, WW 2.08465): max_rel <= 1e-6
#      there says the stored targets are those widths' (LTU_OLDW line)
#   2. both entries built at today's card: ee_dd_ew_nlo's three pools regenerated (old ones quarantined, never
#      deleted), ee_ZZ_ew_nlo's made
#   3. every row of the six pools re-read by born_of_pool (each must reproduce to 1e-6; writes the Born sidecar)
# Disk: ~30 MB of pools and a 45 MB standalone copy on /sps (16 GB free, 98% full on 2026-11-28), so the prebuild's
# 20 GB margin and 15 GB floor are lowered to 2 and 5 GB.
# Wall-time target: builds and certification 20 min, 1.2e5 points at <= 3.5 ms on 8 cores, 6 re-reads in parallel
# (<= 3.5 min the largest): 0.6 h.
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SETUPTOOLS_USE_DISTUTILS=stdlib
cd "$PROJECT_DIR"
SPEC=recipes/loop_transfer_uudd_ew_pools.yaml
OUT="$SCRATCH/zz_ltu_ew_pools_${SLURM_JOB_ID:-local}"; mkdir -p "$OUT/oldw"
CACHE=$(python -c "import datagen; print(datagen.train_cache_dir())")
FROZEN=$(python -c "import datagen; print(datagen.frozen_dir())")
SA=$(python -c "import datagen; print('SA=' + datagen.ensure_virt_backend('ee_dd_ew_nlo'))" | grep '^SA=' | cut -c4-) && [ -d "$SA" ] || exit 1
cp -a "$SA" "$OUT/oldw/"
sed -i -E 's/^DECAY +23 +[^ ]+/DECAY 23 2.488830e+00/; s/^DECAY +24 +[^ ]+/DECAY 24 2.084650e+00/' \
  "$OUT/oldw/$(basename "$SA")/Cards/param_card.dat"
grep -E "^DECAY +2[34] " "$OUT/oldw/$(basename "$SA")/Cards/param_card.dat"
MG5_WORK_DIR="$OUT/oldw" python tools/nlo_virtual_pipeline.py ee_dd_ew --born-of "$FROZEN/ee_dd_ew_nlo_500-1000GeV_val_amplitudes.npy" \
  --n 200 --seed 0 --out "$OUT/oldw_check.npz" | sed 's/^BORN_OF_POOL/LTU_OLDW/'
python prebuild_recipes.py "$SPEC" --workers "${SLURM_CPUS_PER_TASK:-8}" --rebuild ee_dd_ew_nlo \
  --rebuild-roles val,test,train --min-free-gb 2 --disk-low-gb 5 --disk-low-frac 0.01 --quarantine-dir "$FROZEN/quarantine/ltu_ee_dd_ew_widths" || exit 1
pids=()
for pw in ee_dd_ew_nlo:500-1000 ee_ZZ_ew_nlo:192-1000; do
  p=${pw%%:*}; w=${pw#*:}; vb=${p%_nlo}
  for role in train val test; do
    d=$FROZEN; [ $role = train ] && d=$CACHE
    python tools/nlo_virtual_pipeline.py "$vb" --born-of "$d/${p}_${w}GeV_${role}_amplitudes.npy" --n 100000000 \
      --out "$OUT/${p}_${role}.npz" > "$OUT/${p}_${role}.log" 2>&1 &
    pids+=($!)
  done
done
rc=0; for x in "${pids[@]}"; do wait "$x" || rc=1; done
grep -h "^BORN_OF_POOL" "$OUT"/*.log
[ $rc = 0 ] || { tail -n 30 "$OUT"/*.log; exit 1; }
echo "LTU_EW_POOLS_DONE"
