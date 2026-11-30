#!/bin/bash
#SBATCH --job-name=ltu_ew_full
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --output=ltu_ew_full_%j.out
#SBATCH --error=ltu_ew_full_%j.out
#
# CPU only (plan loop_transfer_uudd, MK's setup, D657). Two things the GPU arms read:
#   1. the electroweak one loops of e+e- -> u u~, d d~, mu+ mu- over 25-1000 GeV (recipes/ltu_ew_full_pools.yaml; the
#      extension MK names), built at today's card, certified by the pipeline's pole check, each row re-read by
#      born_of_pool (must reproduce to 1e-6; writes the Born sidecar the V/B arm reads)
#   2. the Born sidecars of the one-loop QCD targets' train pools (u u~ -> d d~ 25-1000, u u~ -> Z Z 192-1000,
#      u u~ -> t t~ 362-1000), written by the same re-read where a pool lacks one (val/test have theirs)
# Wall-time target: builds and certification 20 min (two of the three standalones are built: ee_dd_ew exists), 1.8e5
# EW points at <= 1.8 ms on 8 cores (~1 min), the re-reads in parallel (<= 2 min the largest): 0.6 h.
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SETUPTOOLS_USE_DISTUTILS=stdlib
cd "$PROJECT_DIR"
OUT="$SCRATCH/zz_ltu_ew_full_${SLURM_JOB_ID:-local}"; mkdir -p "$OUT"
CACHE=$(python -c "import datagen; print(datagen.train_cache_dir())")
FROZEN=$(python -c "import datagen; print(datagen.frozen_dir())")
python prebuild_recipes.py recipes/ltu_ew_full_pools.yaml --workers "${SLURM_CPUS_PER_TASK:-8}" \
  --min-free-gb 2 --disk-low-gb 5 --disk-low-frac 0.01 || exit 1
pids=()
reread() {   # $1 catalog entry, $2 pool path, $3 tag
  local vb; vb=$(python -c "import mg5_pipeline_final as mg; print(mg.PROCESSES['$1']['virt_base'])") || exit 1
  [ -f "${2%.npy}.born.npy" ] && { echo "LTU_HAS_BORN $2"; return; }
  python tools/nlo_virtual_pipeline.py "$vb" --born-of "$2" --n 100000000 --out "$OUT/$3.npz" > "$OUT/$3.log" 2>&1 &
  pids+=($!)
}
for p in ee_uu_ew_nlo ee_dd_ew_nlo ee_mumu_ew_nlo; do
  for role in train val test; do d=$FROZEN; [ $role = train ] && d=$CACHE
    reread $p "$d/${p}_25-1000GeV_${role}_amplitudes.npy" "${p}_${role}"; done
done
for pw in uubar_ddbar_nlo:25-1000 uubar_ZZ_nlo:192-1000 uubar_ttbar_nlo:362-1000; do
  p=${pw%%:*}; w=${pw#*:}; reread $p "$CACHE/${p}_${w}GeV_train_amplitudes.npy" "${p}_train"
done
rc=0; for x in "${pids[@]}"; do wait "$x" || rc=1; done
grep -h "^BORN_OF_POOL" "$OUT"/*.log
[ $rc = 0 ] || { tail -n 30 "$OUT"/*.log; exit 1; }
echo "LTU_EW_FULL_DONE"
