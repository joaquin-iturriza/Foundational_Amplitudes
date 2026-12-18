#!/bin/bash
#SBATCH --job-name=vob_born
#SBATCH --cpus-per-task=6
#SBATCH --time=01:15:00
# Wall-time target: 6 pools in parallel, the largest 50000 rows of a 2->2 MadLoop point (estimate, at most
# 10 ms per point: 8 min), plus the two standalone builds and pole checks (estimate 10-20 min each, serial): 0.8 h.
# With arguments (plan pretrain_data_saving): one-loop processes as <mg process>:<lo>-<hi> (mg5_pipeline_final names,
# e.g. v4_bbx_zz_nlo:183-6000), each built and certified in parallel, then its three pools read in parallel; submit
# with --cpus-per-task=3N for N processes (the 6 above is the two-process default). Target there: the builds in
# parallel (10-20 min) plus 5e4 rows at <= 2 ms per point (catalog_v4 generation, analysis/catalog_v4/data/
# sampling_cost_gen.json: 92 s for the 2->3 train pools): 0.4 h. A process named twice is refused.
#SBATCH --output=vob_born_%j.out
#SBATCH --error=vob_born_%j.out
#
# CPU only (plan virtual_over_born): MadLoop's Born re-evaluated on every row of the one-loop e+e- -> u u~ and
# e+e- -> t t~ pools (train, val, test; tools/nlo_virtual_pipeline.py --born-of, one process per pool: the MadLoop
# module is a per-process singleton), the stored target recomputed and checked against the stored column; a pool whose
# every row reproduces gets its row-aligned Born sidecar <pool>.born.npy, which the V/B target reads. The npz of each
# pool goes under $SCRATCH/zz_vob_born_<job>.
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SETUPTOOLS_USE_DISTUTILS=stdlib
cd "$PROJECT_DIR"
OUT="$SCRATCH/zz_vob_born_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
SPECS=("$@"); [ ${#SPECS[@]} -gt 0 ] || read -ra SPECS <<< "${VOB_SPECS:-}"   # site submit passes no arguments: --env VOB_SPECS="p:lo-hi ..."
[ ${#SPECS[@]} -gt 0 ] || SPECS=(ee_uu_nlo:25-1000 ee_ttbar_nlo:362-1000)
PROCS=(); for s in "${SPECS[@]}"; do PROCS+=("${s%%:*}"); done   # each spec <p>:<lo>-<hi>[:<sampling tag>]
[ "$(printf '%s\n' "${PROCS[@]}" | sort | uniq -d)" = "" ] || { echo "a process is named twice: ${PROCS[*]}"; exit 2; }
# the MadLoop standalones are not kept between generations (D208): build and pole-certify each once; distinct
# standalones share no state (datagen.ensure_backends), so they build in parallel
bpids=()
for p in "${PROCS[@]}"; do
  python -c "import datagen; datagen.ensure_virt_backend('$p')" > "$OUT/build_$p.log" 2>&1 &
  bpids+=($!)
done
for b in "${bpids[@]}"; do wait "$b" || { tail -n 30 "$OUT"/build_*.log; exit 1; }; done
pids=()
# VOB_PROBE="<entry>:<lo>-<hi>:<n>" (plan loop_transfer_uudd): a one-loop entry with no pool, built with the others
# with the pool reads on this node (built, certified, n events generated), then
# its rows re-read by born_of_pool, so its seconds per point come from the same code path as the pools'
if [ -n "${VOB_PROBE:-}" ]; then
  IFS=: read -r pe pw pn <<< "$VOB_PROBE"
  ( vb=$(python -c "import mg5_pipeline_final as mg; print(mg.PROCESSES['$pe']['virt_base'])") &&
    python -c "import datagen; datagen.ensure_virt_backend('$pe')" > "$OUT/build_$pe.log" 2>&1 &&
    python tools/nlo_virtual_pipeline.py "$vb" --generate --n "$pn" --sqrts-min "${pw%-*}" --sqrts-max "${pw#*-}" \
      --out "$OUT/probe/${pe}_probe.npy" > "$OUT/probe_${pe}_gen.log" 2>&1 &&
    python tools/nlo_virtual_pipeline.py "$vb" --born-of "$OUT/probe/${pe}_probe.npy" --n 100000000 \
      --out "$OUT/probe/${pe}_probe.npz" > "$OUT/probe_${pe}_born.log" 2>&1 ) &
  pids+=($!)
fi
for s in "${SPECS[@]}"; do
  IFS=: read -r p w _ <<< "$s"
  base=$(python -c "import mg5_pipeline_final as mg; print(mg.PROCESSES['$p']['virt_base'])") || exit 1
  found=0
  for role in train val test; do
    # the exact file the generator wrote (datagen.pool_path; VOB_RECIPE: the recipe whose sampling built it, e.g. a
    # one-loop mixture's _smix pool; unset: the flat pool)
    pool=$(python -c "import datagen; print(datagen.pool_path('$p', ${w%-*}, ${w#*-}, '$role', spec='${VOB_RECIPE:-}' or None))") || exit 1
    # VOB_ONLY_MISSING=1 (plan loop_r step 23: catalog_v4 entries whose frozen val/test pools lack a sidecar while
    # their train pool may have one): a role with no pool, or whose sidecar exists, is skipped and named (an existing
    # sidecar is never rewritten; born_of_pool would overwrite it); a process with no pool at all still fails below
    if [ "${VOB_ONLY_MISSING:-0}" = 1 ]; then
      [ -e "$pool" ] || { echo "SKIPPED_ROLE $p $role (no pool $pool)"; continue; }
      found=1
      [ -e "${pool%.npy}.born.npy" ] && { echo "SKIPPED_ROLE $p $role (sidecar exists ${pool%.npy}.born.npy)"; continue; }
    fi
    [ -e "$pool" ] || { echo "no pool $pool"; exit 1; }
    found=1
    python tools/nlo_virtual_pipeline.py "$base" --born-of "$pool" --n 100000000 --out "$OUT/${p}_${w}GeV_${role}.npz" \
      > "$OUT/${p}_${role}.log" 2>&1 &
    pids+=($!)
  done
  [ $found = 1 ] || { echo "no pool of $p in any role"; exit 1; }
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
grep -h "^BORN_OF_POOL" "$OUT"/*.log
[ $rc = 0 ] || { tail -n 30 "$OUT"/*.log; exit 1; }
echo "VOB_BORN_DONE"
