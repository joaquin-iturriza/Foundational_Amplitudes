#!/bin/bash
#SBATCH --job-name=cc_born
#SBATCH --cpus-per-task=6
#SBATCH --time=02:00:00
#SBATCH --output=cc_born_%j.out
#SBATCH --error=cc_born_%j.out
#
# CPU only (plan loop_r step 8): the colour-correlated Borns <M0|T_I.T_J|M0>/<M0|M0> of every pool of each one-loop
# entry in CCB_ENTRIES (space-separated mg5_pipeline_final names), tools/colour_born.py, one entry per CPU in
# parallel; each pool gets <pool>.cc_born.npy and its record only when every row passes the checks (colour conservation
# and Casimirs to 1e-10, MadGraph's colour matrix, |M0|^2 against the pool's Born sidecar to 1e-10). Wall-time target:
# the per-event times measured on CC (ccj_824330f36873: 2->2 <= 3.2 ms, 2->3 <= 16 ms, g g -> g g g 48 ms) over each
# job's rows on 6 CPUs (1.65 CPU-h per job), the largest single entry (u u~ -> d d~ g, 120k rows at 16 ms) 0.53 h: 0.6 h.
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$PROJECT_DIR"
read -ra ENTRIES <<< "${CCB_ENTRIES:-}"
[ ${#ENTRIES[@]} -gt 0 ] || { echo "CCB_ENTRIES is empty"; exit 2; }
OUT="$SCRATCH/zz_cc_born_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
printf '%s\n' "${ENTRIES[@]}" | xargs -P "${SLURM_CPUS_PER_TASK:-1}" -I{} \
  sh -c 'python tools/colour_born.py {} > "$0/{}.log" 2>&1; echo "{} exit $?"' "$OUT" | tee "$OUT/exits.txt"
grep -h '^CC_BORN ' "$OUT"/*.log
if grep -q ' exit [1-9]' "$OUT/exits.txt"; then
  for e in $(grep ' exit [1-9]' "$OUT/exits.txt" | cut -d' ' -f1); do echo "== $e"; tail -n 20 "$OUT/$e.log"; done
  echo "CC_BORN_DONE failed: $(grep -c ' exit [1-9]' "$OUT/exits.txt") entries"; exit 1
fi
echo "CC_BORN_DONE all ok"
