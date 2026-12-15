#!/bin/bash
#SBATCH --job-name=mimicB_read
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=mimicB_read_%j.out
#SBATCH --error=mimicB_read_%j.out
# extrap_explain step 8 stage B, B2: zero-shot reads of the two stage-A parents on the grown probes' mimicB pools
# (recipes/mimic_stageb_probes.yaml: n_val = n_test = 0, so --split val is served from the train role, the mimicB
# pool, rebuild_run.stand_in_role), every grown event: --eval-subsample is the largest n_train of the recipe, never
# zero_shot_parent's default 2000 (design review 2026-12-15: a capped read would grow the probe less than its candidates).
#   site submit ccin2p3 FA scripts/job_mimic_stageb_read.sh --item extrap_explain
# PARENTS: arm=run dir pairs, default the stage-A parents; reads land in $SCRATCH/zz_mimicB_reads_<arm>/stageb/<probe>.npz
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
PARENTS=${PARENTS:-v4_qn=runs/catcase_v4_qn_large_s42,v4_pid=runs/catcase_v4_pid_large_s42}
D=$(mktemp -d "${TMPDIR:-/tmp}/mimicB_XXXX")
# one recipe per probe (zero_shot_parent reads each recipe's first process); prints the largest n_train
NMAX=$(python - "$D" <<'PY'
import sys, yaml
ps = yaml.safe_load(open("recipes/mimic_stageb_probes.yaml"))["processes"]
for p in ps:
    yaml.safe_dump({"processes": [p]}, open(f"{sys.argv[1]}/{p['name']}.yaml", "w"), sort_keys=False)
print(max(int(p["n_train"]) for p in ps))
PY
) || exit 1
for pa in ${PARENTS//,/ }; do
  arm=${pa%%=*}; run=${pa#*=}
  # our catalogue's probes as is; the dc_ probes (arXiv:2606.23791's pools) with stage A's DAN-axis allowance
  # (scripts/job_catalog_v3_short.sh), never the v4_ ones
  OURS=$(ls "$D"/*.yaml | grep -v '/dc_'); DAN=$(ls "$D"/dc_*.yaml 2>/dev/null)
  python tools/zero_shot_parent.py --parent "$run" --save-dir "$SCRATCH/zz_mimicB_reads_$arm/stageb" --split val \
      --eval-subsample "$NMAX" --signed-magnitude $OURS | sed -u "s/^/$arm /" | tee -a "$D/zs.out"
  [ "${PIPESTATUS[0]}" = 0 ] || exit 1
  [ -z "$DAN" ] || { python tools/zero_shot_parent.py --parent "$run" --save-dir "$SCRATCH/zz_mimicB_reads_$arm/stageb" --split val \
      --eval-subsample "$NMAX" --signed-magnitude \
      --allow-physics-mismatch "DAN: cross-catalog read of arXiv:2606.23791's held-out pools (plan dan_zeroshot_v4)" $DAN \
      | sed -u "s/^/$arm /" | tee -a "$D/zs.out"; [ "${PIPESTATUS[0]}" = 0 ] || exit 1; }
done
# zero_shot_parent exits 0 when a read errors (its ZERO_SHOT line carries "error"): a job with any such line failed
n=$(grep -c 'ZERO_SHOT .*"error"' "$D/zs.out"); [ "$n" = 0 ] || { echo "B2_FAILED: $n reads errored"; exit 1; }
echo B2_DONE
