#!/bin/bash
#SBATCH --job-name=dcv4_gen
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=dcv4_gen_%j.out
#SBATCH --error=dcv4_gen_%j.out
#
# CPU only. Daniel's catalogue in catalog_v4's conventions (D640, plan catalog_case step 1; recipes/gen_catalog_daniel.py
# --v4), one stage per job (DCV4_STAGE). The MadGraph work dirs (standalones, thousands of files each) go to $SCRATCH,
# not the inode-bound default under $WORK; MadEvent runs on node-local $TMPDIR (D180/D183). The stages reuse the
# catalog_v4 tools unchanged:
#   check     MadGraph `display processes` on the 1491 strings (gen_catalog_daniel.py --v4-check): existence under
#             sm-no_b_mass and the default order -> analysis/catalog_daniel/data/v4_checked.json (printed, fetched home)
#   probe     scripts/job_lhe_probe.sh on shard DCV4_K of DCV4_N of the MadEvent pools (PROBE_PROCESSES_FILE)
#   parts     scripts/job_lhe_parts.sh on queue dcv4 (planned beforehand with lhe_parts.py plan)
#   trees     scripts/job_catalog_v4_regen.sh, shard DCV4_K of DCV4_N of the dv4_ train and held-out recipes
#   diagrams  tools/dump_diagrams.py --prefix dv4_ (the off-shellness and order features read the sidecars)
#     site submit jeanzay FA scripts/job_dancat_v4_gen.sh --env DCV4_STAGE=<stage> [--env DCV4_K=k --env DCV4_N=n] --item catalog_case
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MG5_BIN="${MG5_BIN:-$WORK/mg5amcnlo/bin/mg5_aMC}"   # the install stays where setup.sh put it
export MG5_WORK_DIR="${MG5_WORK_DIR:-$SCRATCH/mg5_work}"
mkdir -p "$MG5_WORK_DIR"
cd "$PROJECT_DIR"
W="${SLURM_CPUS_PER_TASK:-16}"
echo "DCV4_STAGE ${DCV4_STAGE:?} K ${DCV4_K:-} N ${DCV4_N:-} cores $W MG5_WORK_DIR $MG5_WORK_DIR"
df -h "$SCRATCH" "$DATA_DIR" | tail -2
case "$DCV4_STAGE" in
    check)
        python recipes/gen_catalog_daniel.py --v4-check --workers "$W" || exit 1
        echo "DCV4_CHECKED_JSON $(python -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))))' analysis/catalog_daniel/data/v4_checked.json)" ;;
    probe)
        PROBE_PROCESSES_FILE=recipes/catalog_daniel_v4_lhe.yaml PROBE_SHARD="${DCV4_K:?}" PROBE_NSHARDS="${DCV4_N:?}" \
            bash scripts/job_lhe_probe.sh ;;
    parts)
        LHE_QUEUE=dcv4 bash scripts/job_lhe_parts.sh ;;
    trees)
        V4REGEN_RECIPES="recipes/catalog_daniel_v4_train.yaml recipes/catalog_daniel_v4_heldout.yaml" \
            V4REGEN_K="${DCV4_K:?}" V4REGEN_N="${DCV4_N:?}" bash scripts/job_catalog_v4_regen.sh ;;
    diagrams)
        python tools/dump_diagrams.py --prefix dv4_ --skip-existing --workers "$W" ;;
    *) echo "unknown DCV4_STAGE $DCV4_STAGE"; exit 2 ;;
esac
rc=$?
df -h "$SCRATCH" "$DATA_DIR" | tail -2
echo "RUN_SUMMARY dcv4_gen $DCV4_STAGE rc=$rc"
exit $rc
