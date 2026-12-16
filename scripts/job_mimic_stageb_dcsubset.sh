#!/bin/bash
# CPU only (extrap_explain step 8 stage B): the 8 dc_ mimicB train pools cut at random from the catalog's own
# train_lhe block (recipes/mimic_stageb_dcsrc.yaml -> recipes/mimic_stageb_dcprobes.yaml), then both audited.
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
set -e
for n in $(python -c "import yaml; print(' '.join(e['name'] for e in yaml.safe_load(open('recipes/mimic_stageb_dcprobes.yaml'))['processes']))"); do
    python tools/subset_pool.py --src recipes/mimic_stageb_dcsrc.yaml --dst recipes/mimic_stageb_dcprobes.yaml \
        --name "$n" --select random --seed 0
done
set +e
python tools/audit_pools.py recipes/mimic_stageb_dcprobes.yaml:train recipes/mimic_stageb_dcsrc.yaml:train
rc=$?
[ $rc -eq 3 ] && { echo "AUDIT_JOB_DONE: pools failed (listed above)"; exit 0; }
exit $rc
