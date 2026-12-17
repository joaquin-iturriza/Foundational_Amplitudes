#!/bin/bash
#SBATCH --job-name=restore_dc_train
#SBATCH --cpus-per-task=5
#SBATCH --time=02:00:00
#SBATCH --output=restore_dc_train_%j.out
#SBATCH --error=restore_dc_train_%j.out
# CPU only (extrap_explain step 11): the train_lhe pools of recipes/restore_dc_train_b1.yaml, overwritten on CC by B1
# with n_train-row blocks, moved aside (kept, $SCRATCH/zz_b1_overwritten; their .identity.json stays), rebuilt at the
# catalog's 100000 from the same MadEvent run (iseed, n_requested, block unchanged), then compared with the
# .identity.json sha256 the catalog pool had, and audited.   site submit ccin2p3 FA scripts/job_restore_dc_train.sh --item extrap_explain
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
export AMP_LHE_WORK_DIR="${AMP_LHE_WORK_DIR:-${TMPDIR:+$TMPDIR/lhe_work}}"
R=recipes/restore_dc_train_b1.yaml
C="$SCRATCH/amp_data_cache"; A="$SCRATCH/zz_b1_overwritten"; mkdir -p "$A"
set -e
for n in $(python -c "import yaml; print(' '.join(e['name'] for e in yaml.safe_load(open('$R'))['processes']))"); do
    p="$C/${n}_13000-13000GeV_train_lhe_amplitudes"
    rows=$(python -c "import numpy as np; print(len(np.load('$p.npy', mmap_mode='r')))")
    [ "$rows" = 100000 ] && { echo "RESTORE $n: already 100000 rows, left"; continue; }
    cp -n "$p.npy.identity.json" "$A/"   # the catalog pool's own sha256, kept for the check below
    for s in .npy .npy.recipe.json .alphas.npy; do [ -e "$p$s" ] && mv "$p$s" "$A/"; done
    echo "RESTORE $n: moved aside the $rows-row B1 block"
done
python prebuild_recipes.py "$R" --workers 5
set +e
python - "$R" <<'PY'
import hashlib, json, sys, yaml, os
C = os.path.join(os.environ["SCRATCH"], "amp_data_cache")
for e in yaml.safe_load(open(sys.argv[1]))["processes"]:
    p = f"{C}/{e['name']}_13000-13000GeV_train_lhe_amplitudes.npy"
    idt = json.load(open(os.path.join(os.environ["SCRATCH"], "zz_b1_overwritten", os.path.basename(p) + ".identity.json")))["identity"]
    b = open(p, "rb").read()
    print("RESTORE_CHECK", e["name"], "bytes", len(b), "of", idt[1], "sha256 equal" if hashlib.sha256(b).hexdigest() == idt[2] else "sha256 DIFFERS")
PY
python tools/audit_pools.py "$R":train
echo RESTORE_DONE
