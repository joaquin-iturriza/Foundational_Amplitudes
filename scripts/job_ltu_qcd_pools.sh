#!/bin/bash
#SBATCH --job-name=ltu_qcd_pools
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --output=ltu_qcd_pools_%j.out
#SBATCH --error=ltu_qcd_pools_%j.out
#
# CPU only (plan loop_transfer_uudd, MK's update of 2026-12-01: QCD only, one m_t). Builds the pools of LTU_SPEC
# (default recipes/ltu_mk_qcd_pools.yaml; the probe is recipes/ltu_mk_qcd_pools_probe.yaml): trees g g > t t~ and
# u u~ > t t~ (pure-QCD born), one-loop QCD g g > t t~, and the pure-QCD-born one loops of u u~ > t t~ and u u~ > d d~. Each one-loop standalone is
# pole-certified by the pipeline at build and MadLoop's seconds per point are logged; in the full run each one-loop
# pool's rows are re-read for MadLoop's Born (scripts/job_vob_born.sh, the .born.npy sidecar the V/B arm reads). Then
# each pool's V/B summary (LTU_VB lines).
# Wall-time target: three MadLoop standalones built and certified in parallel (10-20 min each, job_vob_born.sh's
# estimate), the two tree standalones (minutes), 1.65e5 one-loop points generated and re-read at <= 5 ms per point on 8
# cores (<= 4 min; the probe measures the g g > t t~ rate): 0.6 h; limit 3 h.
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SETUPTOOLS_USE_DISTUTILS=stdlib
cd "$PROJECT_DIR"
SPEC="${LTU_SPEC:-recipes/ltu_mk_qcd_pools.yaml}"
python prebuild_recipes.py "$SPEC" --workers "${SLURM_CPUS_PER_TASK:-8}" \
  --min-free-gb 2 --disk-low-gb 5 --disk-low-frac 0.01 || exit 1
# LTU_DIAGRAMS=<recipe>: the diagram sidecar of each entry of that recipe (data/diagrams/<name>.diagrams.json, gitignored,
# one per site; the existing ones kept), which a run whose keys read the off-shellness or internal masses refuses to
# start without (loop_transfer_uudd step 37: the parent's whole recipe, not only the new pool)
if [ -n "${LTU_DIAGRAMS:-}" ]; then
  python tools/dump_diagrams.py --skip-existing $(python -c "import sys, yaml; print(' '.join('--process ' + p['name'] for p in yaml.safe_load(open(sys.argv[1]))['processes']))" "$LTU_DIAGRAMS") || exit 1
  python -c "import os, sys, yaml; m = [p['name'] for p in yaml.safe_load(open(sys.argv[1]))['processes'] if not os.path.exists(f'data/diagrams/{p[\"name\"]}.diagrams.json')]; print('LTU_DIAGRAMS', 'MISSING ' + ' '.join(m) if m else 'ok'); sys.exit(bool(m))" "$LTU_DIAGRAMS" || exit 1
fi
# the full run: MadLoop's Born re-read on every one-loop row (born_of_pool; must reproduce the stored target), written
# as the row-aligned .born.npy sidecar; LTU_VOB="<entry>:<lo>-<hi> ..." (empty for the probe)
if [ -n "${LTU_VOB:-}" ]; then
  VOB_RECIPE="$SPEC" bash scripts/job_vob_born.sh $LTU_VOB || exit 1
fi
python - "$SPEC" <<'PY' || exit 1
import os, sys, yaml
import numpy as np
import datagen
spec = yaml.safe_load(open(sys.argv[1]))
for p in spec["processes"]:
    lo, hi = p["sqrts"]
    for role in ("train", "val", "test"):
        # the exact file the generator wrote for this spec (its sampling: _smix for a one-loop mixture pool)
        f = datagen.pool_path(p["name"], lo, hi, role, spec=sys.argv[1])
        if not os.path.exists(f):
            print(f"LTU_VB {p['name']} {role} MISSING"); continue
        a = np.load(f, mmap_mode="r"); b = f[:-4] + ".born.npy"
        if not os.path.exists(b):
            print(f"LTU_VB {p['name']} {role} n={len(a)} no_born"); continue
        vb = np.asarray(a[:, -1]) / np.load(b)
        print(f"LTU_VB {p['name']} {role} n={len(a)} finite={np.isfinite(vb).mean():.4f} neg={np.mean(vb < 0):.3f} "
              f"median={np.median(vb):.4g} std_ln={np.std(np.log(np.abs(vb))):.3g}")
PY
# LTU_DISJOINT="<new entry>:<target entry>:<target recipe>": fails when a new TRAIN row (the only rows a parent trains on)
# equals a target val/test row; every role-by-role overlap and both files' dtypes printed (the new pool's val/test rows
# shared with the target's val/test are printed, not failed: the parent never trains on them); rows compared on the
# 5 x 4 momenta (2 -> 3), compared in float32
if [ -n "${LTU_DISJOINT:-}" ]; then
python - "$SPEC" "$LTU_DISJOINT" <<'PY' || exit 1
import sys, yaml
import numpy as np
import datagen
new, tgt, tspec = sys.argv[2].split(":")
win = lambda s, n: next(p["sqrts"] for p in yaml.safe_load(open(s))["processes"] if p["name"] == n)
R = ("train", "val", "test")
A = {("new", r): np.load(datagen.pool_path(new, *win(sys.argv[1], new), r, spec=sys.argv[1]), mmap_mode="r") for r in R}
A.update({("tgt", r): np.load(datagen.pool_path(tgt, *win(tspec, tgt), r, spec=tspec), mmap_mode="r") for r in R})
for (w, r), a in A.items():
    print(f"LTU_DISJOINT dtype {w} {r} {a.dtype} {a.shape}")
# both to float32 first (a pool may be stored in either): a point stored at two precisions must compare equal
key = {wr: {x.tobytes() for x in np.asarray(a[:, :20], np.float32)} for wr, a in A.items()}
for rn in R:
    print(f"LTU_DISJOINT new_{rn} n={len(key[('new', rn)])} " + " ".join(
        f"shared_{rt}={len(key[('new', rn)] & key[('tgt', rt)])}" for rt in R))
bad = len(key[("new", "train")] & (key[("tgt", "val")] | key[("tgt", "test")]))
print("LTU_DISJOINT", "ok" if not bad else f"FAIL {bad} parent train rows equal a target val/test row")
sys.exit(bool(bad))
PY
fi
echo "LTU_QCD_POOLS_DONE"
