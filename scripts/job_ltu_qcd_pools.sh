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
# the full run: MadLoop's Born re-read on every one-loop row (born_of_pool; must reproduce the stored target), written
# as the row-aligned .born.npy sidecar; LTU_VOB="<entry>:<lo>-<hi> ..." (empty for the probe)
if [ -n "${LTU_VOB:-}" ]; then
  bash scripts/job_vob_born.sh $LTU_VOB || exit 1
fi
python - "$SPEC" <<'PY' || exit 1
import glob, os, sys, yaml
import numpy as np
import datagen
spec = yaml.safe_load(open(sys.argv[1]))
for p in spec["processes"]:
    lo, hi = p["sqrts"]
    for role in ("train", "val", "test"):
        d = datagen.train_cache_dir() if role == "train" else datagen.frozen_dir()
        # LTU_TAG: the pools' sampling tag (_smix for a one-loop mixture pool, sampling.virt_mixture); exact name
        f = sorted(glob.glob(os.path.join(d, f"{p['name']}_{lo:.0f}-{hi:.0f}GeV_{role}{os.environ.get('LTU_TAG', '')}_amplitudes.npy")))
        if not f:
            print(f"LTU_VB {p['name']} {role} MISSING"); continue
        a = np.load(f[0], mmap_mode="r"); b = f[0][:-4] + ".born.npy"
        if not os.path.exists(b):
            print(f"LTU_VB {p['name']} {role} n={len(a)} no_born"); continue
        vb = np.asarray(a[:, -1]) / np.load(b)
        print(f"LTU_VB {p['name']} {role} n={len(a)} finite={np.isfinite(vb).mean():.4f} neg={np.mean(vb < 0):.3f} "
              f"median={np.median(vb):.4g} std_ln={np.std(np.log(np.abs(vb))):.3g}")
PY
echo "LTU_QCD_POOLS_DONE"
