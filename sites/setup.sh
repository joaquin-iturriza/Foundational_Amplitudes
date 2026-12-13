#!/bin/bash
# Foundational_Amplitudes: MadGraph (datagen builds process standalones on demand), gfortran/g++, dataset dirs.
# Contract (run by `site env`, checked by `site pick`): with sites/activate.sh sourced,
#   bash sites/setup.sh            prepare this site for the project (idempotent)
#   bash sites/setup.sh --verify   fast, read-only: exit 0 iff runnable, one status line
#   bash sites/setup.sh --warm     background: cache --verify's check plan (run by site sync)
set -u

MG5_VER="${MG5_VER:-3.7.0}"                    # CC-IN2P3 runs 3.7.0; Jean Zay 3.6.7
ROOT="${MG5_WORK_DIR:-$WORK/mg5amcnlo}"        # mg5_pipeline_final.py's default
BIN="${MG5_BIN:-$ROOT/bin/mg5_aMC}"

verify() {
  local miss=()
  command -v gfortran >/dev/null 2>&1 || miss+=("gfortran")
  command -v g++ >/dev/null 2>&1 || miss+=("g++")
  [ -x "$BIN" ] || miss+=("MadGraph at $ROOT")
  [ -d "${DATA_DIR:-$WORK/datasets}" ] || miss+=("${DATA_DIR:-$WORK/datasets}")
  # where jobs are submitted from must be writable (lxplus: AFS, which needs a live token;
  # without one every sweep generation fails with Permission denied)
  local sd="${SUBMIT_DIR:-$PROJECT_DIR}/sweeps" probe
  probe="$sd/.zz_probe_verify_$$"
  if mkdir -p "$sd" 2>/dev/null && touch "$probe" 2>/dev/null; then rm -f "$probe"; else miss+=("writable $sd (AFS token?)"); fi
  if [ ${#miss[@]} -gt 0 ]; then echo "missing: ${miss[*]}"; return 1; fi
  # what a catalog run needs beyond the tools: the env's packages, every pool prebuilt
  # (require_cache), every diagram sidecar (off-shellness, target propagators)
  local data rc
  data=$(OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python "$PROJECT_DIR/tools/check_site_data.py" 2>&1); rc=$?
  # library warnings on stderr (torch's TypedStorage) would push the real finding out of the status line
  data=$(echo "$data" | grep -vE 'SAMPLING|Warning|warnings\.warn|^ +return ')
  # on failure keep the failing lines (not the passing recipes' lines), else the last 3
  if [ "$rc" = 0 ]; then data=$(echo "$data" | tail -3 | tr '\n' ' ')
  else data=$(echo "$data" | grep -v 'sidecars present' | head -5 | cut -c1-300 | tr '\n' ' '); fi
  [ "$rc" = 0 ] || { echo "not runnable: $data"; return 1; }
  echo "ok: MG5 $(sed -n 's/^version = //p' "$ROOT/VERSION" 2>/dev/null | head -1), gfortran, $data"
}
[ "${1:-}" = "--verify" ] && { verify; exit $?; }
# after a site sync (projects.toml post_sync): rebuild check_site_data's cached plan in the background, so the next
# `site pick` verify reads it warm (a cold plan took over 120 s on Jean Zay's login node, against pick's 180 s)
if [ "${1:-}" = "--warm" ]; then
  # the log's last line is how long the plan took (a cold verify takes that plus the live checks)
  nohup env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 bash -c \
    't=$(date +%s); python "$0/tools/check_site_data.py" --warm; echo "warm took $(( $(date +%s) - t )) s"' "$PROJECT_DIR" \
    >"$PROJECT_DIR/.check_site_data_cache.json.warm.log" 2>&1 </dev/null &
  echo "warming the verify plan (pid $!)"; exit 0
fi

mkdir -p "${DATA_DIR:-$WORK/datasets}" "${SCRATCH:-$WORK}/amp_data_cache"
if [ ! -x "$BIN" ]; then
  echo "installing MadGraph $MG5_VER into $ROOT"
  tmp=$(mktemp -d)
  ok=0
  # 3.7.0 is published under launchpad's 3.6.x series (3.7.x: 404, 2026-11-22)
  for url in "https://launchpad.net/mg5amcnlo/3.0/${MG5_VER%.*}.x/+download/MG5_aMC_v${MG5_VER}.tar.gz" \
             "https://launchpad.net/mg5amcnlo/3.0/3.6.x/+download/MG5_aMC_v${MG5_VER}.tar.gz" \
             "https://launchpad.net/mg5amcnlo/3.0/3.6.x/+download/MG5_aMC_v3.6.7.tar.gz"; do
    echo "  $url"
    if curl -fsSL -m 900 -o "$tmp/mg5.tgz" "$url"; then ok=1; break; fi
  done
  [ "$ok" = 1 ] || { echo "download failed"; rm -rf "$tmp"; exit 1; }
  mkdir -p "$(dirname "$ROOT")"
  tar xzf "$tmp/mg5.tgz" -C "$tmp" && mv "$tmp"/MG5_aMC_v* "$ROOT"
  rm -rf "$tmp"
  got=$(sed -n 's/^version = //p' "$ROOT/VERSION" 2>/dev/null)
  [ "$got" = "$MG5_VER" ] || echo "warning: asked MadGraph $MG5_VER, installed $got (download fell back)"
fi
# non-interactive smoke: MG5 starts and quits (writes its configuration on first run)
echo quit | timeout 600 "$BIN" >/dev/null 2>&1 || { echo "mg5_aMC does not start"; exit 1; }
# catalog_v4 names its electroweak-loop model loop_qcd_qed_sm-no_b_mass, a restriction MadGraph does not ship: the
# model's default restriction already has MB = ymb = 0 (only restrict_with_b_mass*.dat gives the b a mass), so the
# no_b_mass card is that default restriction, copied unchanged and only after checking both are zero. Created, never
# overwritten; the same physics as the plain loop_qcd_qed_sm catalog_v3 used.
lq="$ROOT/models/loop_qcd_qed_sm"
if [ -f "$lq/restrict_default.dat" ] && [ ! -e "$lq/restrict_no_b_mass.dat" ]; then
  if grep -Eq '^ +5 +0\.0+e\+00 +# MB *$' "$lq/restrict_default.dat" && grep -Eq '^ +5 +0\.0+e\+00 +# ymb *$' "$lq/restrict_default.dat"; then
    cp "$lq/restrict_default.dat" "$lq/restrict_no_b_mass.dat" && echo "installed $lq/restrict_no_b_mass.dat (= restrict_default.dat)"
  else
    echo "warning: $lq/restrict_default.dat gives the b a mass; loop_qcd_qed_sm-no_b_mass not installed"
  fi
fi
# diagram sidecars (data/diagrams/, gitignored): regenerable, ~3 CPU-minutes, needed by every
# catalog run. The train/val/test pools are NOT generated here: MG5 differs per site
# (3.7.0 at CC-IN2P3, 3.6.7 elsewhere) and a pool's recipe id does not record the version,
# so every site gets a copy of CC-IN2P3's pools instead ($SCRATCH/amp_data_cache, $WORK/datasets).
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python "$PROJECT_DIR/tools/dump_diagrams.py" --all --skip-existing >/dev/null 2>&1   || echo "warning: some diagram sidecars could not be generated (tools/dump_diagrams.py --all)"
verify
