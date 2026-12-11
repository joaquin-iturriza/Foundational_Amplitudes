#!/bin/bash
# catalog_case steps 8/11 (design passed 2026-12-11): interp_read.py then catcase_dist.py on the four large-width
# zero-shot read folders (scripts/job_catalog_v3_short.sh catcase_read); a CPU job on the site holding them:
#   site run --job ccin2p3 FA -- bash analysis/catalog_case/catcase_large_read.sh
set -euo pipefail
R=(); D=()
for c in v4_qn v4_pid dan_qn dan_pid; do
    f="$SCRATCH/zz_catcase_read_runs_catcase_${c}_large_s42"
    R+=(--reads "$c:42=$f"); D+=(--reads "$c=$f")
done
[ -n "${DIST_ONLY:-}" ] || python -u analysis/catalog_case/interp_read.py "${R[@]}"
python -u analysis/catalog_case/catcase_dist.py --json "$SCRATCH/interp_read.json" "${D[@]}"
