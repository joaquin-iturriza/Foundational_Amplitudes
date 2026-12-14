#!/bin/bash
# loop_r step 10 (E28183): the Born sidecars job_vob_born.sh's check refused on six catalog_v4 one-loop entries
# (a few rows' re-evaluated V off the stored one beyond 1e-6), written from the checks' own npz by
# tools/born_sidecar_from_check.py (pairing asserted per pool). Every role of the six, refused or not, is (re)written
# only where its sidecar is missing.   site run --job --timeout 1800 --item loop_r ccin2p3 FA -- bash <this>
set -o pipefail
A=()
for spec in v4_bbx_aag_nlo:30-6000:67033139 v4_bg_abg_nlo:30-6000:67033141 v4_bg_bbbx_nlo:30-6000:67033141 \
            v4_ddx_ggg_nlo:30-6000:67033144 v4_dsx_acxu_nlo:30-6000:67033144 v4_udx_adxu_nlo:30-6000:67033150; do
  IFS=: read -r p w j <<< "$spec"
  for role in train val test; do
    pool=$(python -c "import datagen; print(datagen.pool_path('$p', ${w%-*}, ${w#*-}, '$role'))") || exit 1
    [ -e "${pool%.npy}.born.npy" ] && continue
    A+=("$pool" "$SCRATCH/zz_vob_born_$j/${p}_${w}GeV_${role}.npz")
  done
done
python tools/born_sidecar_from_check.py "${A[@]}"
# then the readiness record step 10 reads (every entry U, U0 or loop expected)
python analysis/loop_r/cat_loop_ready.py recipes/catalog_v4_train.yaml --out analysis/loop_r/data/cat_loop_ready_cc.json
