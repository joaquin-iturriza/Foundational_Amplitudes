#!/bin/bash
# loop_r step 10 (D828 on V/B - U, D946): the sidecars the catalog_v4 one-loop pools lack on CC (cat_loop_ready.py
# @2bf392feb5, analysis/loop_r/data/cat_loop_ready_cc.json there): MadLoop's Born <pool>.born.npy of 34 entries
# (scripts/job_vob_born.sh, 7 CPU jobs of 5 entries, 3 CPUs each), then the colour-correlated Borns <pool>.cc_born.npy
# of the 23 of them whose Born has several colour structures (loop_factor.colour_matrix refuses; scripts/job_cc_born.sh,
# 4 jobs of 6 entries on 6 CPUs), afterok on every Born job (colour_born.py checks |M0|^2 against the Born sidecar).
# Wall-time targets: Born 1.2 h (builds in parallel 10-20 min, then 5e4 rows at <= 16 ms per 2->3 point: 13 min, and
# the val/test pools beside), cc_born 0.6 h (job_cc_born.sh: 2->3 <= 16 ms, 6e4 rows per entry, 6 entries on 6 CPUs).
# usage: m10_sidecars.sh   (CC; idempotent by note)
set -o pipefail; cd /home/joaquin/work/FA
X="--allow-dirty --no-sync --allow-stale"
reg() { python3 -c "import sqlite3,sys; r=sqlite3.connect('$HOME/.local/share/ccorch/runs.db').execute(\"select sched_id from runs where note=? and state not in ('FAILED','CANCELLED') order by submitted desc\",(sys.argv[1],)).fetchone(); print(r[0] if r else '')" "$1"; }
BORN=(
"v4_bbx_aa_nlo:20-6000 v4_bbx_aag_nlo:30-6000 v4_bbx_addx_nlo:30-6000 v4_bbx_aepem_nlo:30-6000 v4_bbx_bbx_nlo:20-6000"
"v4_bbx_ccx_qcdborn_nlo:20-6000 v4_bbx_gvevex_nlo:20-6000 v4_bbx_vevex_nlo:10-6000 v4_bg_abg_nlo:30-6000 v4_bg_bbbx_nlo:30-6000"
"v4_bg_bccx_nlo:30-6000 v4_bg_bg_nlo:20-6000 v4_db_abd_nlo:30-6000 v4_db_bd_nlo:20-6000 v4_ddx_agg_nlo:30-6000"
"v4_ddx_ggg_nlo:30-6000 v4_dsx_acxu_nlo:30-6000 v4_dsx_cxu_nlo:20-6000 v4_epem_abbx_nlo:30-6000 v4_epem_ccx_nlo:20-6000"
"v4_gg_accx_nlo:30-6000 v4_gg_gg_nlo:20-6000 v4_ud_adu_nlo:30-6000 v4_udx_acsx_nlo:30-6000 v4_udx_adxu_nlo:30-6000"
"v4_udx_csx_nlo:20-6000 v4_udx_epgve_nlo:20-6000 v4_ug_epemu_nlo:30-6000 v4_us_acd_nlo:30-6000 v4_us_cd_nlo:20-6000"
"v4_us_cdg_nlo:30-6000 v4_uux_abbx_nlo:30-6000 v4_uux_epemg_nlo:30-6000 v4_uux_vevex_nlo:10-6000")
CCB=(
"v4_bbx_addx_nlo v4_bbx_bbx_nlo v4_bbx_ccx_qcdborn_nlo v4_bg_abg_nlo v4_bg_bbbx_nlo v4_bg_bccx_nlo"
"v4_bg_bg_nlo v4_db_abd_nlo v4_db_bd_nlo v4_ddx_agg_nlo v4_ddx_ggg_nlo v4_dsx_acxu_nlo"
"v4_dsx_cxu_nlo v4_gg_accx_nlo v4_gg_gg_nlo v4_ud_adu_nlo v4_udx_acsx_nlo v4_udx_adxu_nlo"
"v4_udx_csx_nlo v4_us_acd_nlo v4_us_cd_nlo v4_us_cdg_nlo v4_uux_abbx_nlo")
jids=()
for i in "${!BORN[@]}"; do
  n="loop_r step 10 born $i"; j=$(reg "$n")
  if [ -z "$j" ]; then
    site submit ccin2p3 FA scripts/job_vob_born.sh $X --item loop_r --disk-gb 0.1 --hdr=--time=03:00:00 \
      --hdr=--cpus-per-task=15 --hdr=--mem=30G --env "VOB_SPECS=${BORN[$i]}" --note "$n" 2>&1 | tail -1
    j=$(reg "$n")
  fi
  echo "M10BORN $i slurm=$j"; [ -n "$j" ] && jids+=("$j")
done
[ ${#jids[@]} = ${#BORN[@]} ] || { echo "M10 born jobs missing: ${#jids[@]} of ${#BORN[@]}"; exit 1; }
dep="--hdr=--dependency=afterok:$(IFS=:; echo "${jids[*]}")"
for i in "${!CCB[@]}"; do
  n="loop_r step 10 cc_born $i"; [ -n "$(reg "$n")" ] && continue
  site submit ccin2p3 FA scripts/job_cc_born.sh $X --item loop_r --disk-gb 0.5 --hdr=--time=02:00:00 $dep \
    --env "CCB_ENTRIES=${CCB[$i]}" --note "$n" 2>&1 | tail -1
  echo "M10CCB $i $(reg "$n")"
done
