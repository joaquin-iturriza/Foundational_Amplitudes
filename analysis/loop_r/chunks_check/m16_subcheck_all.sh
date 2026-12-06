#!/bin/bash
# loop_r step 16: sub_check.py over the four CPU smokes of m16_cpucheck.sh (jobs 1377165, -69, -74, -92 on Jean Zay),
# whose own sub_check call missed eval_delta's per-run subdir (fixed 42f07fea9)
for x in "1377165 ltumk_shstd_scrvb_uubar_ddbar_qcdborn_nlo_d4 uubar_ddbar_qcdborn_nlo" \
         "1377169 ltumk_shstd_scrvb_uubar_ddbar_qcdborn_nlo_d4 uubar_ddbar_qcdborn_nlo" \
         "1377174 lr_kfac_scrvb_v4_epem_ccxg_nlo_d4 v4_epem_ccxg_nlo" "1377192 lr_kfac_scrvb_v4_epem_ccxg_nlo_d4 v4_epem_ccxg_nlo"; do
  set -- $x; R=zz_smoke_sweep_config_$2_$1; echo "=== $1 $3"
  python analysis/loop_r/sub_check.py $3 runs/zz_smoke/$R "$SCRATCH/zz_delta/zz_m16check_$R" 2>&1 | tail -6
done
