#!/bin/bash
# loop_r step 10: data.memmap against the in-memory path on V/B targets (tests/test_memmap_data.py section 2, CPU),
# the repo-reviewer's condition on the loopr_mmap_vb merge (7222698e9): V/B - U, V/(BK), K_L on the parity recipe
# analysis/loop_r/recipes/mmap_vb_check.yaml with the catalogue's config. Prints PARITY_OK <arm> per arm that passes.
#   site run --job --timeout 10800 --item loop_r ccin2p3 FA -- bash analysis/loop_r/chunks_check/m10_parity.sh
B="--sweep-config sweep/sweep_config_catcase_v4_qn.yaml --n-procs 0 --set data.processes_file=analysis/loop_r/recipes/mmap_vb_check.yaml
   --set ++data.target_over_born=true --set ++data.target_over_born_tree_r=true
   --set ++data.target_loop_factor_forward=true --set ++data.target_loop_factor_soft_x0=0.7"
rc=0
# K_L (vbkl) left out: its line is fitted on each seed's train rows, so its val/test truth differs across seeds by
# design (the seeded-draw check refused it, FA-ccin2p3-4b8562a7), and it is ruled out (D860); step 10 trains V/B and V/B - U.
# The stubbed section renames the parity recipe's train pools in the shared data cache while it runs: never run it
# beside a job that reads those pools (step 10's pair)
for arm in vb vbsu vbk; do
  case $arm in
    vb)   A="";;   # step 10's control arm, plain V/B (design review 2026-12-16)
    vbsu) A="--set ++data.target_loop_subtract=U";;
    vbk)  A="--set ++data.target_loop_factor=true";;
    vbkl) A="--set ++data.target_loop_factor=true --set ++data.target_loop_line=true";;
  esac
  if python tests/test_memmap_data.py $B $A --out "$SCRATCH/zz_memmap_vb_$arm" > "$SCRATCH/zz_memmap_vb_$arm.log" 2>&1 \
     && tail -n 1 "$SCRATCH/zz_memmap_vb_$arm.log" | grep -qx OK; then
    echo "PARITY_OK $arm"; grep -E 'identical|section 2' "$SCRATCH/zz_memmap_vb_$arm.log" | tail -n 3
  else
    echo "PARITY_FAIL $arm"; grep -v -e site-packages -e "^ *^" "$SCRATCH/zz_memmap_vb_$arm.log" | tail -n 30; rc=1
  fi
  rm -rf "$SCRATCH/zz_memmap_vb_$arm"
done
exit $rc
