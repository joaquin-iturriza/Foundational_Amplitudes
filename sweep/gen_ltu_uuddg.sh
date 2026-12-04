#!/bin/bash
# loop_transfer_uudd step 29 (Kraemer (5), D782; D785 "don't search for now"): the u u~ -> d d~ g configs, scrvb and ftLvb at d4-d6 (study steps) and d7-d8 (16000, D760).
#   bash sweep/gen_ltu_uuddg.sh --fixed-lr      # the D785 configs (lr law centre, n_trials 1, no search)
#   bash sweep/gen_ltu_uuddg.sh --batch-search  # reproduces the superseded searched configs of 1686fdd70 byte for byte
cd /home/joaquin/work/FA
P=uubar_ddbarg_qcdborn_nlo
FT='${PROJECT_DIR}/runs/ltu_pre_vb_L22/trial_0000/models/model_run0_best.pt'
VB=(--set data.target_physics_dim_ref=shat --set data.target_over_born=true --set data.target_over_born_tree_r=true --set 'data.target_over_born_on_r=[ee_uu_nlo]')
G="python3 sweep/gen_transfer_pilot.py --canonical --bw-off --probes $P"
$G --vob --set data.target_physics_dim_ref=shat --family ltumk_shstd_scrvb --ks 4,5,6 "$@"
$G --vob --set data.target_physics_dim_ref=shat --family ltumk_shstd_scrvb --horizon 16000 --cells $P:7 $P:8 "$@"
$G --ft "$FT" --parent-offshell auto "${VB[@]}" --family ltumk_shstd_ftLvb --ks 4,5,6 "$@"
$G --ft "$FT" --parent-offshell auto "${VB[@]}" --family ltumk_shstd_ftLvb --horizon 16000 --cells $P:7 $P:8 "$@"
