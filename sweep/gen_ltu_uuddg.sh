#!/bin/bash
# loop_transfer_uudd step 29 (Kraemer (5), D782; D785 "don't search for now"): the u u~ -> d d~ g configs, scrvb and ftLvb at d4-d6 (study steps) and d7-d8 (16000, D760).
#   bash sweep/gen_ltu_uuddg.sh --fixed-lr      # the D785 configs (lr law centre, n_trials 1, no search)
#   bash sweep/gen_ltu_uuddg.sh --batch-search  # D820 ("they need optimizing"): the canonical 8-trial lr + batch searches,
#                                               # families *srch (the D785 fixed-lr configs keep their names)
cd "$(dirname "$0")/.."
S=""; PIN=(); [[ " $* " == *" --batch-search "* ]] && S=srch && PIN=(--set data.diagram_skip_loop_lines=false)
# PIN: the D820 scratch searches keep the pre-79c1f0257 diagram masks their first wave ran with (Jean Zay @bd1de553d),
# as the fine-tune arm does through its parent ltu_pre_vb_L22, so the two arms and every wave of a search match
P=uubar_ddbarg_qcdborn_nlo
FT='${PROJECT_DIR}/runs/ltu_pre_vb_L22/trial_0000/models/model_run0_best.pt'
VB=(--set data.target_physics_dim_ref=shat --set data.target_over_born=true --set data.target_over_born_tree_r=true --set 'data.target_over_born_on_r=[ee_uu_nlo]')
G="python3 sweep/gen_transfer_pilot.py --canonical --bw-off --probes $P"
$G --vob --set data.target_physics_dim_ref=shat "${PIN[@]}" --family ltumk_shstd_scrvb$S --ks 4,5,6 "$@"
$G --vob --set data.target_physics_dim_ref=shat "${PIN[@]}" --family ltumk_shstd_scrvb$S --horizon 16000 --cells $P:7 $P:8 "$@"
$G --ft "$FT" --parent-offshell auto "${VB[@]}" --family ltumk_shstd_ftLvb$S --ks 4,5,6 "$@"
$G --ft "$FT" --parent-offshell auto "${VB[@]}" --family ltumk_shstd_ftLvb$S --horizon 16000 --cells $P:7 $P:8 "$@"
