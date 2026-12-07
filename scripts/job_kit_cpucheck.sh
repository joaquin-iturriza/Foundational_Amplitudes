#!/bin/bash
#SBATCH --job-name=kit_cpucheck
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=kit_cpucheck_%j.out
#SBATCH --error=kit_cpucheck_%j.out
# kit_benchmark's held-out-parent CPU check as a registered CPU job with host memory (the same two commands as the
# `site run --job` checks ccj_7ce4435370e4 / ccj_cb6434792d19, the latter OOM-killed at 2 GB in its plotting stage):
# 2 iterations of the parent on a few events, then the A_ft fine-tune on it.
#   site submit ccin2p3 FA scripts/job_kit_cpucheck.sh --item kit_benchmark --est-gpu-hours 0 --hdr=--gres= --hdr=--partition=htc --env CHECK=tt|qqg|ttsu|ftsu|B [--env KIT_FROM=<A run dir>]
set -e
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
Q="data.train_subsample=200 data.eval_subsample=200 training.batchsize=64 evaluation.batchsize=256 evaluation.train_subsample=200 training.heterosc_sigma_stage_steps=2 training.heterosc_sigma_stage_validations=1"   # a 250-step sigma stage validating 1411 pools every 10 steps outruns a CPU job (FA-ccin2p3-0de765f0: TIMEOUT at 4 h, sigma stage iteration 112)
case "$CHECK" in
  tt)  P="heldout base=defaults tag=kittt_final_zz_cpucheck6 iters=2 lr=0.0043"; K=dsave_parent_heldout_kittt_final_zz_cpucheck6
       F="kit_ee_tt__virt_finite 2000 2 A_ft"; T=zz_cpucheck_ftfinal7 ;;
  qqg) P="finale base=defaults recipe=recipes/transfer_finale_kit_heldout_qqg.yaml tag=kitqqg_final_zz_cpucheck3 iters=2 lr=0.00133"
       K=dsave_parent_finale_kitqqg_final_zz_cpucheck3; F="kit_ee_uug__me2 2000 2 A_ft"; T=zz_cpucheck_ftfinal4 ;;
  # ttsu: the held-out t t~ parent on T_U = V/B - U (trees on R, one-loop pools on V/B - U) and its A_ft, scored
  # (kit_benchmark step 33; the scoring adds U back)
  ttsu) SU="data.target_over_born=true data.target_loop_subtract=U"
       P="heldout base=defaults tag=kittt_vbsu_zz_cpucheck iters=2 lr=0.0043 $SU data.target_over_born_tree_r=true"
       K=dsave_parent_heldout_kittt_vbsu_zz_cpucheck; F="kit_ee_tt__virt_finite 2000 2 A_ft $SU"; T=zz_cpucheck_ftvbsu; NOSC= ;;
  # ftsu: parent T itself (final4, on R) fine-tuned onto T_U = V/B - U through fine_tune.target_switch=vbsu, scored
  # (kit_benchmark step 33 after the design review; the parent is reused, never retrained here)
  # tree_r keeps the R keys on (R stays for tree pools; the KIT virtual is a loop pool, so V/B): without it
  # resolve_target_keys turns target_physics_factor off and the parent's frozen stats refuse it (FA-jeanzay-7bc06271)
  ftsu) P=; K=dsave_parent_heldout_kittt_final4
       F="kit_ee_tt__virt_finite 2000 2 A_ft data.target_over_born=true data.target_over_born_tree_r=true data.target_loop_subtract=U fine_tune.target_switch=vbsu"
       T=zz_cpucheck_ftsw_vbsu${CHECK_RETRY:+_r$CHECK_RETRY}; NOSC= ;;
  # B: (sigma stage cut to 2 steps as in Q: FA-ccin2p3-8290bb05's 250-step stage ran ~40 s/step on CPU)
  # B: one protocol-B continuation from KIT_FROM (a protocol-A run dir) on a few events, scoring on (kit_benchmark step 29's B pairs)
  B)   [ -n "$KIT_FROM" ] || { echo "CHECK=B needs KIT_FROM=<protocol A run dir>"; exit 2; }
       exec env KIT_SELECT=config KIT_NVAL=2000 KIT_NTEST=2000 bash scripts/job_kit.sh kit_ee_tt__virt_finite 2000 2 B \
         training.batchsize=64 evaluation.batchsize=256 evaluation.train_subsample=500 training.heterosc_sigma_stage_steps=2 training.heterosc_sigma_stage_validations=1 tag=zz_cpucheck_B${CHECK_RETRY:+_r$CHECK_RETRY}_$(basename "$KIT_FROM") ;;
  *) echo "CHECK=tt|qqg|ttsu|ftsu|B"; exit 2 ;;
esac
# a parent that already passed its stage (its best model saved) is reused: only the fine-tune is checked again
ls runs/data_saving/$K/models/model_run0_best.pt* >/dev/null 2>&1 || { [ -n "$P" ] || { echo "no parent $K"; exit 2; }; bash scripts/job_datasaving_parent.sh $P $Q; }
env KIT_PARENT=runs/data_saving/$K KIT_SELECT=config KIT_NVAL=2000 KIT_NTEST=2000 KIT_NO_SCORE=${NOSC-1} \
  bash scripts/job_kit.sh $F training.lr=0.01114 training.batchsize=64 evaluation.batchsize=256 evaluation.train_subsample=500 tag=$T
