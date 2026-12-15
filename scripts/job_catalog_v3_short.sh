#!/bin/bash
#SBATCH --job-name=catalog_v3_short
#SBATCH --cpus-per-task=5
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=catalog_v3_short_%j.out
#SBATCH --error=catalog_v3_short_%j.out
#
# D115 (the user, 2026-10-25: "switch to the new catalog now that it's done, run the pretrainings there"): catalog_v3's
# short pretrainings, the short setup of Daniel's catalog round (scripts/job_catalog_norm.sh short: hp58's configuration and
# HPs, 1e4 train and 200 val events per process, 5 epochs, in memory) on recipes/catalog_v3_train.yaml (1397 pools,
# 5 epochs: 4264 steps), then every held-out axis read zero-shot (tools/zero_shot_parent.py, 2000 val
# events per process; the one-loop H5 pools on log|M|, --signed-magnitude). Arms (named for what they are; the
# first round's runs were started as B, Q, Qc, Qtwin and their directories renamed to these):
#   baseline               one standardization shared by all processes, log|M|^2 in GeV
#   dimensionless          the adopted target: |M|^2 made dimensionless per event (s_hat), divided by its coupling
#                          orders, with each extra particle's emission scale; dimensionless inputs; the arXiv:2606.23791
#                          diagram encoder (Daniel's catalog round: DlessInOrdQ)
#   dimensionless_context  the same with a learned per-process context vector (16, zeroed on half the events)
#   dimensionless_pp       the same with every hadronic tree class trained on 13 TeV pp events (the pp study)
#   dimensionless_twin     the same trained on the removal twin (recipes/catalog_v3_twin_train.yaml, 1246 pools: none with a tau or nu_tau in any
#          layer, none built on the quartic gauge family), read besides the axes on H3p (the 136 pools with the never-seen
#          tau or nu_tau) and H4 (the 15 quartic-gauge pools); 5 epochs of its own set (3803 steps)
# Every arm carries the sign head for catalog_v3's signed one-loop pools (the signed A/B, docs/results.tex) and so trains
# on the MSE with the arithmetic mean over processes (the sign head is not wired into the het loss): one loss for all.
#   dimensionless_shat     the same with s_hat alone as the target's reference scale (the shape proxy's candidate)
#   dimensionless_hybrid   the s_hat target plus a per-process constant from the events' momenta (the hybrid reference scale)
#   dimensionless_blend050, dimensionless_blend025   the hybrid target plus 0.5 / 0.25 of the emission-scale term minus its process mean
#   dimensionless_muon     the dimensionless arm trained with Muon (decoupled weight decay 0.1, update RMS matched to AdamW's)
#                          on muP's 32 hidden matrices and AdamW as before on the rest (optim/muon.py; the Muon test, D144/D146)
#   dimensionless_seed2, dimensionless_muon_seed2   the same two with a second seed (model init and batch order, seed 43;
#                          the pools and their order unchanged)
#   v4_dimensionless_muon, v4_dimensionless_muon_seed2, dimensionless_muon_best_seed2, dimensionless_muon_best   catalog_v4 against catalog_v3 with
#                          Muon at its search's best (catalog_coverage; runs/catalog_v4_short/<arm>, $SCRATCH/zz_v4_short_<arm>)
#   v4_dimensionless_muon_pp, v4_dimensionless_muon_pp_seed2   the pure-default bound: v4_dimensionless_muon[_seed2] with
#                          every hadronic tree training class on its 13 TeV MadEvent pp events
#                          (recipes/catalog_v4_pp_mixed_train.yaml), read besides on every hadronic catalog_v4 class's pp
#                          pool (PP4, recipes/catalog_v4_pp_test.yaml, scored on its TEST split, 2000 events); the
#                          controls read PP4 with mode eval, V3_AXES=PP4
# Mode smoke also fine-tunes the smoke parent on one held-out probe, 20 steps, with AdamW and with Muon (tools/catalog_ft.py;
# catalog_v3 arms only).
#   site submit ccin2p3 FA scripts/job_catalog_v3_short.sh --hdr=--mem=<M> -- <arm> [smoke|eval]
# --mem from measured peak RSS (sacct MaxRSS, CC-IN2P3, 2026-11-04) with a margin under 2x: in-memory arms (1e4 train
# events per process, e.g. v4_het_control[_seed2] 62899733/31: 10.4/11.1 GB) 16G; memmap arms and v4_het_long_best
# (whole set, the ~20 GB cache mapped: w8 62936935 22.3 GB, w32 62936969 22.5 GB, the 4x best read 62943062 20.7 GB)
# 32G; eval-only reads of an arm's checkpoint (62921473: 1.3 GB) 8G
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
ARM="${1:?baseline, baseline_sign_pairs, baseline_sign_pairs_bounded, baseline_sign_near, baseline_more_signed, baseline_seed2, baseline_more_signed_seed2, baseline_more_signed_seed2_steplog, baseline_more_signed_muon, dimensionless, dimensionless_shat, dimensionless_hybrid, dimensionless_blend050, dimensionless_blend025, dimensionless_context, dimensionless_twin, dimensionless_pp, dimensionless_muon, dimensionless_seed2, dimensionless_muon_seed2, muon_search_best_adamw, muon_search_best_muon, sign_search_best, dimensionless_muon_best_seed2, dimensionless_muon_best, v4_dimensionless_muon, v4_dimensionless_muon_seed2, v4_dimensionless_muon_pp, v4_dimensionless_muon_pp_seed2, v4_dimensionless_muon_default50[_seed2], v4_dimensionless_muon_default25[_seed2], v4_dimensionless_muon_more_signed, v4_dimensionless_muon_more_signed_seed2, v4_dimensionless_muon_more_signed_seed3, v4_dimensionless_muon_more_signed_seed4, v4_het_control[_seed2], v4_het_control_magnitude[_seed2|_seed3|_seed4], v4_het_control_signhead[_seed2|_seed3|_seed4], v4_het_signhead_matched_<event|const>[_seed2|_seed3|_seed4], v4_het_signhead_branch[_seed2|_seed3|_seed4], v4_het_default50[_seed2], v4_het_default25[_seed2], v4_het_default25_eeonly[_seed2], v4_het_default25_pponly[_seed2], v4_het_warm25_k<533|1066|2132>[_seed2], v4_het_cont_k<533|1066|2132>[_seed2], v4_het_warm25t_k533[_seed2], v4_het_warm25f_k533[_seed2], v4_het_warm25u_k533[_seed2], v4_het_warm25a_k533[_seed2], v4_het_warm25e_k533[_seed2], v4_het_warm25m_k533[_seed2], v4_het_control_ckpt[_seed2], v4_het_warm50_k<K>[_seed2], v4_het_warmmag_k<K>[_seed2], v4_mse_cont_k<K>[_seed2|_seed3|_seed4], v4_mse_warm25_k<K>[_seed2], v4_mse_warm50_k<K>[_seed2], v4_mse_warmpp_k<K>[_seed2], v4_mse_warmsx_k<K>[_seed2|_seed3|_seed4], v4_het_warm25t_k533_from<2132|3198|final>[_seed2], v4_het_ws_<final_default|step3198_default|step3198_continue|step3198_continue_optstate|step2132_continue|final_lr3x>[_seed2], v4_het_control_wsd, v4_het_noise_scale, v4_het_update_noise, v4_het_update_scales, v4_het_update_precond, v4_het_wsx_<default_rerun|shrinkperturb|share50_k267|wsdbranch25|wsdbranch50|wsdfinal_default|wsdfinal_default50>, v4_het_default25_wsd, v4_dimensionless_muon_seed3, v4_dimensionless_muon_seed4, sign_pair_best, sign_pair_best_seed2, sign_off_best or sign_off_best_seed2}"; MODE="${2:-}"
SRC=runs/dancat_het_pre/trial_0058
TRAIN="$PROJECT_DIR/recipes/catalog_v3_train.yaml"
# the sign head for the signed one-loop pools; the diagram encoder's edge labels for the BSM layer's particles
COMMON=(training.loss=MSE ++training.loss_aggregation=mean ++training.sign_head=true
        ++model.diagram_encoder_llm4lhc.bsm_labels=true)
DIM=(++data.target_physics_factor=true ++data.target_physics_dim_only=true ++data.target_physics_s0=1.0
     ++data.dimensionless_inputs=true ++data.target_physics_orders=true ++data.target_physics_dim_ref=qperp
     ++data.shared_standardization=true ++data.affine_multiplicity_std=false)
# the Muon search's best (sweep/sweep_config_ccin2p3_muon_test_search_muon.yaml, trial_1860; par:v3_muon, D155)
MUON_BEST=(training.optimizer=MuonAdamW ++training.lr=0.004997423 ++training.muon_weight_decay=0.02171863)
# the k=533 warm start tuned on the validation MSE of the mean (plan warm_start step 6, D291/D298): best trial hp_1333 of
# sweep/sweep_config_ccin2p3_ws_c1_k533_mse_wsd_hpo.yaml (ws_c1_k533_mse_wsd_hpo8, val MSE of mu 0.0283326), its
# searched HPs with the WSD schedule and mu_mse checkpoint selection (the sigma stage still selects on nll, run.py);
# lr_scale and layer_decay go through WS_LR_SCALE/WS_LD (warm arms) or the growth block (GROW_HP=1333)
WS_M_HP=(++training.muon_weight_decay=0.16672539879714493 ++training.regularization_lambda=1.4854123504075623e-09
         ++training.cosanneal_warmup_frac=0.12411841467022895 ++training.cosanneal_eta_min=4.786345804539106e-09
         ema=false ++training.ema_decay=0.9250910269171 ++training.scheduler=WSD
         ++training.wsd_cooldown_frac=0.1640708651393652 ++training.heterosc_select=mu_mse)
WS_M_LR_SCALE=1.8477718659435107; WS_M_LD=0.8749838606454432
HET=; SIGNHEAD=; WS_PARENT=; K=; WS_LR_SCALE=; WS_LD=; WS_CKPT=model_run0_best; WS_PRE_SIGMA=; WS_FILL=; WS_MUWARM=; WS_ADWARM=; WS_OPTSTATE=; WS_MSE=; WS_TSTATS=; TRAIN_ONLY=; CAT=v3; CROSS=()   # HET: a het-loss arm (set by its case); the catalog whose held-out axes the arm reads; extra reads after them (XV3, XV4, PP: axis_recipe)
# the sign extension's recipe ($TRAIN): the control's pools, in its order, then only one-loop extension pools
signext_check() {
    python - "$TRAIN" "$PROJECT_DIR/recipes/catalog_v4_base_train.yaml" <<'PY'
import sys, yaml
a, b = (yaml.safe_load(open(f)) for f in sys.argv[1:])
n = len(b["processes"]); ext = a["processes"][n:]
assert a["processes"][:n] == b["processes"] and {k: v for k, v in a.items() if k != "processes"} == \
    {k: v for k, v in b.items() if k != "processes"}, "V4_SIGNEXT base recipe differs from catalog_v4_base_train.yaml"
assert ext and all(p["name"].endswith("_nlo") for p in ext), "V4_SIGNEXT extension pools missing or not one-loop"
print(f"V4_SIGNEXT_RECIPE {n} control pools + {len(ext)} sign-changing one-loop pools")
PY
}
# step 7's warm arms (below): the het parent's setup, and the MSE parent's (seed suffix, parent, K)
ws_het_setup() {
    CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}"); CROSS=(PP4 EE4 HD4 HD5); HET=1
    PAR=v4_het_control; case "$ARM" in *_seed2) NORM+=(seed=43); PAR=v4_het_control_seed2 ;; esac
    COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=false
            ++model.diagram_encoder_llm4lhc.bsm_labels=true)
    K=${ARM##*_k}; K=${K%_seed2}; WS_PARENT="$PAR"
}
wsx_setup() {   # plan warm_start step 14 (v4_het_wsx_*): seed 42, the het control's setup, k=533 from v4_het_control
    CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}"); CROSS=(PP4 EE4 HD4 HD5); HET=1
    COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=false
            ++model.diagram_encoder_llm4lhc.bsm_labels=true)
    K=533; WS_PARENT=v4_het_control
}
wsx_branch() {  # the WSD parent's step-3731 live weights and their optimizer state, (1 - sqrt) cooldown over all k steps, no warmup
    WS_PARENT=v4_het_control_wsd; WS_CKPT=model_run0_step3731; WS_PRE_SIGMA=1; WS_OPTSTATE=1
    NORM+=(++fine_tune.start_weights=live ++training.scheduler=WSD ++training.wsd_cooldown_frac=1.0 ++training.cosanneal_warmup_frac=0.0
           ++training.cosanneal_warmup_steps=0)
}
ws_mse_setup() {
    CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}"); CROSS=(PP4 EE4 HD4 HD5); WS_MSE=1
    local SFX=
    case "$ARM" in *_seed2) SFX=_seed2; NORM+=(seed=43) ;; *_seed3) SFX=_seed3; NORM+=(seed=44) ;;
                   *_seed4) SFX=_seed4; NORM+=(seed=45) ;; esac
    case "$ARM" in v4_mse_cont_k*|v4_mse_warmsx_k*) ;;
        *_seed3|*_seed4) echo "warm_start arm $ARM: seeds 44/45 only on mse_cont and mse_warmsx (the design's seeds)"; return 1 ;; esac
    K=${ARM##*_k}; K=${K%$SFX}; WS_PARENT=v4_dimensionless_muon$SFX
}
case "$ARM" in
    baseline)              NORM=(++data.shared_standardization=true ++data.affine_multiplicity_std=false) ;;
    dimensionless)         NORM=("${DIM[@]}") ;;
    dimensionless_context) NORM=("${DIM[@]}" ++model.context_dim=16 ++model.context_dropout=0.5) ;;
    # the shape proxy's candidate (docs/results.tex, par. The shape proxy on catalog_v3; D99): the same dimensionless
    # inputs and orders, the target's reference scale s_hat alone in place of the emission scales
    dimensionless_shat)    NORM=("${DIM[@]/target_physics_dim_ref=qperp/target_physics_dim_ref=shat}") ;;
    # the hybrid reference scale (docs/results.tex, par. The hybrid reference scale, a design; D129): the s_hat target
    # plus one constant per process, c_p = the mean over its own events of the emission scales minus (N - 4) log s_hat
    # (experiment._physics_hybrid_cp), so the shape within a process is the s_hat arm's and the class mean the
    # emission-scale arm's; everything else as the dimensionless arm
    dimensionless_hybrid)  NORM=("${DIM[@]/target_physics_dim_ref=qperp/target_physics_dim_ref=shat}" ++data.target_physics_hybrid=true) ;;
    # the blend of the hybrid and the emission scales (the user 2026-10-25, "run those two pretrainings blending
    # emission scales"): the hybrid target plus lambda times the per-event emission-scale term minus its process mean
    # (physics_scales.hybrid_blend); lambda 0 is the hybrid arm, 1 the dimensionless arm's target
    dimensionless_blend050) NORM=("${DIM[@]/target_physics_dim_ref=qperp/target_physics_dim_ref=shat}" ++data.target_physics_hybrid=true
                                  ++data.target_physics_hybrid_blend=0.5) ;;
    dimensionless_blend025) NORM=("${DIM[@]/target_physics_dim_ref=qperp/target_physics_dim_ref=shat}" ++data.target_physics_hybrid=true
                                  ++data.target_physics_hybrid_blend=0.25) ;;
    dimensionless_twin)    NORM=("${DIM[@]}"); TRAIN="$PROJECT_DIR/recipes/catalog_v3_twin_train.yaml" ;;
    # the pp study: the same target trained with every hadronic tree class on 13 TeV MadEvent pp events in place of its
    # shaped window (recipes/catalog_v3_pp_mixed_train.yaml; the other pools as in catalog_v3_train.yaml)
    dimensionless_pp)      NORM=("${DIM[@]}"); TRAIN="$PROJECT_DIR/recipes/catalog_v3_pp_mixed_train.yaml" ;;
    # the Muon test (D144, D146): the dimensionless arm with MuonAdamW at the same lr number (by muP's rule for Muon, its
    # update matches AdamW's at the base width); the second seeds of it and of the AdamW arm
    dimensionless_muon)    NORM=("${DIM[@]}" training.optimizer=MuonAdamW) ;;
    dimensionless_seed2)   NORM=("${DIM[@]}" seed=43) ;;
    dimensionless_muon_seed2) NORM=("${DIM[@]}" training.optimizer=MuonAdamW seed=43) ;;
    # the Muon test's stage 2 (D146): the best trial of each optimizer's 8-trial search at this horizon
    # (sweep/sweep_config_ccin2p3_muon_test_search_{adamw,muon}.yaml), read zero-shot only (mode eval) from its run dir
    muon_search_best_adamw) OUT_FIXED=runs/muon_test_search_adamw/trial_0768 ;;
    muon_search_best_muon)  OUT_FIXED=runs/muon_test_search_muon/trial_1860; CROSS=(XV4 PP) ;;
    # the sign head search's best trial by its objective val_total (sweep/sweep_config_ccin2p3_sign_head_search.yaml,
    # D155: pair sign head width 16, hidden 16, unbounded, no near-zero weighting, lr 1.246e-2), read zero-shot only
    # (mode eval) against baseline_more_signed_muon; catalog_v3's own axes only
    sign_search_best)       OUT_FIXED=runs/sign_head_search/trial_0177 ;;
    # catalog_v4's short pretrainings against catalog_v3's (catalog_coverage; D130 the coverage, D155 Muon): the
    # dimensionless arm with MuonAdamW at the Muon search's best (trial_1860 above: lr 4.997423e-3, decoupled weight
    # decay 0.02171863, the rest the arm's) on recipes/catalog_v4_base_train.yaml (1153 pools) at catalog_v3's 4264 steps:
    # same steps and batch, so about 6 epochs of each pool's 1e4 events where catalog_v3 has 5. Seeds 42 and 43; the
    # catalog_v3 pair is dimensionless_muon_best (trial_1860 retrained, seed 42) and dimensionless_muon_best_seed2 (seed 43). Besides its own
    # axes each reads the other catalog's pools of the probes held out in both (XV3/XV4,
    # recipes/make_catalog_v3v4_shared.py) and the 13 TeV pp pools (PP, recipes/catalog_v3_pp_test.yaml), which neither trains on
    dimensionless_muon_best_seed2) NORM=("${DIM[@]}" "${MUON_BEST[@]}" seed=43); CROSS=(XV4 PP) ;;
    # trial_1860 retrained at seed 42 with the order features and the target's alpha_s power from the diagrams
    # (experiment._orders_from_diagrams): trial_1860 had the table's alpha_s power on zp_uux_Y1g and thdm_uux_h2h3g
    # (2 of 1397 pools), so both catalog_v3 seeds now carry what catalog_v4's do
    dimensionless_muon_best) NORM=("${DIM[@]}" "${MUON_BEST[@]}"); CROSS=(XV4 PP) ;;
    v4_dimensionless_muon)  CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}"); CROSS=(XV3 PP)
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_base_train.yaml"; ITERS_FIXED=4264 ;;
    v4_dimensionless_muon_seed2) CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}" seed=43); CROSS=(XV3 PP)
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_base_train.yaml"; ITERS_FIXED=4264 ;;
    # third and fourth seeds (44, 45) of the control and of the sign extension (v3_prep_explore, the user 2026-10-30:
    # "Okay, yes to both"), everything else as the first two
    v4_dimensionless_muon_seed3|v4_dimensionless_muon_seed4) CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}"); CROSS=(XV3 PP)
                            case "$ARM" in *_seed3) NORM+=(seed=44) ;; *_seed4) NORM+=(seed=45) ;; esac
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_base_train.yaml"; ITERS_FIXED=4264 ;;
    # the pure-default bound (catalog_coverage, the design of 2026-10-29): the control v4_dimensionless_muon[_seed2]
    # with only the training recipe changed, catalog_v4_base_train.yaml with its 797 hadronic tree training classes on their
    # pp pools (466 pp13v4_, 331 reused pp13_; 1e4/2e3/2e3 events against 1e5/1e4/1e4); the other 356 entries are the
    # control's pools (analysis/catalog_v4/control_pool_check.py: 1068 of 1068 the same files and recipe ids); the same
    # 4264 steps
    v4_dimensionless_muon_pp)       CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}"); CROSS=(XV3 PP PP4)
                                    TRAIN="$PROJECT_DIR/recipes/catalog_v4_pp_mixed_train.yaml"; ITERS_FIXED=4264 ;;
    # the mixture A/B (catalog_coverage step 14, D178; the shares D194): v4_dimensionless_muon[_seed2] with only the training recipe
    # changed, catalog_v4_base_train.yaml with a default-sampled (MadEvent) share of 0.50 or 0.25 of each tree pool taken out
    # of the RAMBO bulk, the 0.35 flat and 0.15 forward shares kept (recipes/catalog_v4_default{50,25}_train.yaml);
    # read besides on the pp pools' test split (PP4) and the e+e- default test pools (EE4)
    v4_dimensionless_muon_default50|v4_dimensionless_muon_default50_seed2|v4_dimensionless_muon_default25|v4_dimensionless_muon_default25_seed2)
                            CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}"); CROSS=(XV3 PP PP4 EE4)
                            case "$ARM" in *_seed2) NORM+=(seed=43) ;; esac
                            SH=${ARM#v4_dimensionless_muon_default}; SH=${SH%_seed2}
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_default${SH}_train.yaml"; ITERS_FIXED=4264 ;;
    v4_dimensionless_muon_pp_seed2) CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}" seed=43); CROSS=(XV3 PP PP4)
                                    TRAIN="$PROJECT_DIR/recipes/catalog_v4_pp_mixed_train.yaml"; ITERS_FIXED=4264 ;;
    # catalog_v4 with more sign-changing one-loop pools (plan v3_prep_explore, the design of 2026-10-29): the control
    # v4_dimensionless_muon[_seed2] with only the training recipe changed, catalog_v4_base_train.yaml plus the extension's
    # pools whose train split holds both signs ($SCRATCH/zz_v4_signext/catalog_v4_train_signext.yaml, written by
    # scripts/job_catalog_v4_signext.sh, which builds their sidecars); the same 4264 steps. No XV3 read: catalog_v3's
    # pools are deleted (D167)
    v4_dimensionless_muon_more_signed|v4_dimensionless_muon_more_signed_seed2|v4_dimensionless_muon_more_signed_seed3|v4_dimensionless_muon_more_signed_seed4)
                            CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}"); CROSS=(PP)
                            case "$ARM" in *_seed2) NORM+=(seed=43) ;; *_seed3) NORM+=(seed=44) ;; *_seed4) NORM+=(seed=45) ;; esac
                            TRAIN="$SCRATCH/zz_v4_signext/catalog_v4_train_signext.yaml"; ITERS_FIXED=4264
                            # the control's pools, in its order, then only one-loop extension pools
                            signext_check || exit 1
                            ;;
    # the one-loop sign transfer (docs/results.tex, par. The signed one-loop pools' data: the kinematics decide the
    # sign within a pool, the arms fail it zero-shot), each the baseline with one change, at its HPs:
    #   baseline_sign_pairs  the sign logit also gets a pair term on the invariants the per-pool classifier used
    #                        (model.sign_pair_dim 16 per-particle pair features; wrappers._sign_pair_logit)
    #   baseline_sign_near   the sign loss weighs the events within a factor 10 of zero 10 times the others, each
    #                        pool's mean weight kept (training.sign_near_weight)
    # the factor 10 is the near-zero events' definition in that paragraph; sign_near_weight 10, sign_pair_dim 16 and
    # the pair MLP's 32 hidden units are open (unsourced) settings, one untuned value each: a loss says that value
    # does not help, not that the idea fails
    baseline_sign_pairs)   NORM=(++data.shared_standardization=true ++data.affine_multiplicity_std=false ++model.sign_pair_dim=16) ;;
    # the pair sign head again with its pair channels bounded (tanh) before their sums and products; the run writes
    # its per-step gradient norm (train_steps.npz), so a blow-up's lead-up is read
    baseline_sign_pairs_bounded) NORM=(++data.shared_standardization=true ++data.affine_multiplicity_std=false
                                 ++model.sign_pair_dim=16 ++model.sign_pair_bound=true) ;;
    # the baseline trained on more sign-changing one-loop pools (recipes/catalog_v3_train_signext.yaml: catalog_v3_train
    # plus the 95 one-loop pools of the coloured 2->3 training trees whose train events take both signs,
    # recipes/make_catalog_v3_train_signext.py), at the baseline's 4264 steps (same compute)
    baseline_more_signed)  NORM=(++data.shared_standardization=true ++data.affine_multiplicity_std=false)
                           TRAIN="$PROJECT_DIR/recipes/catalog_v3_train_signext.yaml"; ITERS_FIXED=4264 ;;
    # second seeds of the baseline and of the more-signed-pools arm (seed 43: model init and batch order; the pools and
    # their order unchanged), to size the third sign arm's gain and cost against seed spread
    baseline_seed2)        NORM=(++data.shared_standardization=true ++data.affine_multiplicity_std=false seed=43) ;;
    baseline_more_signed_seed2) NORM=(++data.shared_standardization=true ++data.affine_multiplicity_std=false seed=43)
                           TRAIN="$PROJECT_DIR/recipes/catalog_v3_train_signext.yaml"; ITERS_FIXED=4264 ;;
    # the more-signed-pools arm's seed 43 again, unchanged, in its own run dir so it trains (the first run's dir holds a
    # best checkpoint), now with the per-step record train_steps.npz: its blow-up at steps 1360 to 1445 read step by step
    baseline_more_signed_seed2_steplog) NORM=(++data.shared_standardization=true ++data.affine_multiplicity_std=false seed=43)
                           TRAIN="$PROJECT_DIR/recipes/catalog_v3_train_signext.yaml"; ITERS_FIXED=4264 ;;
    # the sign head search's comparison point (sweep/sweep_config_ccin2p3_sign_head_search.yaml, D155): the
    # more-signed-pools arm with MuonAdamW at the Muon search's best (lr 5e-3, decoupled weight decay 0.0217,
    # par:v3_muon), no pair head, no near-zero weighting; its result json carries val_total, the search's objective
    baseline_more_signed_muon) NORM=(++data.shared_standardization=true ++data.affine_multiplicity_std=false
                           ++training.optimizer=MuonAdamW ++training.lr=0.005 ++training.muon_weight_decay=0.0217)
                           TRAIN="$PROJECT_DIR/recipes/catalog_v3_train_signext.yaml"; ITERS_FIXED=4264 ;;
    # the pair sign head test (v3_prep_explore, the user 2026-10-26 "Yes, run that test."): the sign head search's
    # best trial (trial_0177: pair head width 16, hidden 16, unbounded; lr 1.246032e-2, warmup 0.08121988) retrained
    # at seeds 42 and 43, against the same with both sign knobs off (no pair head, no near-zero weighting), so the
    # pair head is the only difference; MuonAdamW at decay 0.0217, the more-signed-pools recipe, 4264 steps
    sign_pair_best|sign_pair_best_seed2|sign_off_best|sign_off_best_seed2)
                           NORM=(++data.shared_standardization=true ++data.affine_multiplicity_std=false
                                 ++training.optimizer=MuonAdamW ++training.lr=0.01246032 ++training.muon_weight_decay=0.0217
                                 ++training.cosanneal_warmup_frac=0.08121988 ++training.sign_near_weight=1.0)
                           case "$ARM" in sign_pair_*) NORM+=(++model.sign_pair_dim=16 ++model.sign_pair_hidden=16
                                                              ++model.sign_pair_bound=false) ;;
                                          *) NORM+=(++model.sign_pair_dim=0) ;; esac
                           case "$ARM" in *_seed2) NORM+=(seed=43) ;; esac
                           TRAIN="$PROJECT_DIR/recipes/catalog_v3_train_signext.yaml"; ITERS_FIXED=4264 ;;
    baseline_sign_near)    NORM=(++data.shared_standardization=true ++data.affine_multiplicity_std=false
                                 ++training.sign_near_weight=10 ++training.sign_near_factor=10) ;;
    # the het-loss uncertainty read (catalog_coverage step 15, D220; the het loss of D52): the control
    # v4_dimensionless_muon[_seed2] and the step-14 mixture arms default50/default25[_seed2] with only the loss changed:
    # training.loss=HETEROSC with the parent config's het defaults (heterosc_select nll, heterosc_beta 0,
    # sigma_after_pool) and run.py's sigma-only stage on the best checkpoint (250 steps, <run>/sigma_stage); the sign
    # head off (asserted incompatible with HETEROSC), so the 63 sign-changing one-loop training pools take their
    # per-pool signedlog target instead of log|x| plus the sign loss. Read on the held-out axes, PP4 and EE4 from the
    # sigma stage (mu frozen there, so its MSE is the main run's; sigma calibrated); no XV3 (pools deleted), no
    # catalog_v3 PP (outside the design)
    # the control apart from the shares: one TRAIN= per branch, which submit_guard's recipe read needs
    v4_het_control|v4_het_control_seed2)
                            CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}"); CROSS=(PP4 EE4); HET=1
                            case "$ARM" in *_seed2) NORM+=(seed=43) ;; esac
                            COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=false
                                    ++model.diagram_encoder_llm4lhc.bsm_labels=true)
                            ITERS_FIXED=4264
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_base_train.yaml" ;;
    # the het control rerun keeping two models from before its cosine schedule has decayed (plan warm_start step 5,
    # D289): the same setup, the EMA model also written at steps 2132 and 3198 (training.save_model_at_steps; lr at
    # about 0.65 and 0.20 of peak); training only (no sigma stage, no reads): the parent of the from<step> warm starts
    v4_het_control_ckpt|v4_het_control_ckpt_seed2)
                            CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}" "++training.save_model_at_steps=[2132,3198]"
                                          ++training.heterosc_sigma_stage_steps=0)
                            case "$ARM" in *_seed2) NORM+=(seed=43) ;; esac
                            COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=false
                                    ++model.diagram_encoder_llm4lhc.bsm_labels=true)
                            ITERS_FIXED=4264; TRAIN_ONLY=1
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_base_train.yaml" ;;
    # the het control with the 63 sign-changing one-loop training pools on their magnitude, log max(|x|, s) (the MSE
    # arms' sign-head target, no sign output: data.signed_magnitude_target) instead of signedlog; everything else the
    # het control's. Plan catalog_coverage step 47: whether the het arms' ~12x on the held-out one-loop pools (HD5) is
    # the loss or the signed pools' target; it reads HD4 and HD5 besides the control's axes
    # seeds 44, 45 (_seed3, _seed4) of it: the seed-paired reference of the sign-head arm below (D288)
    v4_het_control_magnitude|v4_het_control_magnitude_seed2|v4_het_control_magnitude_seed3|v4_het_control_magnitude_seed4)
                            CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}" ++data.signed_magnitude_target=true)
                            CROSS=(PP4 EE4 HD4 HD5); HET=1
                            case "$ARM" in *_seed2) NORM+=(seed=43) ;; *_seed3) NORM+=(seed=44) ;; *_seed4) NORM+=(seed=45) ;; esac
                            COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=false
                                    ++model.diagram_encoder_llm4lhc.bsm_labels=true)
                            ITERS_FIXED=4264
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_base_train.yaml" ;;
    # the het magnitude control with the sign head on (D287, plan catalog_coverage step 56): readout rows [mu, sign,
    # sigma] (models/lloca.py sign_channel), the MSE control's per-event sign cross-entropy on the 63 sign-changing
    # one-loop pools at weight 1 (sign_near_weight 1, no pair head); everything else v4_het_control_magnitude's, seeds
    # 42-45 paired with its seeds (same backbone initialisation at a seed, tests/test_het_sign_head.py)
    v4_het_control_signhead|v4_het_control_signhead_seed2|v4_het_control_signhead_seed3|v4_het_control_signhead_seed4)
                            CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}" ++data.signed_magnitude_target=true)
                            CROSS=(PP4 EE4 HD4 HD5); HET=1; SIGNHEAD=1
                            case "$ARM" in *_seed2) NORM+=(seed=43) ;; *_seed3) NORM+=(seed=44) ;; *_seed4) NORM+=(seed=45) ;; esac
                            COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=true
                                    ++training.sign_loss_weight=1.0 ++training.sign_near_weight=1.0 ++model.sign_pair_dim=0
                                    ++model.diagram_encoder_llm4lhc.bsm_labels=true)
                            ITERS_FIXED=4264
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_base_train.yaml" ;;
    # the het sign head with its gradient share matched to the MSE control's (plan catalog_coverage step 61, D296):
    # step 56's arm had the het loss's gradient at ~75x the MSE control's (pre-clip median norm, het_sign_diag.json),
    # so at sign_loss_weight 1 the sign cross-entropy, the same per event under both losses, was a ~75x smaller share
    # of the trunk's gradient. _event: each event's cross-entropy times the het NLL's own factor on its mu gradient,
    # detached sigma^(2 beta)/(2 sigma^2) (training.sign_het_match); _const: sign_loss_weight 75, the seed geometric
    # mean of the het/MSE median gradient-norm ratio. Everything else v4_het_control_signhead's, seeds 42-45
    v4_het_signhead_matched_event|v4_het_signhead_matched_event_seed2|v4_het_signhead_matched_event_seed3|v4_het_signhead_matched_event_seed4|v4_het_signhead_matched_const|v4_het_signhead_matched_const_seed2|v4_het_signhead_matched_const_seed3|v4_het_signhead_matched_const_seed4)
                            CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}" ++data.signed_magnitude_target=true)
                            CROSS=(PP4 EE4 HD4 HD5); HET=1; SIGNHEAD=1
                            case "$ARM" in *_seed2) NORM+=(seed=43) ;; *_seed3) NORM+=(seed=44) ;; *_seed4) NORM+=(seed=45) ;; esac
                            case "$ARM" in *matched_event*) SW=(++training.sign_loss_weight=1.0 ++training.sign_het_match=true) ;;
                                           *) SW=(++training.sign_loss_weight=75.0 ++training.sign_het_match=false) ;; esac
                            COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=true
                                    "${SW[@]}" ++training.sign_near_weight=1.0 ++model.sign_pair_dim=0
                                    ++model.diagram_encoder_llm4lhc.bsm_labels=true)
                            ITERS_FIXED=4264
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_base_train.yaml" ;;
    # the het sign head on its own branch (plan catalog_coverage step 73, D296/D315): the sign logit from a copy of the
    # last transformer block fed the last block's input and the frames detached (model.net.sign_branch,
    # models/transformer_lloca_mup.py sign_block), clipped as its own group, so the sign loss never reaches the shared
    # trunk nor its clipped update. Everything else v4_het_control_signhead's, seeds 42-45
    v4_het_signhead_branch|v4_het_signhead_branch_seed2|v4_het_signhead_branch_seed3|v4_het_signhead_branch_seed4)
                            CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}" ++data.signed_magnitude_target=true)
                            CROSS=(PP4 EE4 HD4 HD5); HET=1; SIGNHEAD=1
                            case "$ARM" in *_seed2) NORM+=(seed=43) ;; *_seed3) NORM+=(seed=44) ;; *_seed4) NORM+=(seed=45) ;; esac
                            COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=true
                                    ++training.sign_loss_weight=1.0 ++training.sign_near_weight=1.0 ++model.sign_pair_dim=0
                                    ++model.diagram_encoder_llm4lhc.bsm_labels=true ++model.net.sign_branch=true)
                            ITERS_FIXED=4264
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_base_train.yaml" ;;
    # the het sign head on a deeper branch (plan catalog_coverage step 80, D296/D315): the sign logit from a copy of the
    # LAST 4 of the 8 blocks fed block 4's output and the frames detached (model.net.sign_branch_blocks=4), clipped as its
    # own group: half the network trained for the sign alone while the trunk stays the het magnitude's. Everything else
    # v4_het_signhead_branch's (k = 1)
    v4_het_signhead_branch4|v4_het_signhead_branch4_seed2|v4_het_signhead_branch4_seed3|v4_het_signhead_branch4_seed4)
                            CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}" ++data.signed_magnitude_target=true)
                            CROSS=(PP4 EE4 HD4 HD5); HET=1; SIGNHEAD=1
                            case "$ARM" in *_seed2) NORM+=(seed=43) ;; *_seed3) NORM+=(seed=44) ;; *_seed4) NORM+=(seed=45) ;; esac
                            COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=true
                                    ++training.sign_loss_weight=1.0 ++training.sign_near_weight=1.0 ++model.sign_pair_dim=0
                                    ++model.diagram_encoder_llm4lhc.bsm_labels=true ++model.net.sign_branch=true
                                    ++model.net.sign_branch_blocks=4)
                            ITERS_FIXED=4264
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_base_train.yaml" ;;
    # the beam ablation (catalog_coverage step 62, D295): the share 0.25 on the e+e- classes only (eeonly) or the
    # hadronic classes only (pponly), every other class catalog-sampled; recipes catalog_v4_default25_<beam>_train.yaml
    v4_het_default50|v4_het_default50_seed2|v4_het_default25|v4_het_default25_seed2|v4_het_default25_eeonly|v4_het_default25_eeonly_seed2|v4_het_default25_pponly|v4_het_default25_pponly_seed2)
                            CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}"); CROSS=(PP4 EE4); HET=1
                            case "$ARM" in *_seed2) NORM+=(seed=43) ;; esac
                            COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=false
                                    ++model.diagram_encoder_llm4lhc.bsm_labels=true)
                            ITERS_FIXED=4264
                            SH=${ARM#v4_het_}; SH=${SH%_seed2}
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_${SH}_train.yaml" ;;
    # warm start against pretraining from scratch with a change (plan entry warm_start, D282): the het control
    # v4_het_control[_seed2] (share 0, 4264 steps) loaded whole (fine_tune.pretrained_path: its final model, EMA
    # weights; its tokenizer and frozen data stats) and retrained K in {533, 1066, 2132} steps with the control's HPs and
    # schedule restarted (lr_scale 1, no layer decay, fresh optimizer), then its sigma stage. warm25: under the change,
    # the default-sampled share 0.25 (catalog_v4_default25_train.yaml); cont: the matched control, the same K steps on
    # the parent's own recipe. Seed s from the control at seed s. Reads: the het share arms' axes plus HD4, HD5
    v4_het_warm25_k*)       CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}"); CROSS=(PP4 EE4 HD4 HD5); HET=1
                            PAR=v4_het_control; case "$ARM" in *_seed2) NORM+=(seed=43); PAR=v4_het_control_seed2 ;; esac
                            COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=false
                                    ++model.diagram_encoder_llm4lhc.bsm_labels=true)
                            K=${ARM#v4_het_warm25_k}; K=${K%_seed2}; WS_PARENT="$PAR"
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_default25_train.yaml" ;;
    # step 6 (D303): warm25 at K=533 with the optimizer's moments filled first: 100 batches at lr 0
    # (fine_tune.moment_fill_steps, base_experiment._fill_optimizer_moments), then the same restarted schedule; the
    # matched control is v4_het_warm25_k533[_seed2] rerun in the same batch at the same commit
    v4_het_warm25f_k533|v4_het_warm25f_k533_seed2)
                            CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}"); CROSS=(PP4 EE4 HD4 HD5); HET=1
                            PAR=v4_het_control; case "$ARM" in *_seed2) NORM+=(seed=43); PAR=v4_het_control_seed2 ;; esac
                            COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=false
                                    ++model.diagram_encoder_llm4lhc.bsm_labels=true)
                            K=533; WS_PARENT="$PAR"; WS_FILL=100
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_default25_train.yaml" ;;
    # step 8 (D303, the fill's no-CAUSE branch): warm25 at K=533 with Muon's lr damped at the restart's start: the Muon
    # groups' lr times min(1, step/168) on top of the schedule (fine_tune.muon_warmup_steps, 168 = twice the
    # schedule's 84-step warmup), AdamW untouched; matched control the same-commit-data default restart
    # v4_het_warm25_k533[_seed2]_tagd303
    v4_het_warm25u_k533|v4_het_warm25u_k533_seed2)
                            CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}"); CROSS=(PP4 EE4 HD4 HD5); HET=1
                            PAR=v4_het_control; case "$ARM" in *_seed2) NORM+=(seed=43); PAR=v4_het_control_seed2 ;; esac
                            COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=false
                                    ++model.diagram_encoder_llm4lhc.bsm_labels=true)
                            K=533; WS_PARENT="$PAR"; WS_MUWARM=168
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_default25_train.yaml" ;;
    # step 9 (D303, step 8's NOT MUON branch): warm25 at K=533 with the AdamW groups' lr damped the same way
    # (fine_tune.adamw_warmup_steps=168, Muon untouched; arm a) or every group's (both multipliers, arm e: the ramp of
    # every group made step^2 up to step 84 and joined at 168); matched control the same default restart pair
    v4_het_warm25a_k533|v4_het_warm25a_k533_seed2|v4_het_warm25e_k533|v4_het_warm25e_k533_seed2)
                            CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}"); CROSS=(PP4 EE4 HD4 HD5); HET=1
                            PAR=v4_het_control; case "$ARM" in *_seed2) NORM+=(seed=43); PAR=v4_het_control_seed2 ;; esac
                            COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=false
                                    ++model.diagram_encoder_llm4lhc.bsm_labels=true)
                            K=533; WS_PARENT="$PAR"; WS_ADWARM=168
                            case "$ARM" in v4_het_warm25e_*) WS_MUWARM=168 ;; esac
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_default25_train.yaml" ;;
    # step 6 (D291/D298): warm25 at K=533 at the MSE-of-the-mean sweep's best trial (WS_M_HP above), seed s from the
    # control at seed s; the full job (sigma stage, every read)
    v4_het_warm25m_k533|v4_het_warm25m_k533_seed2)
                            CAT=v4; CROSS=(PP4 EE4 HD4 HD5); HET=1
                            NORM=("${DIM[@]}" training.optimizer=MuonAdamW ++training.lr=0.004997423 "${WS_M_HP[@]}")
                            WS_LR_SCALE=$WS_M_LR_SCALE; WS_LD=$WS_M_LD
                            PAR=v4_het_control; case "$ARM" in *_seed2) NORM+=(seed=43); PAR=v4_het_control_seed2 ;; esac
                            COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=false
                                    ++model.diagram_encoder_llm4lhc.bsm_labels=true)
                            K=533; WS_PARENT="$PAR"
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_default25_train.yaml" ;;
    # the tuned warm start (warm_start step 3, D284): warm25 at K=533 with the best trial of the DyHPO sweep
    # ws_c1_k533_hpo8 (sweep/sweep_config_ccin2p3_ws_c1_k533_hpo.yaml, hp_1860, val_loss_no_reg -2.75764), seed s
    # from the control at seed s
    # step 5 (D289): the tuned warm start from the rerun v4_het_control_ckpt[_seed2], from its step-2132 or step-3198
    # model or its final (best mean-stage) model; all three before any sigma stage, so the parent's sigma check is off
    # the restart study (plan warm_start, D307, D308): how the k=533 warm start under the share-0.25 change leaves the
    # parent, all from the checkpoint rerun v4_het_control_ckpt[_seed2] (pre-sigma models; parent lr 3.23e-3 = 0.646
    # of peak at step 2132, 1.01e-3 = 0.202 at 3198, 0 at its end). v4_het_ws_<start>_<restart>:
    #   final_default     its final model, the default restart (lr_scale 1, 84-step re-warm to peak, cosine to 0): control
    #   step3198_default  the step-3198 model, the same default restart (the checkpoint alone)
    #   step3198_continue the step-3198 model, lr starting at the checkpoint's own 0.202 of peak, no warmup, cosine to 0
    #                     over the 533 steps (the parent's schedule continued, compressed to k)
    #   step2132_continue the step-2132 model, the same from its 0.646 of peak
    #   final_lr3x        its final model, the default restart at 3x the peak lr (lr_scale 3: leave the valley)
    #   step3198_continue_optstate  step3198_continue with the parent's optimizer state at step 3198 loaded
    #                     (fine_tune.load_optimizer_state, plan warm_start step 13): the parent's run continued
    # the WSD parent (plan warm_start step 14, D319): the het control's setup with a warmup-stable-decay schedule whose
    # (1 - sqrt) cooldown is the last 533 steps (wsd_cooldown_frac 0.125 = 533/4264), the model and optimizer also
    # written at step 3731, the end of its stable phase (lr at peak); training only (no sigma stage, no reads)
    # critical_batch (D532): the WSD het control's setup, training only, with the gradient noise scale measured along
    # it (find_BS: every 10 steps, the batch's 8 chunk gradients of 2048 events; base_experiment._noise_measure) and its
    # check against 16 independent batch gradients at 5 steps (_noise_brute); records in <run>/noise_scale.json
    v4_het_noise_scale|v4_het_update_noise|v4_het_update_scales|v4_het_update_precond)
                            # D560: the update arm runs at the scan's batch-16384 best (runs/cbs_b16384/trial_1333/config.yaml,
                            # every HP that differs from the control, validation spacing included), so B_dL and B_crit share it
                            HPS=("${MUON_BEST[@]}"); [[ "$ARM" = v4_het_update_* ]] && HPS=(training.optimizer=MuonAdamW
                                ++training.lr=0.008246561 ++training.muon_weight_decay=0.01451547 ++training.regularization_lambda=8.398127e-07
                                ++training.cosanneal_warmup_frac=0.089705 ++training.cosanneal_eta_min=1.127397e-08 ++ema=true
                                ++training.ema_decay=0.968325 ++training.validate_every_n_steps=85 ++training.validate_frac=0)
                            CAT=v4; NORM=("${DIM[@]}" "${HPS[@]}" ++training.scheduler=WSD ++training.wsd_cooldown_frac=0.125
                                          ++training.heterosc_sigma_stage_steps=0 ++find_BS=true ++BS_finding.every=10
                                          ++BS_finding.chunks=8 ++BS_finding.brute_batches=16
                                          "++BS_finding.brute_at=[$([ "$MODE" = smoke ] && echo 20 || { [[ "$ARM" = v4_het_update_* ]] && echo 50,700,1690,2700 || echo 50,500,1500,3000,4100; })]")
                            # critical_batch D560: also the update-direction terms and the step's loss decrease, brute
                            # checks at hp 1333's target crossings (765/1700/2720), stopped at the last target (-2.30)
                            [[ "$ARM" = v4_het_update_* ]] && NORM+=(++BS_finding.update=true ++training.stop_at_val_loss=-2.30
                                          "++BS_finding.update_every=$([ "$MODE" = smoke ] && echo 10 || echo 50)")
                            # D560 repair: dL also at step sizes below the full update's overshoot (finding 2026-11-25 16:05)
                            [ "$ARM" = v4_het_update_scales ] && NORM+=("++BS_finding.update_scales=[0.01,0.03,0.1,0.3,1.0]")
                            # critical_batch 2026-11-28: the noise terms in the optimizer's own metric and the curvature reads
                            [ "$ARM" = v4_het_update_precond ] && NORM+=(++BS_finding.precond=true ++BS_finding.curv_h=0.1)
                            COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=false
                                    ++model.diagram_encoder_llm4lhc.bsm_labels=true)
                            ITERS_FIXED=4264; TRAIN_ONLY=1; TRAIN_SAVES=
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_base_train.yaml" ;;
    v4_het_control_wsd)     CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}" ++training.scheduler=WSD ++training.wsd_cooldown_frac=0.125
                                          "++training.save_model_at_steps=[3731]" ++training.heterosc_sigma_stage_steps=0)
                            COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=false
                                    ++model.diagram_encoder_llm4lhc.bsm_labels=true)
                            ITERS_FIXED=4264; TRAIN_ONLY=1; TRAIN_SAVES=3731
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_base_train.yaml" ;;
    # step 14 (D319), seed 42 only (D315), warm starts toward the C1 change (share 0.25) at the restart, v4_het_wsx_<arm>:
    #   default_rerun     v4_het_warm25_k533 again at this commit (the same-commit control; a new run directory)
    #   shrinkperturb     the same from the parent shrunk and perturbed: p <- 0.4 p + 0.1 p0 (fine_tune.shrink_perturb)
    #   share50_k267      the default restart on the share-0.50 recipe for 267 steps (as many default-sampled batches
    #                     as share 0.25 over 533)
    #   wsdbranch25|50    the WSD parent's step-3731 model and optimizer state, the cooldown run on the share-0.25 or
    #                     0.50 recipe: lr scale 1 (the parent's lr there), no warmup, (1 - sqrt) decay over all 533 steps
    #   wsdfinal_default  the WSD parent's final model (pre-sigma), the default restart on share 0.25
    v4_het_wsx_default_rerun)  wsx_setup; TRAIN="$PROJECT_DIR/recipes/catalog_v4_default25_train.yaml" ;;
    v4_het_wsx_shrinkperturb)  wsx_setup; NORM+=("++fine_tune.shrink_perturb=[0.4,0.1]"); TRAIN="$PROJECT_DIR/recipes/catalog_v4_default25_train.yaml" ;;
    v4_het_wsx_share50_k267)   wsx_setup; K=267; TRAIN="$PROJECT_DIR/recipes/catalog_v4_default50_train.yaml" ;;
    v4_het_wsx_wsdbranch25)    wsx_setup; wsx_branch; TRAIN="$PROJECT_DIR/recipes/catalog_v4_default25_train.yaml" ;;
    v4_het_wsx_wsdbranch50)    wsx_setup; wsx_branch; TRAIN="$PROJECT_DIR/recipes/catalog_v4_default50_train.yaml" ;;
    v4_het_wsx_wsdfinal_default) wsx_setup; WS_PARENT=v4_het_control_wsd; WS_CKPT=model_run0_best; WS_PRE_SIGMA=1
                               TRAIN="$PROJECT_DIR/recipes/catalog_v4_default25_train.yaml" ;;
    # step 15 (D319, seed 42, D315): the matched from-scratch control under the WSD schedule and the simplest WSD recipe
    #   wsdfinal_default50  the WSD parent's final model (pre-sigma), the default restart on share 0.50
    #   v4_het_default25_wsd  the C1 change from scratch (share 0.25, 4264 steps) with the WSD parent's schedule
    #                     (WSD, (1 - sqrt) cooldown over the last 0.125 = 533/4264), its sigma stage, reads PP4 EE4 HD4 HD5
    v4_het_wsx_wsdfinal_default50) wsx_setup; WS_PARENT=v4_het_control_wsd; WS_CKPT=model_run0_best; WS_PRE_SIGMA=1
                               TRAIN="$PROJECT_DIR/recipes/catalog_v4_default50_train.yaml" ;;
    v4_het_default25_wsd)   CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}" ++training.scheduler=WSD ++training.wsd_cooldown_frac=0.125)
                            CROSS=(PP4 EE4 HD4 HD5); HET=1
                            COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=false
                                    ++model.diagram_encoder_llm4lhc.bsm_labels=true)
                            ITERS_FIXED=4264
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_default25_train.yaml" ;;
    v4_het_ws_*)            CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}"); CROSS=(PP4 EE4 HD4 HD5); HET=1; WS_PRE_SIGMA=1
                            PAR=v4_het_control_ckpt; case "$ARM" in *_seed2) NORM+=(seed=43); PAR=v4_het_control_ckpt_seed2 ;; esac
                            COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=false
                                    ++model.diagram_encoder_llm4lhc.bsm_labels=true)
                            V=${ARM#v4_het_ws_}; V=${V%_seed2}
                            case "$V" in
                                final_default)     WS_CKPT=model_run0_best ;;
                                step3198_default)  WS_CKPT=model_run0_step3198 ;;
                                step3198_continue) WS_CKPT=model_run0_step3198; WS_LR_SCALE=0.20233
                                                   NORM+=(++training.cosanneal_warmup_frac=0.0 ++training.cosanneal_warmup_steps=0) ;;
                                step2132_continue) WS_CKPT=model_run0_step2132; WS_LR_SCALE=0.64557
                                                   NORM+=(++training.cosanneal_warmup_frac=0.0 ++training.cosanneal_warmup_steps=0) ;;
                                final_lr3x)        WS_CKPT=model_run0_best; WS_LR_SCALE=3.0 ;;
                                step3198_continue_optstate) WS_CKPT=model_run0_step3198; WS_LR_SCALE=0.20233; WS_OPTSTATE=1
                                                   NORM+=(++training.cosanneal_warmup_frac=0.0 ++training.cosanneal_warmup_steps=0) ;;
                                *) echo "warm_start arm $ARM: final_default, step3198_default, step3198_continue, step3198_continue_optstate, step2132_continue or final_lr3x"; exit 1 ;;
                            esac
                            K=533; WS_PARENT="$PAR"
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_default25_train.yaml" ;;
    v4_het_warm25t_k533_from*) CAT=v4; CROSS=(PP4 EE4 HD4 HD5); HET=1
                            NORM=("${DIM[@]}" training.optimizer=MuonAdamW ++training.lr=0.004997423
                                  ++training.muon_weight_decay=0.048169382 ++training.regularization_lambda=1.3124888e-08
                                  ++training.cosanneal_warmup_frac=0.18332261 ++training.cosanneal_eta_min=3.2344227e-08
                                  ++ema=true ++training.ema_decay=0.95566309)
                            WS_LR_SCALE=0.17409760; WS_LD=0.91532418; WS_PRE_SIGMA=1
                            PAR=v4_het_control_ckpt; case "$ARM" in *_seed2) NORM+=(seed=43); PAR=v4_het_control_ckpt_seed2 ;; esac
                            COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=false
                                    ++model.diagram_encoder_llm4lhc.bsm_labels=true)
                            FROM=${ARM#v4_het_warm25t_k533_from}; FROM=${FROM%_seed2}
                            case "$FROM" in 2132|3198) WS_CKPT=model_run0_step$FROM ;; final) WS_CKPT=model_run0_best ;;
                                *) echo "warm_start arm $ARM: from must be 2132, 3198 or final"; exit 1 ;; esac
                            K=533; WS_PARENT="$PAR"
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_default25_train.yaml" ;;
    v4_het_warm25t_k*)      CAT=v4; CROSS=(PP4 EE4 HD4 HD5); HET=1
                            NORM=("${DIM[@]}" training.optimizer=MuonAdamW ++training.lr=0.004997423
                                  ++training.muon_weight_decay=0.048169382 ++training.regularization_lambda=1.3124888e-08
                                  ++training.cosanneal_warmup_frac=0.18332261 ++training.cosanneal_eta_min=3.2344227e-08
                                  ++ema=true ++training.ema_decay=0.95566309)
                            WS_LR_SCALE=0.17409760; WS_LD=0.91532418
                            PAR=v4_het_control; case "$ARM" in *_seed2) NORM+=(seed=43); PAR=v4_het_control_seed2 ;; esac
                            COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=false
                                    ++model.diagram_encoder_llm4lhc.bsm_labels=true)
                            K=${ARM#v4_het_warm25t_k}; K=${K%_seed2}; WS_PARENT="$PAR"
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_default25_train.yaml" ;;
    v4_het_cont_k*)         CAT=v4; NORM=("${DIM[@]}" "${MUON_BEST[@]}"); CROSS=(PP4 EE4 HD4 HD5); HET=1
                            PAR=v4_het_control; case "$ARM" in *_seed2) NORM+=(seed=43); PAR=v4_het_control_seed2 ;; esac
                            COMMON=(training.loss=HETEROSC ++training.loss_aggregation=mean ++training.sign_head=false
                                    ++model.diagram_encoder_llm4lhc.bsm_labels=true)
                            K=${ARM#v4_het_cont_k}; K=${K%_seed2}; WS_PARENT="$PAR"
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_base_train.yaml" ;;
    # step 7 (D283, D300; the superset design passed 2026-11-04T21:51): the other changes, each warm-started from the
    # parent without it and retrained K in {533, 1066, 2132} steps with it, the parent's schedule restarted (lr_scale 1,
    # no layer decay, fresh optimizer). Het parent v4_het_control[_seed2] (then its sigma stage):
    #   warm50   C2, the default-sampled share 0.50 (catalog_v4_default50_train.yaml); matched control v4_het_cont_k*
    #   warmmag  C8, the signed one-loop pools on their magnitude (data.signed_magnitude_target, the base recipe);
    #            target_stats parent_shared (the re-targeted pools resolve their own transform, the parent's shared
    #            mu/sigma); matched control v4_het_cont_k*
    # MSE parent v4_dimensionless_muon[_seed2|_seed3|_seed4] (its best checkpoint; MSE with the sign head, no sigma stage):
    #   mse_cont     the matched control C_k: the same K steps on the parent's own recipe (seeds 42-45)
    #   mse_warm25   C3, share 0.25;  mse_warm50  C4, share 0.50 (target_stats parent: the parent's pools in its order)
    #   mse_warmpp   C5, the pp-mixed training set (catalog_v4_pp_mixed_train.yaml), target_stats parent_shared
    #   mse_warmsx   C6, the one-loop sign extension ($SCRATCH/zz_v4_signext/catalog_v4_train_signext.yaml, the
    #                control's pools in its order then the extension's), target_stats parent_shared (seeds 42-45)
    # Seed s from the parent at seed s; reads the het warm arms' axes (PP4 EE4 HD4 HD5 besides H1-H7c; H5's sign scoring
    # on the MSE arms, the sign head's)
    v4_het_warm50_k*)       ws_het_setup; TRAIN="$PROJECT_DIR/recipes/catalog_v4_default50_train.yaml" ;;
    v4_het_warmmag_k*)      ws_het_setup; NORM+=(++data.signed_magnitude_target=true); WS_TSTATS=parent_shared
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_base_train.yaml" ;;
    v4_mse_cont_k*)         ws_mse_setup || exit 1; TRAIN="$PROJECT_DIR/recipes/catalog_v4_base_train.yaml" ;;
    v4_mse_warm25_k*)       ws_mse_setup || exit 1; TRAIN="$PROJECT_DIR/recipes/catalog_v4_default25_train.yaml" ;;
    v4_mse_warm50_k*)       ws_mse_setup || exit 1; TRAIN="$PROJECT_DIR/recipes/catalog_v4_default50_train.yaml" ;;
    v4_mse_warmpp_k*)       ws_mse_setup || exit 1; WS_TSTATS=parent_shared
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_pp_mixed_train.yaml" ;;
    v4_mse_warmsx_k*)       ws_mse_setup || exit 1; WS_TSTATS=parent_shared
                            TRAIN="$SCRATCH/zz_v4_signext/catalog_v4_train_signext.yaml"
                            # the control's pools, in its order, then only one-loop extension pools (as the
                            # from-scratch arm v4_dimensionless_muon_more_signed checks)
                            signext_check || exit 1
                            ;;
    # a long-run DyHPO sweep's best trial read like the 1x width cells (catalog_coverage step 16's design: "Each
    # sweep's best trial (seed 42) is read like the other cells by an eval job (sigma-only stage plus every axis)"):
    # LONG_BEST=<sweep>/<trial> (runs/<sweep>/<trial>, trained with the sigma stage off). Mode eval only: the trial's
    # config, tokenizer, stats and best checkpoint are copied to runs/catalog_v4_long/best_<sweep>_<trial> (the trial
    # dir is left as it is), run.py's sigma-only stage (250 steps, the arms' setting) runs there on the trial's own
    # data path, then every axis of the 1x width cells is read from its sigma stage
    v4_het_long_best)       CAT=v4; CROSS=(PP4 EE4); HET=1
                            LB="${LONG_BEST:?LONG_BEST=<sweep>/<trial> for v4_het_long_best}"
                            SIGMA_FROM="runs/$LB"; OUT_FIXED="runs/catalog_v4_long/best_${LB//\//_}"
                            TRAIN="$PROJECT_DIR/recipes/catalog_v4_default25_train.yaml" ;;
    # catalog_case step 3 (D629, D646): the LLoCa pretrained on Daniel's published catalogue (llm_compare part (c)'s
    # best trial, its own sigma stage) read zero-shot on catalog_v4's axes, mode eval only (EVAL_SMOKE=1: two probes
    # per axis, the D395 smoke); every probe with an external b is left out (D646), and the two catalogues' physics
    # difference is allowed on every axis (TRAIN names the parent's catalogue; mode eval reads none of its pools)
    dan_c_best)             CAT=v4; CROSS=(PP4 EE4 HD4 HD5); HET=1; XDAN=1
                            OUT_FIXED=runs/llmcmp_c_qperp/trial_1860
                            TRAIN="$PROJECT_DIR/recipes/catalog_daniel_train.yaml" ;;
    # catalog_case step 11 (D834): one step-6 pretraining (a sweep trial's run dir, CATCASE_RUN, its own sigma stage) read
    # zero-shot, mode eval only, on the b-free probes (D646) of catalog_v4's axes and Daniel's held-out split (V3_AXES), plus DANID (the convention floor of the catalogue comparison, design 2026-12-11)
    catcase_read)           CAT=v4; CROSS=(HD5 DAN DANID); HET=1; NOB=1
                            OUT_FIXED="${CATCASE_RUN:?CATCASE_RUN=runs/catcase_<cell>_fullT/trial_<hp>}"
                            TRAIN="$PROJECT_DIR/recipes/$(python -c "import os, sys, yaml; print(os.path.basename(yaml.safe_load(open(sys.argv[1]))['data']['processes_file']))" "$OUT_FIXED/config.yaml")"   # its config holds the training site's absolute path
                            case "$TRAIN" in *catalog_daniel*) XDAN=1 ;; esac
                            : "${ZS_TEST:=1}"; : "${ZS_EVN:=10000}" ;;   # the design's test split, 1e4 events per probe (2026-12-11 reads ran on 2000 val events without it)   # a parent of Daniel's catalogue: its physics differs from our pools (step 3)
    *) echo "unknown arm $ARM"; exit 1 ;;
esac
if [ -n "$WS_PARENT" ]; then
    case "$K" in 533|1066|2132) ;; 267) case "$ARM" in v4_het_wsx_share50_k267) ;; *) echo "warm_start arm $ARM: K 267 only for v4_het_wsx_share50_k267"; exit 1 ;; esac ;; *) echo "warm_start arm $ARM: K must be 533, 1066 or 2132"; exit 1 ;; esac
    ITERS_FIXED=$K
    WS_PT="$PROJECT_DIR/runs/catalog_v4_short/$WS_PARENT/models/$WS_CKPT.pt.gz"
    [ -e "$WS_PT" ] || [ -e "${WS_PT%.gz}" ] || { echo "warm_start arm $ARM: no parent model $WS_PT"; exit 1; }
    [ -e "$WS_PT" ] || WS_PT="${WS_PT%.gz}"
    # the parent must be the finished het control (its sigma stage promoted into models/, D276); an MSE parent
    # (WS_MSE) has no sigma stage and must have none: its final model is its best checkpoint
    if [ -n "$WS_MSE" ]; then
        [ ! -e "$PROJECT_DIR/runs/catalog_v4_short/$WS_PARENT/sigma_stage" ] || { echo "warm_start arm $ARM: MSE parent $WS_PARENT has a sigma stage"; exit 1; }
    else
        [ -n "$WS_PRE_SIGMA" ] || [ -e "$PROJECT_DIR/runs/catalog_v4_short/$WS_PARENT/sigma_stage" ] || { echo "warm_start arm $ARM: $WS_PARENT has no sigma stage"; exit 1; }
    fi
    NORM+=(++fine_tune.pretrained_path="$WS_PT" ++fine_tune.lr_scale=${WS_LR_SCALE:-1.0} ++fine_tune.layer_decay=${WS_LD:-1.0}
           ++fine_tune.target_stats=${WS_TSTATS:-parent} ++fine_tune.offshell_stats=parent)
    [ -n "$WS_FILL" ] && NORM+=(++fine_tune.moment_fill_steps=$WS_FILL)
    [ -n "$WS_MUWARM" ] && NORM+=(++fine_tune.muon_warmup_steps=$WS_MUWARM)
    [ -n "$WS_ADWARM" ] && NORM+=(++fine_tune.adamw_warmup_steps=$WS_ADWARM)
    [ -n "$WS_OPTSTATE" ] && NORM+=(++fine_tune.load_optimizer_state=true)
    echo "WARM_START parent=$WS_PARENT pt=$WS_PT steps=$K recipe=$(basename "$TRAIN") lr_scale=${WS_LR_SCALE:-1.0} layer_decay=${WS_LD:-1.0} moment_fill=${WS_FILL:-0} muon_warmup=${WS_MUWARM:-0} adamw_warmup=${WS_ADWARM:-0} optimizer_state=${WS_OPTSTATE:-0} target_stats=${WS_TSTATS:-parent}"
fi
OUT="$PROJECT_DIR/${OUT_FIXED:-runs/catalog_${CAT}_short/$ARM}"; PRED="$SCRATCH/zz_${CAT}_short_$ARM"
[ -n "$SIGMA_FROM" ] && PRED="$SCRATCH/zz_v4_long_best_${LONG_BEST//\//_}"
[ "$ARM" = catcase_read ] && PRED="$SCRATCH/zz_catcase_read_${CATCASE_RUN//\//_}${CATCASE_TAG:+_$CATCASE_TAG}"   # one folder per read run (CATCASE_TAG: a variant read beside it)
if [ -n "$EVAL_SMOKE" ]; then
    [ -n "$XDAN$NOB" ] && [ "$MODE" = eval ] || { echo "EVAL_SMOKE only on dan_c_best or catcase_read, mode eval"; exit 1; }
    PRED="${PRED}_smoke"
fi
# an axis's recipe: the arm's catalog's held-out axis, or one of the cross reads
axis_recipe() { case "$1" in
    XV3) echo recipes/catalog_v3_shared_heldout.yaml ;; XV4) echo recipes/catalog_v4_shared_heldout.yaml ;;
    PP) echo recipes/catalog_v3_pp_test.yaml ;; PP4) echo recipes/catalog_v4_pp_test.yaml ;;
    EE4) echo recipes/catalog_v4_ee_test.yaml ;;
    # HD4: the held-out classes without a PP4/EE4 pool, on their default-sampled test pools (catalog_coverage step 18,
    # recipes/gen_catalog_v4_heldout_default.py)
    HD4) echo recipes/catalog_v4_heldout_default_test.yaml ;;
    # HD5: H5's 28 one-loop held-out classes on their default-sampled test pools (MadEvent Born events labelled by the
    # class's MadLoop, lhe label rule virt; catalog_coverage step 19)
    HD5) echo recipes/catalog_v4_heldout_default_H5_test.yaml ;;
    # DAN: Daniel's 139 held-out processes (arXiv:2606.23791's test split; dan_zeroshot_v4), their 13 TeV pp pools
    DAN) echo recipes/catalog_daniel_heldout.yaml ;;
    # DANID: the catalog_v4 training entries identical to one of DAN's processes, on their own test pools (calibration)
    DANID) echo recipes/catalog_v4_dan_identical.yaml ;;
    TR) echo "$TRAIN" ;; *) echo "recipes/catalog_${CAT}_heldout_$1.yaml" ;; esac; }
# TR (mode eval only, V3_AXES=TR): the arm's own training pools read by the same zero-shot scorer on their test
# split, the in-distribution reference of the held-out reads (v3_prep_explore, the shape gap, par:v4_tree_shape)
[ -n "$OUT_FIXED" ] && [ "$MODE" != eval ] && { echo "$ARM is a sweep trial: mode eval only"; exit 1; }
# 5 epochs of 1e4 events per process at batch 16384, from the recipe in use (1397 pools: 4264 steps; the twin's 1246: 3803)
ITERS=${ITERS_FIXED:-$(python -c "import math, sys, yaml; print(math.ceil(len(yaml.safe_load(open(sys.argv[1]))['processes']) * 1e4 / 16384 * 5))" "$TRAIN")}
EXTRA=(training.validate_frac=0.02 training.iterations=$ITERS ++data.memmap=false ++data.train_subsample=10000
       ++data.eval_subsample=200 evaluation.train_subsample=2000 data.processes_file="$TRAIN")
AXES=(H1 H2 H2p5 H3 H5 H6 H7E H7c "${CROSS[@]}"); [ "$ARM" = dimensionless_twin ] && AXES+=(H3p H4)
# SHORT_MEMMAP=true (catalog_coverage step 43, the loading-path control): the short arm exactly as above (1e4 events
# per process, 4264 steps) but loaded on the memmap path (data_mmap.py), its own run dir <arm>_memmap; against the
# in-memory short arm of the same seed it separates the loading path from the data size of the 1x width cells
if [ -n "$SHORT_MEMMAP" ]; then
    case "$ARM" in v4_het_default25|v4_het_default25_seed2) ;; *) echo "SHORT_MEMMAP only on v4_het_default25[_seed2]"; exit 1 ;; esac
    EXTRA=("${EXTRA[@]/#++data.memmap=false/++data.memmap=true}")
    OUT="$PROJECT_DIR/runs/catalog_${CAT}_short/${ARM}_memmap"; PRED="$SCRATCH/zz_${CAT}_short_${ARM}_memmap"
fi
# SHORT_RERUN=true: the same arm in memory, unchanged, in its own run dir <arm>_rerun (the same-commit, same-GPU twin of
# SHORT_MEMMAP and the measure of the same-seed rerun spread against the original arm)
if [ -n "$SHORT_RERUN" ]; then
    [ -n "$SHORT_MEMMAP" ] && { echo "SHORT_RERUN and SHORT_MEMMAP are exclusive"; exit 1; }
    case "$ARM" in v4_het_default25|v4_het_default25_seed2) ;; *) echo "SHORT_RERUN only on v4_het_default25[_seed2]"; exit 1 ;; esac
    OUT="$PROJECT_DIR/runs/catalog_${CAT}_short/${ARM}_rerun"; PRED="$SCRATCH/zz_${CAT}_short_${ARM}_rerun"
fi
# SHORT_TAG=<tag> (warm_start steps 13-14: the optimizer-state and shrinkperturb reruns, their first sigma stages
# re-applied the start-only keys (b91cf7c6); catalog_coverage step 62, the beam ablation; step 61, the same-commit rerun of the step-56 sign-head arm;
# warm_start step 6, D303: the default-restart k=533 warm start rerun beside the moment-fill arm): the het share arms (control, default25 and its
# eeonly/pponly beam arms) unchanged, in their own run dir <arm>_tag<tag>; the fixed "_tag" marker is in no arm name nor
# in the SHORT_MEMMAP/SHORT_RERUN dirs, so a tag can never resolve to another run's dir
if [ -n "$SHORT_TAG" ]; then
    [ -n "$SHORT_MEMMAP$SHORT_RERUN$LONG_HEADS$LONG_FACTOR$LONG_LR" ] && { echo "SHORT_TAG excludes SHORT_MEMMAP, SHORT_RERUN and LONG_*"; exit 1; }
    case "$SHORT_TAG" in *[!a-z0-9]*|"") echo "SHORT_TAG: lower-case letters and digits only"; exit 1 ;; esac
    case "$ARM" in v4_het_control_signhead|v4_het_control_signhead_seed2|v4_het_control_signhead_seed3|v4_het_control_signhead_seed4|v4_het_control|v4_het_control_seed2|v4_het_default25|v4_het_default25_seed2|v4_het_default25_eeonly|v4_het_default25_eeonly_seed2|v4_het_default25_pponly|v4_het_default25_pponly_seed2|v4_het_warm25_k533|v4_het_warm25_k533_seed2|v4_het_wsx_shrinkperturb|v4_het_ws_step3198_continue_optstate|v4_het_ws_step3198_continue_optstate_seed2) ;;
        *) echo "SHORT_TAG only on the het control, its sign-head arm, the default25 share arms, the k=533 warm start step 14's shrinkperturb and step 13's optimizer-state arms (reruns after b91cf7c6)"; exit 1 ;; esac
    OUT="$PROJECT_DIR/runs/catalog_${CAT}_short/${ARM}_tag${SHORT_TAG}"; PRED="$SCRATCH/zz_${CAT}_short_${ARM}_tag${SHORT_TAG}"
fi
# the long runs (catalog_coverage step 16, D219, D235) on a het share arm: LONG_HEADS=<num_heads> (muP width) and
# LONG_FACTOR=<1|4|16> (length: 4264 x factor steps; only the steps move: every cell trains on the whole train pool,
# 1e5 events per tree process, 5e4 one-loop, and validates on 200 per process like the short arms, Joaquin D236), LONG_LR=<lr> (the 4x lr DyHPO's best, the law's scaling at 16x; 1x keeps the
# Muon search best). Its own run dir runs/catalog_v4_long/<arm>_w<heads>_x<factor>; the AXES the short arm's plus HD4
# and HD5 (the default-sampled held-out pools); the H2 multiplicity gap is read from its H2 predictions
if [ -n "$LONG_HEADS$LONG_FACTOR$LONG_LR" ]; then
    case "$ARM" in v4_het_default25|v4_het_default25_seed2) ;; *) echo "LONG_* only on v4_het_default25[_seed2]"; exit 1 ;; esac
    LH=${LONG_HEADS:-8}; LF=${LONG_FACTOR:-1}
    case "$LF" in 1|2|4|8|16) ;; *) echo "LONG_FACTOR must be 1, 2, 4, 8 or 16"; exit 1 ;; esac
    ITERS=$((4264 * LF)); ITERS_FIXED=$ITERS
    EXTRA=(training.validate_frac=0.02 training.iterations=$ITERS ++data.memmap=${LONG_MEMMAP:-false} ++data.train_subsample=null
           ++data.eval_subsample=200 evaluation.train_subsample=2000 data.processes_file="$TRAIN")
    NORM+=(model.net.num_heads=$LH model.net.checkpoint_blocks=${LONG_CKPT:-false}); [ -n "$LONG_LR" ] && NORM=("${NORM[@]/#++training.lr=*/++training.lr=$LONG_LR}")
    OUT="$PROJECT_DIR/runs/catalog_v4_long/${ARM}_w${LH}_x${LF}"; PRED="$SCRATCH/zz_v4_long_${ARM}_w${LH}_x${LF}"
    # LONG_HP=1262 (catalog_coverage step 64, D292/D293: the width x length map at >= 1 epoch): every cell at the long
    # sweeps' best point, trial_1262 of cov_v4_long_hpo8_cc_17056 and _68224 (best of both; its config.yaml there:
    # muon_weight_decay 0.04733132, regularization_lambda 9.114591e-08, cosanneal_warmup_frac 0.1800024,
    # cosanneal_eta_min 1.376875e-08, ema false). Its lr at the cell's steps follows lr ~ steps^-0.55 through its
    # 7.82114e-3 at 17056. The exponent is NOT measured here: both sweeps' lr windows were centred by
    # tools/lr_surface_center.py with the fixed slope -0.55 (prin:invU, HPO rule 2; centres 2.633e-3 at 17056 and
    # 1.228e-3 at 68224), and trial_1262 sits at the same normalized window position in both, so its two lrs are
    # 4^0.55 apart by construction. The lr is censored at the window top (log position 0.9955 in both, best at the last
    # validation): not converged, so every cell's lr is a lower bound on the optimum, not a tuned value. 1x refused
    # (under one epoch, the point being redone). Own run dir _hp1262
    if [ -n "$LONG_HP" ]; then
        [ "$LONG_HP" = 1262 ] || { echo "LONG_HP: only 1262"; exit 1; }
        [ -z "$LONG_LR$GROW_K" ] || { echo "LONG_HP excludes LONG_LR and GROW_K"; exit 1; }
        [ "$LF" != 1 ] || { echo "LONG_HP: LONG_FACTOR 1 is 0.64 epoch of the whole set; use 2, 4, 8 or 16"; exit 1; }
        HLR=$(python -c "import sys; t = int(sys.argv[1]); print(f'{7.82114e-3 * (t / 17056) ** -0.55:.7g}')" "$ITERS")
        NORM=("${NORM[@]/#++training.lr=*/++training.lr=$HLR}")
        NORM=("${NORM[@]/#++training.muon_weight_decay=*/++training.muon_weight_decay=0.04733132}")
        NORM+=(++training.regularization_lambda=9.114591e-08 ++training.cosanneal_warmup_frac=0.1800024
               ++training.cosanneal_eta_min=1.376875e-08 ema=false)
        OUT="${OUT}_hp1262"; PRED="${PRED}_hp1262"
        echo "LONG_HP 1262: steps $ITERS lr $HLR"
    fi
    # LONG_OPT=adamw (plan optimizations_recap step 3, D364 "extend the plots that compare the optimizers"): the same
    # cell with AdamW (MuAdamW on every parameter) in place of MuonAdamW, every other setting and the lr unchanged
    # (MuonAdamW scales Muon's update to AdamW's RMS, so one lr number serves both); own run dir _adamw
    if [ -n "$LONG_OPT" ]; then
        [ "$LONG_OPT" = adamw ] && [ -z "$GROW_K$PIDQN" ] || { echo "LONG_OPT: only adamw, not with GROW_K or PIDQN"; exit 1; }
        NORM=("${NORM[@]/#training.optimizer=*/training.optimizer=AdamW}")
        OUT="${OUT}_adamw"; PRED="${PRED}_adamw"
        echo "LONG_OPT adamw: ${NORM[*]}"
    fi
    AXES+=(HD4 HD5)
    # width growth (plan warm_start step 4, D285): GROW_K=<533|1066|2132> with LONG_HEADS=16 starts from the 1x cell at
    # half the width and the same seed (its final model, after its sigma stage), grown function-preservingly
    # (fine_tune.grow_width, models/grow_width.py), and retrains GROW_K steps on the cell's own setup, the schedule
    # restarted (lr_scale 1, layer_decay 1, fresh optimizer); its own run dir <arm>_w<heads>_grow_k<K>
    if [ -n "$GROW_K" ]; then
        case "$GROW_K" in 533|1066|2132) ;; *) echo "GROW_K must be 533, 1066 or 2132"; exit 1 ;; esac
        [ "$LF" = 1 ] && [ -z "$LONG_LR" ] && [ $((LH % 2)) = 0 ] || { echo "GROW_K: 1x cells at an even LONG_HEADS only"; exit 1; }
        GP="$PROJECT_DIR/runs/catalog_v4_long/${ARM}_w$((LH / 2))_x1"; GPT="$GP/models/model_run0_best.pt.gz"
        [ -e "$GPT" ] || GPT="${GPT%.gz}"
        [ -e "$GPT" ] && [ -e "$GP/sigma_stage" ] || { echo "GROW_K: no finished parent (model after its sigma stage) in $GP"; exit 1; }
        ITERS=$GROW_K; ITERS_FIXED=$ITERS
        EXTRA=("${EXTRA[@]/#training.iterations=*/training.iterations=$ITERS}")
        NORM+=(++fine_tune.pretrained_path="$GPT" ++fine_tune.grow_width=true ++fine_tune.lr_scale=1.0 ++fine_tune.layer_decay=1.0
               ++fine_tune.target_stats=parent ++fine_tune.offshell_stats=parent)
        OUT="$PROJECT_DIR/runs/catalog_v4_long/${ARM}_w${LH}_grow_k${GROW_K}"; PRED="$SCRATCH/zz_v4_long_${ARM}_w${LH}_grow_k${GROW_K}"
        # GROW_HP=1333 (plan warm_start step 6): the growth retrained at the MSE-of-the-mean sweep's best trial (WS_M_HP,
        # its lr_scale and layer_decay) instead of the untuned restart; own run dir _hp1333
        # GROW_SWEEP=<sweep> GROW_HP=<trial index> (plan warm_start step 11): the growth retrained at that trial's
        # searched HPs, read from the trial's own saved config (runs/<sweep>/trial_<idx>/config.yaml) for the keys of
        # the sweep config's search_space; every other setting stays the default growth's; own run dir _<sweep>_hp<idx>
        if [ -n "$GROW_SWEEP" ]; then
            [ "$GROW_K" = 533 ] && [[ "$GROW_HP" =~ ^[0-9]+$ ]] || { echo "GROW_SWEEP: GROW_HP=<trial index>, at GROW_K=533"; exit 1; }
            GTC="$PROJECT_DIR/runs/$GROW_SWEEP/trial_$(printf %04d "$GROW_HP")/config.yaml"
            GHP=$(python tools/sweep_trial_hps.py "$GROW_SWEEP" "$GTC") || { echo "GROW_SWEEP: $GHP"; exit 1; }
            read -ra GHPA <<< "$GHP"
            for kv in "${GHPA[@]}"; do      # drop any override of a searched key, then add the trial's value
                k="${kv%%=*}"; NORM=("${NORM[@]/#$k=*/}"); NORM=("${NORM[@]/#${k#++}=*/}")
            done
            NORM=($(printf '%s\n' "${NORM[@]}" | grep -v '^$') "${GHPA[@]}")
            OUT="${OUT}_${GROW_SWEEP}_hp${GROW_HP}"; PRED="${PRED}_${GROW_SWEEP}_hp${GROW_HP}"
            echo "GROW_SWEEP $GROW_SWEEP trial $GROW_HP: ${GHPA[*]}"
        elif [ -n "$GROW_HP" ]; then
            [ "$GROW_HP" = 1333 ] && [ "$GROW_K" = 533 ] || { echo "GROW_HP: only 1333, at GROW_K=533"; exit 1; }
            NORM=("${NORM[@]/#++fine_tune.lr_scale=*/++fine_tune.lr_scale=$WS_M_LR_SCALE}")
            NORM=("${NORM[@]/#++fine_tune.layer_decay=*/++fine_tune.layer_decay=$WS_M_LD}")
            NORM=("${NORM[@]/#++training.muon_weight_decay=*/}")
            NORM=($(printf '%s\n' "${NORM[@]}" | grep -v '^$') "${WS_M_HP[@]}")
            OUT="${OUT}_hp1333"; PRED="${PRED}_hp1333"
        fi
        echo "GROW parent=$GPT heads $((LH / 2)) -> $LH steps=$GROW_K${GROW_HP:+ hp $GROW_HP}"
    fi
fi
# PIDQN=<pid|qn> (plan optimizations_recap, D364: "I'd like to see the claim that pIDs and quantum numbers behave the
# same be tested again on our latest setup"): a 1x width-8 cell (LONG_HEADS=8 LONG_FACTOR=1) with the particles encoded
# as a one-hot PDG token (pid: data.use_PIDs=true) or as their quantum numbers (qn: the default, unchanged), both in
# their own run dir <cell>_pidqn_<pid|qn> at one commit, so qn is the same-commit control. Under use_PIDs the
# dimensionless inputs keep the momenta and off-shellness per sqrt(s_hat) (no mass column exists) and the
# arXiv:2606.23791 diagram encoder stays on; a held-out probe with a particle the pretraining never saw has no one-hot
# input and is refused by its read (a ZERO_SHOT error line), listed, not scored
if [ -n "$PIDQN" ]; then
    [ "${LH:-}" = 8 ] && [ "${LF:-}" = 1 ] && [ -z "$LONG_LR$LONG_HP$GROW_K" ] || { echo "PIDQN: the 1x width-8 cell only (LONG_HEADS=8 LONG_FACTOR=1)"; exit 1; }
    case "$PIDQN" in pid) NORM+=(++data.use_PIDs=true) ;; qn) ;; *) echo "PIDQN must be pid or qn"; exit 1 ;; esac
    OUT="${OUT}_pidqn_${PIDQN}"; PRED="${PRED}_pidqn_${PIDQN}"
fi
# PRE_ARM=<name> PRE_KEYS="<key=value ...>" (preproc_settle, D624-D626): a 1x width-8 cell (LONG_HEADS=8 LONG_FACTOR=1)
# trained with every q qbar g class held out (recipes/catalog_v4_default25_heldoutqqg_train.yaml, made by
# analysis/preproc_settle/launch.py), in memory, under the sign head (sign + magnitude for the signed one-loop pools;
# data_mmap.py refuses the sign head), with the arm's target keys PRE_KEYS and PRE_SEED (default 43); run dir <cell>_pre_<name>
if [ -n "$PRE_ARM" ]; then
    [ "${LH:-}" = 8 ] && [ "${LF:-}" = 1 ] && [ -z "$LONG_LR$LONG_HP$GROW_K$PIDQN$LONG_MEMMAP" ] || { echo "PRE_ARM: the 1x width-8 in-memory cell only"; exit 1; }
    case "$PRE_ARM" in *[!a-z0-9_]*) echo "PRE_ARM: lower-case letters, digits, _"; exit 1 ;; esac
    TRAIN="$PROJECT_DIR/recipes/catalog_v4_default25_heldoutqqg_train.yaml"; [ -e "$TRAIN" ] || { echo "no $TRAIN"; exit 1; }
    EXTRA=("${EXTRA[@]/#data.processes_file=*/data.processes_file=$TRAIN}")
    COMMON=("${COMMON[@]/#++training.sign_head=false/++training.sign_head=true}")
    read -ra PK <<< "${PRE_KEYS:-}"
    NORM=("${NORM[@]}" "${PK[@]}" seed=${PRE_SEED:-43})
    OUT="${OUT}_pre_${PRE_ARM}"; PRED="${PRED}_pre_${PRE_ARM}"
    # PRE_SMOKE=1 (D395): the same whole cell (every pool loaded, so sacct MaxRSS is the batch's host memory) for 50
    # steps, then its sigma stage and every zero-shot read, in its own run dir <...>_smoke
    if [ -n "$PRE_SMOKE" ]; then
        EXTRA=("${EXTRA[@]/#training.iterations=*/training.iterations=50}"); ITERS_FIXED=50
        OUT="${OUT}_smoke"; PRED="${PRED}_smoke"
    fi
fi
[ -n "$SIGMA_FROM" ] && AXES+=(HD4 HD5)
# mode eval may read a subset of the axes again (V3_AXES="H3p"), the trained model reused
[ "$MODE" = eval ] && [ -n "$V3_AXES" ] && read -ra AXES <<< "$V3_AXES"
# the time limit must hold the training AND every zero-shot read (tools/short_wall.py; the step-11 and step-14 arms of
# catalog_coverage were cut by TIMEOUT in their PP4/EE4 reads at a 2.5 h limit that counted training only): checked
# before any GPU time is spent; submit with --hdr=--time=<its slurm_time>
if [ -n "$TRAIN_ONLY" ]; then
    echo "V3_WALL training only ($ITERS_FIXED steps, no reads): 1.01 s/step + 15 min start-up (tools/short_wall.py rates)"
elif [ -n "$SLURM_JOB_ID" ] && [ "$MODE" != smoke ] && [ "$MODE" != probe ] && [ "$MODE" != prebuild ] && [ -z "$EVAL_SMOKE" ]; then
    LIM=$(squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null)
    WALL=$(python tools/short_wall.py --train "$TRAIN" --cat "$CAT" --axes "${AXES[@]}" \
           $([ "$MODE" = eval ] && echo --eval) ${SIGMA_FROM:+--eval-stage} ${ITERS_FIXED:+--iters $ITERS_FIXED} ${HET:+--het} ${LH:+--width "$LH"} ${LIM:+--limit "$LIM"}) \
        || { case "$WALL" in *'"ok": false'*) echo "V3_WALL_SHORT $WALL" ;; *) echo "V3_WALL_ERROR tools/short_wall.py failed: $WALL" ;; esac; exit 1; }
    echo "V3_WALL $WALL"
fi
# every process of the arm's whole training recipe needs its diagram sidecar (the parent's diagram encoder refuses a
# missing one, the off-shellness silently skips it); checked here before any training, in every mode, so a smoke on
# its 19-pool subset fails on what the full run would (baseline_more_signed's full run died on 95 missing sidecars
# after a passing smoke). Build missing ones with scripts/job_catalog_v3_prep.sh <recipe>.
if [ "$MODE" != eval ]; then
    python - "$TRAIN" <<'PY' || exit 1
import os, sys, yaml
names = sorted({p.get("base", p["name"]) for p in yaml.safe_load(open(sys.argv[1]))["processes"]})
miss = [n for n in names if not os.path.exists(f"data/diagrams/{n}.diagrams.json")]
print(f"V3_SIDECARS {len(names) - len(miss)}/{len(names)} present for {os.path.basename(sys.argv[1])}")
if miss:
    sys.exit(f"V3_SIDECARS missing {len(miss)}: {miss}; run scripts/job_catalog_v3_prep.sh {sys.argv[1]}")
PY
fi
if [ "$MODE" = smoke ]; then
    OUT="$SCRATCH/zz_v3_smoke_${ARM}_$SLURM_JOB_ID"; PRED="$OUT/preds"
    SUB="$OUT.recipe.yaml"
    python - "$TRAIN" "$SUB" <<'PY'
import random, sys, yaml
r = yaml.safe_load(open(sys.argv[1])); ps = r["processes"]
loops = [p for p in ps if p["name"].endswith(("_nlo", "_loop"))]
# the sign-changing one-loop pools first (any role with a negative value), so the sign loss is exercised
import json
au = json.load(open("analysis/catalog_v3/pool_audit.json"))["pools"]
au.update(json.load(open("analysis/catalog_v3/pool_audit_signext.json"))["pools"])   # the sign extension's pools
neg = lambda n: any(v.get("negative", 0) > 0 for v in au.get(n, {}).values() if isinstance(v, dict))
loops = sorted(loops, key=lambda p: not neg(p["name"]))
random.Random(0).shuffle(ps); r["processes"] = ps[:16] + loops[:3]
yaml.safe_dump(r, open(sys.argv[2], "w"))
PY
    EXTRA=(training.iterations=40 training.validate_frac=0.5 evaluate=false data.processes_file="$SUB"
           ++data.memmap=false ++data.train_subsample=2000 ++data.eval_subsample=200)
    AXES=(H1 H5 "${CROSS[@]}")
fi
# mode probe (catalog_coverage step 16, the long runs' cost): PROBE_HEADS=<num_heads> runs 200 steps at the 16x
# cell's data (every train event of the pool, train_subsample null; eval_subsample 200 as the short arms), no
# evaluation, no sigma stage, then stops: the log gives the load time (job start to the first iteration), s/iter
# (avg and LLOCA_PROFILE_STEP's data/step split), the GPU peak and, from /usr/bin/time, the host peak memory.
# Its run dir is a zz_probe_ scratch dir of this job. The GPU model is printed (submit with --partition to choose it).
# PROBE_CKPT=true (and LONG_CKPT=true for the long cells) gradient-checkpoints the transformer blocks
# (model.net.checkpoint_blocks: one extra forward per step, the activations not kept), for widths 16/32 on a V100.
# PROBE_MEMMAP=true loads on the memmap path (data_mmap.py; the cache under $SCRATCH/amp_mmap_cache, built on a miss).
# The diagram encoder is off for every arm trained from scratch (D709, Joaquin 2026-12-01: "We shouldn't use the diagram
# encoder anyway for this, ... it should be disabled by default"); SRC (hp58) turns it on, so it is turned off here. An
# arm warm-started from an encoder-trained parent (WS_PARENT, the grown-width GPT) keeps its parent's architecture.
ENC=(++model.use_diagrams=false); { [ -n "$WS_PARENT" ] || [ -n "${GPT:-}" ]; } && ENC=()
# mode prebuild (CPU, through scripts/job_catalog_v3_short_prebuild.sh): builds the memmap cache (data_mmap.py) of an
# arm that loads on the memmap path (LONG_MEMMAP=true, SHORT_MEMMAP) with the arm's own overrides, so its key is the
# GPU run's, and the momentum scale of the arm's seed; exits before the model (a GPU run without its cache refuses)
if [ "$MODE" = prebuild ]; then
    case " ${EXTRA[*]} " in *" ++data.memmap=true "*) ;; *) echo "mode prebuild: $ARM does not load on the memmap path"; exit 1 ;; esac
    OUT="${SCRATCH:?SCRATCH unset}/zz_prebuild_${ARM}_${SLURM_JOB_ID:-$$}"
    PYTHONPATH=. python run.py --config-path "$PROJECT_DIR/$SRC" --config-name config run_dir="$OUT" run_name=null \
        warm_start_idx=null base_dir="$PROJECT_DIR" training.is_dyhpo_run=false training.increment_steps=null \
        training.result_path="$OUT/result.json" plot=true "${COMMON[@]}" "${ENC[@]}" "${NORM[@]}" "${EXTRA[@]}" \
        ++data.memmap_prebuild=true training.num_workers=0
    RC=$?; rm -rf "$OUT"
    echo "RUN_SUMMARY catalog_short prebuild $ARM rc=$RC"; exit "$RC"
fi
if [ "$MODE" = probe ]; then
    H="${PROBE_HEADS:?PROBE_HEADS=<num_heads> for mode probe}"
    OUT="$SCRATCH/zz_probe_long_w${H}_${SLURM_JOB_ID:-$$}"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sed 's/^/PROBE_GPU /'
    echo "PROBE_START $(date +%s) heads=$H"
    TIMEV=(); [ -x /usr/bin/time ] && TIMEV=(/usr/bin/time -v)
    LLOCA_PROFILE_STEP=1 "${TIMEV[@]}" python run.py --config-path "$PROJECT_DIR/$SRC" --config-name config run_dir="$OUT" \
        run_name=null warm_start_idx=null base_dir="$PROJECT_DIR" training.is_dyhpo_run=false training.increment_steps=null \
        training.result_path="$OUT/result.json" plot=true "${COMMON[@]}" "${ENC[@]}" "${NORM[@]}" \
        training.iterations=200 training.validate_frac=0.5 evaluate=false data.processes_file="$TRAIN" \
        ++data.memmap=${PROBE_MEMMAP:-false} ++data.train_subsample=null ++data.eval_subsample=200 evaluation.train_subsample=2000 \
        ++training.heterosc_sigma_stage_steps=0 model.net.num_heads="$H" model.net.checkpoint_blocks=${PROBE_CKPT:-false} 2>&1 | tee "$OUT.log"
    RC=${PIPESTATUS[0]}
    echo "PROBE_END $(date +%s) rc=$RC"
    grep -E "Maximum resident set size|Elapsed \(wall" "$OUT.log" | sed 's/^/PROBE_HOST /'
    echo "RUN_SUMMARY catalog_short probe heads=$H memmap=${PROBE_MEMMAP:-false} rc=$RC"
    exit "$RC"
fi
if [ "$MODE" != eval ]; then
    # a het arm is finished only with its sigma stage's checkpoint (run.py writes it after the main run's)
    DONE="$OUT"; [ -n "$HET" ] && DONE="$OUT/sigma_stage"
    if [ ! -e "$DONE/models/model_run0_best.pt" ] && [ ! -e "$DONE/models/model_run0_best.pt.gz" ]; then
        test -e "$OUT" && mv "$OUT" "$OUT.partial_$SLURM_JOB_ID"
        python run.py --config-path "$PROJECT_DIR/$SRC" --config-name config run_dir="$OUT" run_name=null warm_start_idx=null \
            base_dir="$PROJECT_DIR" training.is_dyhpo_run=false training.increment_steps=null \
            training.result_path="$OUT/result.json" plot=true "${COMMON[@]}" "${ENC[@]}" "${NORM[@]}" "${EXTRA[@]}" || exit 1
    fi
fi
if [ -n "$TRAIN_ONLY" ]; then
    # the checkpoints the arm saves: v4_het_control_ckpt steps 2132/3198, the WSD parent step 3731 (TRAIN_SAVES)
    for st in ${TRAIN_SAVES-2132 3198}; do
        ls "$OUT"/models/model_run0_step$st.pt* || { echo "$ARM: a saved model is missing in $OUT/models"; exit 1; }
    done
    ls "$OUT"/models/model_run0_best.pt* || { echo "$ARM: a saved model is missing in $OUT/models"; exit 1; }
    [[ "$ARM" = v4_het_noise_scale || "$ARM" = v4_het_update_* ]] && { ls "$OUT"/noise_scale.json || { echo "$ARM: no noise_scale.json in $OUT"; exit 1; }; }
    echo "V3_SHORT_DONE $ARM (training only)"; exit 0
fi
# v4_het_long_best: the trial's sigma-only stage, in a dir of its own, once. As run.py runs it after a training run:
# one process loads the trial's data with the trial's own config (so the memmap cache key is the trial's and the cache
# its sweep built is opened, not a second ~20 GB copy built: a stage loading by itself would freeze the parent's stats
# into the key), the loaded data are handed to the stage (_reuse_data_from), and the job stops unless the statistics
# and tokenizer it computed equal the trial's (the checkpoint was trained on those). The stage evaluates (the 1x
# cells' stages did; the sweep's trials ran with evaluate false) and plots.
if [ -n "$SIGMA_FROM" ] && ! ls "$OUT"/sigma_stage/models/model_run0_best.pt* >/dev/null 2>&1; then
    ls "$PROJECT_DIR/$SIGMA_FROM"/models/model_run0_best.pt* >/dev/null 2>&1 || { echo "no best checkpoint in $SIGMA_FROM"; exit 1; }
    test -e "$OUT" && mv "$OUT" "$OUT.partial_$SLURM_JOB_ID"
    echo "LONG_BEST $LB -> $OUT: data load at the trial's config, then the sigma-only stage"
    python - "$PROJECT_DIR/$SIGMA_FROM" "$OUT" <<'PY' || exit 1
import json, os, shutil, sys
import torch
from omegaconf import OmegaConf, open_dict
import run
from experiment import AmplitudeExperiment
src, out = sys.argv[1], sys.argv[2]
cfg = OmegaConf.load(os.path.join(src, "config.yaml"))
assert str(cfg.training.loss) == "HETEROSC", cfg.training.loss
with open_dict(cfg):
    cfg.run_dir, cfg.run_name, cfg.warm_start_idx = out, None, None
    cfg.training.heterosc_sigma_stage_steps = 250          # off in the sweep's trials; the arms' 250 (D70)
    cfg.training.is_dyhpo_run = False                      # the stage is no trial: nothing reported to the sweep
    cfg.training.increment_steps = None
    cfg.training.result_path = None
    cfg.evaluate = True
    cfg.plot = True
torch.set_default_dtype(torch.float32)
exp = AmplitudeExperiment(cfg)
exp._init()
exp.init_physics()
exp._save_config("config.yaml")     # as full_run after init_physics: the stage's warm start reads the parent's loss here
exp.init_geometric_algebra()
before = dict(exp.__dict__)
exp.init_data()
exp._data_keys = [k for k, v in exp.__dict__.items() if k not in before or before[k] is not v]
exp._data_keys += [k for k in ("_proc_npart", "mom_mean", "mom_std") if hasattr(exp, k) and k not in exp._data_keys]
def same(a, b):          # equal up to float rounding (relative 1e-9)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= 1e-9 * max(abs(a), abs(b), 1e-300)
    return a == b
for f in ("data_stats.json", "particle_tokenizer.json"):
    if not same(json.load(open(os.path.join(src, f))), json.load(open(os.path.join(out, f)))):
        sys.exit(f"LONG_BEST {f} of the reload differs from the trial's: not reading")
print("LONG_BEST data_stats.json and particle_tokenizer.json equal the trial's", flush=True)
os.makedirs(os.path.join(out, "models"), exist_ok=True)
for f in os.listdir(os.path.join(src, "models")):
    if f.startswith("model_run0_best.pt"):
        shutil.copyfile(os.path.join(src, "models", f), os.path.join(out, "models", f))
for f in ("context_names.json",):  # read by the stage when model.context_dim is on (not on in these sweeps)
    if os.path.exists(os.path.join(src, f)) and not os.path.exists(os.path.join(out, f)):
        shutil.copyfile(os.path.join(src, f), os.path.join(out, f))
stage = run.sigma_stage_cfg(exp.cfg)
exp.model = exp.optimizer = exp.scheduler = exp.ema = None
nxt = AmplitudeExperiment(stage)
nxt._reuse_data_from = exp
nxt()
run.promote_final_model(out, stage.run_dir)
PY
fi
ls "$OUT"/models/model_run0_best.pt* >/dev/null 2>&1 || { echo "no best checkpoint in $OUT"; exit 1; }
# the parent the reads score: a het arm's sigma stage (its calibrated sigma; mu frozen, the main run's)
READ_PARENT="$OUT"; [ -n "$HET" ] && READ_PARENT="$OUT/sigma_stage"
ls "$READ_PARENT"/models/model_run0_best.pt* >/dev/null 2>&1 || { echo "no best checkpoint in $READ_PARENT"; exit 1; }
# the held-out recipes this job reads: a folder of its own, made fresh (plain mkdir refuses an existing one). The folder
# was once one per axis shared by every job of both catalogs and never emptied, so catalog_v3 runs read catalog_v4's
# probes and the reverse (baseline_more_signed_muon: 62 on H1, 28 on H5); jobs rewriting it while another read it
# could also lose a read
R="$SCRATCH/zz_${CAT}_heldout_recipes_${ARM}_${SLURM_JOB_ID:-$$}"
mkdir "$R" || { echo "V3_RECIPES $R exists: refusing to read from a folder this job did not make"; exit 1; }
for A in "${AXES[@]}"; do
    # TR is the catalog's training recipe only (what tools/collect_run.py counts it against): an arm trained on another
    # recipe (the sign extension, the pp-mixed set) is refused, not read on a set the collector would not match
    if [ "$A" = TR ] && [ "$TRAIN" != "$PROJECT_DIR/recipes/catalog_${CAT}_train.yaml" ]; then
        echo "V3_RECIPE_CHECK FAIL TR: $ARM trains on $TRAIN, not recipes/catalog_${CAT}_train.yaml"; exit 1; fi
    AR=$(axis_recipe "$A")   # one recipe per process, keeping the axis file's top-level keys (sampling: mixture)
    # EE4: an entry excluded by decision (tools/pool_physics.DROPPED: ee4_epem_cgsxwm, its 3 TeV block dropped by D193;
    # a stale test pool of it is on disk) and any entry without its test pool are left out and listed
    if [ "$A" = EE4 ]; then
        python - "$AR" "$R/EE4_present.yaml" <<'PY' || exit 1
import glob, os, sys, yaml
sys.path.insert(0, os.path.join(os.environ["PROJECT_DIR"], "tools"))
from pool_physics import DROPPED
r = yaml.safe_load(open(sys.argv[1]))
have = lambda n: glob.glob(os.path.join(os.environ["DATA_DIR"], f"{n}_*_test_*amplitudes.npy"))
cand = [p for p in r["processes"] if p["name"] not in DROPPED]
keep = [p for p in cand if have(p["name"])]
print(f"V3_AXIS_PARTIAL EE4: {len(keep)} of {len(r['processes'])} read, excluded by decision: "
      f"{ {p['name']: DROPPED[p['name']] for p in r['processes'] if p['name'] in DROPPED} }, without a test pool: "
      f"{sorted(p['name'] for p in cand if not have(p['name']))}")
yaml.safe_dump({**{k: v for k, v in r.items() if k != "processes"}, "processes": keep}, open(sys.argv[2], "w"))
PY
        AR="$R/EE4_present.yaml"
    fi
    # dan_c_best (D646): the probes with an external b are out of the comparison (Daniel's b is massive, ours massless)
    if [ -n "$XDAN$NOB" ]; then
        python - "$AR" "$R/${A}_nob.yaml" "$A" <<'PY' || exit 1
import sys, yaml
import mg5_pipeline_final as mg
r = yaml.safe_load(open(sys.argv[1]))
cfg = lambda p: mg.PROCESSES.get(p["name"]) or mg.PROCESSES[p["base"]]   # an unknown probe raises, never passes
hasb = [p["name"] for p in r["processes"] if any(abs(int(x)) == 5 for x in cfg(p)["pdg_ids"])]
keep = [p for p in r["processes"] if p["name"] not in hasb]
print(f"V3_AXIS_NOB {sys.argv[3]}: {len(keep)} of {len(r['processes'])} read, with an external b (D646): {sorted(hasb)}")
yaml.safe_dump({**{k: v for k, v in r.items() if k != "processes"}, "processes": keep}, open(sys.argv[2], "w"))
PY
        AR="$R/${A}_nob.yaml"
    fi
    mkdir "$R/$A" || exit 1
    # an earlier job's predictions for this arm and axis are moved aside (never deleted): the folder then holds this
    # job's reads only, so a probe this job fails cannot be answered by a stale prediction
    if [ -d "$PRED/$A" ] && [ -n "$(ls -A "$PRED/$A")" ]; then mv "$PRED/$A" "$PRED/$A.prev_${SLURM_JOB_ID:-$$}" || exit 1; fi
    mkdir -p "$PRED/$A"
    python - "$R/$A" "$AR" "$A" <<'PY'
import os, sys, yaml
r = yaml.safe_load(open(sys.argv[2]))
top = {k: v for k, v in r.items() if k != "processes"}
for p in r["processes"]:
    # DAN: Daniel's train pools were deleted (D131); catcase_read (CATCASE_RUN): the axes' train pools are not on every
    # site. The probe's own statistics then come from its val pool: a representation of the truth only, inverted
    # exactly (tools/zero_shot_parent.py), so the score in log|M|^2 does not depend on it
    if sys.argv[3] == "DAN" or os.environ.get("CATCASE_RUN"):
        p = {**p, "n_train": 0}
    yaml.safe_dump({**top, "processes": [p]}, open(f"{sys.argv[1]}/{p['name']}.yaml", "w"))
PY
    # an axis whose pools are not generated yet (H7, stage 4) is skipped and listed, its read left for mode eval
    # the role scored: the test pool on PP4 (the pp-trained arm's training classes selected their checkpoint on
    # their pp13v4 val pools; catalog_coverage's design reads test) and on TR (the arm's own training pools, whose val
    # split selected its checkpoint), val on every other axis (every read so far); tools/collect_run.py AXIS_SPLIT
    # ZS_TEST=1: every axis on its test split (catalog_case step 11's design: 1e4 test events per probe, ZS_EVN)
    SPLIT=val; [ -n "$ZS_TEST" ] && SPLIT=test; { [ "$A" = PP4 ] || [ "$A" = TR ] || [ "$A" = EE4 ] || [ "$A" = HD4 ] || [ "$A" = HD5 ] || [ "$A" = DANID ]; } && SPLIT=test
    miss=$(python -c "
import glob, os, sys, yaml
print(sum(not glob.glob(os.path.join(os.environ['DATA_DIR'], f\"{p['name']}_*_{sys.argv[2]}_*amplitudes.npy\"))
          for p in yaml.safe_load(open(sys.argv[1]))['processes']))" "$AR" "$SPLIT")
    if [ "$miss" != 0 ]; then echo "V3_AXIS_SKIPPED $A: $miss pools not generated"; continue; fi
    P=("$R/$A"/*.yaml)
    # smoke: two probes per axis; on H5 one that changes sign and one that does not, so both scorings are exercised
    if [ "$MODE" = smoke ] || [ -n "$EVAL_SMOKE" ]; then
        P=($(python -c "
import json, os, sys
au = json.load(open('analysis/catalog_v3/pool_audit.json'))['pools']
neg = lambda f: au.get(os.path.basename(f)[:-5], {}).get('val', {}).get('negative', 0) > 0   # catalog_v3's audit
fs = sys.argv[2:]
print(' '.join(([f for f in fs if neg(f)][:1] + [f for f in fs if not neg(f)][:1]) if sys.argv[1] == 'H5' else fs[:2]))" "$A" "${P[@]}"))
    fi
    # every recipe about to be read is one of this axis's recipe and of the run's catalog (its probes' name prefix: the
    # arm's catalog on its own axes, v3_ / v4_ / pp13_ on the cross reads); outside smoke, all of the axis's probes
    python - "$CAT" "$A" "$AR" "$([ -n "$EVAL_SMOKE" ] && echo smoke || echo "$MODE")" "${P[@]}" <<'PY' || exit 1
import os, sys, yaml
cat, axis, ar, mode, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
pfx = {"XV3": "v3_", "XV4": "v4_", "PP": "pp13_", "PP4": ("pp13v4_", "pp13_"), "EE4": "ee4_", "HD4": "hd_", "HD5": "hd_", "DAN": "dc_", "DANID": "v4_", "DTD": "dc_"}.get(axis, f"{cat}_")
names = {p["name"] for p in yaml.safe_load(open(ar))["processes"]}
got = [os.path.basename(f)[:-len(".yaml")] for f in files]
bad = sorted(n for n in got if n not in names or not n.startswith(pfx))
if bad:
    sys.exit(f"V3_RECIPE_CHECK FAIL {axis}: {len(bad)} recipes not in {os.path.basename(ar)} or not {pfx}*: {bad[:10]}")
if mode != "smoke" and set(got) != names:
    sys.exit(f"V3_RECIPE_CHECK FAIL {axis}: {len(names - set(got))} probes of {os.path.basename(ar)} without a recipe")
print(f"V3_RECIPE_CHECK {axis}: {len(got)} recipes, all {pfx}* probes of {os.path.basename(ar)}")
PY
    # every axis on log max(|M|^2, floor) for a sign-changing pool (the one-loop pools of H5, and the twin's tau
    # one-loop pools of H3p); a positive pool's target is log|M|^2 either way
    SM=(--signed-magnitude)
    # DAN: Daniel's pools differ from catalog_v4's physics by design (massive b, his alpha_s rule, coupling kind, MT);
    # that cross-catalog difference is what the read measures, with DANID as its calibration
    [ "$A" = DAN ] && SM+=(--allow-physics-mismatch "DAN: cross-catalog read of arXiv:2606.23791's held-out pools (plan dan_zeroshot_v4)")
    # DTD: the 125 processes both catalogues trained, on Daniel's own test pools (catalog_case step 4's floor)
    [ "$A" = DTD ] && SM+=(--allow-physics-mismatch "DTD: arXiv:2606.23791's pools of processes both catalogues trained (plan catalog_case step 4)")
    [ -n "$XDAN" ] && [ "$A" != DAN ] && [ "$A" != DTD ] && SM+=(--allow-physics-mismatch "$A: a parent pretrained on arXiv:2606.23791's catalogue read on catalog_v4's b-free probes (plan catalog_case step 3, D646)")
    # LAP_PE: a legacy diagram parent's Laplacian PE tables of its training node kind (zero_shot_parent --lap-pe)
    python tools/zero_shot_parent.py --parent "$READ_PARENT" --save-dir "$PRED/$A" --split "$SPLIT" ${ZS_EVN:+--eval-subsample "$ZS_EVN"} ${LAP_PE:+--lap-pe "$LAP_PE"} "${SM[@]}" "${P[@]}" | sed -u "s/^/$A /"
    [ "${PIPESTATUS[0]}" = 0 ] || exit 1
    # H5's sign-changing pools: the sign head's own scoring too (magnitude and wrong-sign share, the signed A/B's metrics)
    # (not on TR: signed_ab_score reads the val split, the checkpoint-selection pool of a training process)
    # (not on a het arm without a sign head: SIGNHEAD marks the one that has it)
    # (not on HD5: its pools have a test split only; zero_shot_parent.py's read above records the sign there)
    if [ "$A" != TR ] && [ "$A" != HD5 ] && { [ -z "$HET" ] || [ -n "$SIGNHEAD" ]; } && grep -qE "name: .*_(nlo|loop)$" "$AR"; then
        # the sign head's scoring on every H5 pool: signed_ab_score.py scores those the run resolves as sign-changing
        # (any role non-positive, its abslog transform) and lists the others as skipped
        python tools/signed_ab_score.py --run "$OUT" --arm head "${P[@]}" | tee "$PRED/${A}_signed.txt"
        [ "${PIPESTATUS[0]}" = 0 ] || exit 1
    fi
done
if [ "$MODE" = smoke ] && [ "$CAT" = v3 ]; then   # the fine-tune path from a catalog_v3 short parent, both fine-tune optimizers
    for O in AdamW MuonAdamW; do
        python tools/catalog_ft.py --parent "$OUT" --optimizer "$O" --out "$OUT/ft" --probes v3_gg_attx --only d2 \
            --steps-cap 20 || exit 1
    done
fi
rm -rf "$R"   # this job's own recipe folder, made above
echo "V3_SHORT_DONE $ARM"
