#!/bin/bash
#SBATCH --job-name=catalog_norm
#SBATCH --cpus-per-task=5
#SBATCH --time=11:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=catalog_norm_%j.out
#SBATCH --error=catalog_norm_%j.out
#
# D83 (the user: "send the A against B"): the catalog pretraining at hp58's configuration and HPs
# (runs/dancat_het_pre/trial_0058; CLAUDE.md A/B step 3) under a normalization that needs no data of a process, then
# the 139 held-out processes read with it (tools/zero_shot_parent.py, per-event predictions in $SCRATCH/zz_catalog_norm_<arm>/):
#   B  one standardization shared by all processes (data.shared_standardization)
#   A  the same after each event's |M|^2 is multiplied by (s0/s_hat)^(4-N)/C_p (data.target_physics_factor; s0 =
#      (17 GeV)^2, the reference fig:norm_factor chose on the training processes)
# 50 validations (D79). smoke: 19 catalog processes, 40 steps, 2 held-out processes (a test of the code path only).
#   site submit ccin2p3 FA scripts/job_catalog_norm.sh --hdr=--mem=40G -- A|B [smoke|eval]
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
ARM="${1:?A, Adim, B, Bgev, Btev, Dless, DlessIn, DlessInVirt, DlessInNoDiag, DlessInOrd, DlessInOrdQ, DlessInOrdQs, DlessInOrdQc, Dpair, Ds0, SgnR0 or SgnHead}"; SMOKE="${2:-}"
case "$ARM" in A|Adim|B|Bgev|Btev|Dless|DlessIn|DlessInVirt|DlessInNoDiag|DlessInOrd|DlessInOrdQ|DlessInOrdQs|DlessInOrdQc|Dpair|Ds0|SgnR0|SgnHead) ;; *) echo "unknown arm $ARM"; exit 1 ;; esac
# the probes the run is scored on: the catalog's 139 held-out (default) or 2to4, the 40 2->4 processes beyond the catalog
# (recipes/gen_catalog_2to4.py, D90), predictions in <PRED>_2to4
SET="${3:-catalog}"
SRC=runs/dancat_het_pre/trial_0058
NORM=(++data.shared_standardization=true ++data.affine_multiplicity_std=false)
[ "$ARM" = A ] && NORM+=(++data.target_physics_factor=true ++data.target_physics_s0=289.0)
# Adim (2026-10-22): the mass-dimension factor (s0/s_hat)^(4-N) alone, no coupling product
[ "$ARM" = Adim ] && NORM+=(++data.target_physics_factor=true ++data.target_physics_s0=289.0 ++data.target_physics_dim_only=true)
# the extrapolation round (the user, 2026-10-22): T = log|M|^2 - (4-N) log(Lambda^2), one shared standardization on top
#   Bgev  Lambda = 1 GeV (B as run); Btev  Lambda = 1 TeV (a pure change of units, 1e6 GeV^2);
#   Dless Lambda^2 = s_hat per event, s0 = 1 (|M|^2 s_hat^(N-4), dimensionless); Ds0 the same with s0 = 289 GeV^2 (Adim)
DIM=(++data.target_physics_factor=true ++data.target_physics_dim_only=true)
[ "$ARM" = Btev ]  && NORM+=("${DIM[@]}" ++data.target_physics_dim_ref=1000000.0 ++data.target_physics_s0=1.0)
[ "$ARM" = Dless ] && NORM+=("${DIM[@]}" ++data.target_physics_s0=1.0)
[ "$ARM" = Ds0 ]   && NORM+=("${DIM[@]}" ++data.target_physics_s0=289.0)
# DlessIn (the user, 2026-10-22, the dimensionless path): Dless's target with dimensionless inputs too
# (data.dimensionless_inputs: momenta per event / sqrt(s_hat), masses as log10(m / sqrt(s_hat)), off-shellness / s_hat);
# in memory, the only path that implements it
# Dpair (2026-10-22): the event's own scale, Lambda^2 = the geometric mean of the pair invariants 2 p_i.p_j, s0 = 1
[ "$ARM" = Dpair ] && NORM+=("${DIM[@]}" ++data.target_physics_dim_ref=pairs ++data.target_physics_s0=1.0)
[ "$ARM" = DlessIn ] && NORM+=("${DIM[@]}" ++data.target_physics_s0=1.0 ++data.dimensionless_inputs=true ++data.memmap=false)
# the diagram comparison (D93, the user 2026-10-23: "compare also what daniel's diagram encoder is able to do by itself"):
# DlessIn's target and inputs, with the arXiv:2606.23791 encoder (hp58's, topology only: DlessIn itself), with its pooling
# weighted per event by each diagram's propagator virtualities (DlessInVirt, model.diagram_encoder_llm4lhc.virtuality_pool,
# "option 1 looks good for now"), and without diagrams (DlessInNoDiag, the floor)
[ "$ARM" = DlessInVirt ] && NORM+=("${DIM[@]}" ++data.target_physics_s0=1.0 ++data.dimensionless_inputs=true ++data.memmap=false
                                   ++model.diagram_encoder_llm4lhc.virtuality_pool=true)
[ "$ARM" = DlessInNoDiag ] && NORM+=("${DIM[@]}" ++data.target_physics_s0=1.0 ++data.dimensionless_inputs=true ++data.memmap=false
                                     ++model.use_diagrams=false)
# DlessInOrd (D93, the coupling-order half of the target): DlessIn with each event's |M|^2 also divided by
# (4 pi alpha_s_event)^q (4 pi alpha)^e, q and e the process's orders (data.target_physics_orders; per-event alpha_s from
# <pool>.alphas.npy, not needed where q = 0)
[ "$ARM" = DlessInOrd ] && NORM+=("${DIM[@]}" ++data.target_physics_s0=1.0 ++data.dimensionless_inputs=true ++data.memmap=false
                                  ++data.target_physics_orders=true)
# DlessInOrdQ (D99, the first candidate through the CPU proxy, analysis/catalog_daniel/norm_targets.py): DlessInOrd with
# each extra particle's own Lorentz-invariant emission scale in place of s_hat (data.target_physics_dim_ref=qperp,
# physics_scales.qperp_logs); inputs, encoder, steps, HPs and seed as DlessInOrd
[ "$ARM" = DlessInOrdQ ] && NORM+=("${DIM[@]}" ++data.target_physics_s0=1.0 ++data.dimensionless_inputs=true ++data.memmap=false
                                   ++data.target_physics_orders=true ++data.target_physics_dim_ref=qperp)
# DlessInOrdQs (D99, 2026-10-24): DlessInOrdQ with the soft minimum over the emission candidates (tau = 0.3,
# data.target_physics_dim_ref=qperp_soft): the per-process shape proxy (shape_learn.py) puts the hard minimum's shape cost
# on the 43 new at 0.0038 against the dimensionless target's 0.0026, the soft one at 0.0027
[ "$ARM" = DlessInOrdQs ] && NORM+=("${DIM[@]}" ++data.target_physics_s0=1.0 ++data.dimensionless_inputs=true ++data.memmap=false
                                    ++data.target_physics_orders=true ++data.target_physics_dim_ref=qperp_soft)
# DlessInOrdQc (D105, the Level item's design (i)): DlessInOrdQ with a per-process context vector c_p (16, the particle
# encoding's width) added to every particle's encoded properties, zeroed with probability 0.5 per event in training so
# c = 0 is the zero-shot model (model.context_dim, wrappers.setup_context); its K-shot fits: scripts/job_kshot_context.sh
[ "$ARM" = DlessInOrdQc ] && NORM+=("${DIM[@]}" ++data.target_physics_s0=1.0 ++data.dimensionless_inputs=true ++data.memmap=false
                                    ++data.target_physics_orders=true ++data.target_physics_dim_ref=qperp
                                    ++model.context_dim=16 ++model.context_dropout=0.5)
# the signed pools' A/B (D99; docs/results.tex, the candidate targets): DlessInOrdQ's target and inputs, with catalog_v3's
# 48 sign-changing one-loop train pools added to the training set (recipes/select_signed_ab.py) and two targets for them:
#   SgnR0    the signed log with r0 three nats below the pool's 0.5% quantile of |x| (data.signedlog_scale_shift=-3)
#   SgnHead  log|x| (floored at its 1% quantile) with a sign head (training.sign_head)
# The sign head is not wired into the heteroscedastic loss (experiment._resolve_amp_preprocessing refuses the pair), so
# both arms train on the MSE, with the arithmetic mean over processes the het loss forces (no sigma stage); everything
# else as DlessInOrdQ short. Inputs first: scripts/job_signed_ab_prep.sh (per-event alpha_s, diagram sidecars).
# Scored by mode eval_signed (tools/signed_ab_score.py: SgnHead first, its floor and level offsets then read by SgnR0)
SGN=(training.loss=MSE ++training.loss_aggregation=mean)
[ "$ARM" = SgnR0 ] && NORM+=("${DIM[@]}" ++data.target_physics_s0=1.0 ++data.dimensionless_inputs=true ++data.memmap=false
                             ++data.target_physics_orders=true ++data.target_physics_dim_ref=qperp "${SGN[@]}"
                             ++data.signedlog_quantile=0.005 ++data.signedlog_scale_shift=-3.0)
[ "$ARM" = SgnHead ] && NORM+=("${DIM[@]}" ++data.target_physics_s0=1.0 ++data.dimensionless_inputs=true ++data.memmap=false
                               ++data.target_physics_orders=true ++data.target_physics_dim_ref=qperp "${SGN[@]}"
                               ++training.sign_head=true)
EXTRA=(training.validate_frac=0.02)
# the memory-mapped cache on the node's local disk: /sps/lpnhe was 98% full (2026-10-22, the first A run failed building
# it there); built by this job, removed when it exits
MMAP="${TMPDIR:-/tmp}/fa_mmap_${SLURM_JOB_ID}"; mkdir -p "$MMAP"; trap 'rm -rf "$MMAP"' EXIT
df -h "$MMAP" | tail -1
NORM+=(++data.memmap_dir="$MMAP")
OUT="$PROJECT_DIR/runs/catalog_norm/hp58_$ARM"; PRED="$SCRATCH/zz_catalog_norm_$ARM"
# the probe set: the catalog's 139 held-out; 2to4, the 40 2->4 processes beyond the catalog; 2to4c30, the same with
# ptj = ptb = pta = 30 GeV (gen_catalog_2to4.py --cut 30, the cut test); 2to4E100, their 40 2->3 training parents at
# pp 100 TeV (--parents-at 100, the energy test); 2to4E100p, the 2->4 probes themselves at 100 TeV (--probes-at
# 100, energy and multiplicity together). Predictions in <PRED>_<SET> for every set but the catalog
case "$SET" in
    catalog)  R="$SCRATCH/zz_catalog_heldout_recipes"; HELD=recipes/catalog_daniel_heldout.yaml; PFX=dc_ ;;
    # DlessInOrd needs alpha_s on every probe with q > 0: d4_gdx_dxzh_g's could not be recovered, so its regeneration
    # d4r_gdx_dxzh_g stands in (catalog_2to4r_processes.yaml), from a recipe dir of its own
    2to4)     R="$SCRATCH/zz_catalog_2to4_recipes"; HELD=recipes/catalog_2to4_heldout.yaml; PFX=d4_
              [[ "$ARM" == DlessInOrd* ]] && { R="$SCRATCH/zz_catalog_2to4_orders_recipes"; HELD=recipes/catalog_2to4_heldout_orders.yaml; PFX=d4; } ;;
    loop)     R="$SCRATCH/zz_catalog_loop_recipes"; HELD=recipes/catalog_loop_probes.yaml; PFX=""; WINDOWS=1 ;;
    # loopsigned: the sign-changing one-loop pools, scored on the magnitude log|M| (zero_shot_parent.py --signed-magnitude)
    loopsigned) R="$SCRATCH/zz_catalog_loopsigned_recipes"; HELD=recipes/catalog_loop_signed.yaml; PFX=""; WINDOWS=1; SIGNED=1 ;;
    top)      R="$SCRATCH/zz_catalog_top_recipes"; HELD=recipes/catalog_daniel_top.yaml; PFX=dc_ ;;
    2to4c30)  R="$SCRATCH/zz_catalog_2to4c30_recipes"; HELD=recipes/catalog_2to4c30_heldout.yaml; PFX=d4c30_
              [[ "$ARM" == DlessInOrd* ]] && { R="$SCRATCH/zz_catalog_2to4c30_orders_recipes"; HELD=recipes/catalog_2to4c30_heldout_orders.yaml; PFX=d4c30; } ;;
    2to4E100) R="$SCRATCH/zz_catalog_2to4E100_recipes"; HELD=recipes/catalog_2to4E100_heldout.yaml; PFX=dE100_ ;;
    2to4E100p) R="$SCRATCH/zz_catalog_2to4E100p_recipes"; HELD=recipes/catalog_2to4E100p_heldout.yaml; PFX=d4E100_ ;;
    *) echo "unknown probe set $SET"; exit 1 ;;
esac
mkdir -p "$R"
if [ "$SMOKE" = smoke ] || [ "$SMOKE" = smoke_eval ]; then
    OUT="$SCRATCH/zz_catalog_norm_smoke_${ARM}_$SLURM_JOB_ID"; PRED="$OUT/preds"
    SUB="$OUT.recipe.yaml"
    python - "$SUB" <<'PY'
import random, sys, yaml
r = yaml.safe_load(open("recipes/catalog_daniel_train.yaml"))
random.Random(0).shuffle(r["processes"]); r["processes"] = r["processes"][:19]
yaml.safe_dump(r, open(sys.argv[1], "w"))
PY
    EXTRA=(training.iterations=40 training.validate_frac=0.5 evaluate=false data.processes_file="$SUB"
           ++training.heterosc_sigma_stage_steps=10)
    # smoke_eval: the post-training evaluation on (train subsampled), so the sigma stage writes its preds_*.npz
    [ "$SMOKE" = smoke_eval ] && EXTRA=("${EXTRA[@]/evaluate=false/evaluate=true}" evaluation.train_subsample=2000)
fi
# short (the user, 2026-10-22: "reduce the training set to 10000 events per process", "only 5 epochs", "keep events in
# memory", "Reduce the validation pool proportionally too", a shorter sigma stage): 1e4 train and 200 val/test events
# per process (hp58: 1e5 and 2000), 5 epochs (1352 x 1e4 / 16384 x 5 = 4126 steps), in memory, 50 validations, a 150-step sigma stage with
# 5 validations; runs/catalog_norm_short/<arm>, held-out predictions $SCRATCH/zz_catalog_norm_short_<arm> (scored on
# 2000 val events per held-out process, tools/zero_shot_parent.py --eval-subsample)
if [ "$SMOKE" = short ]; then
    OUT="$PROJECT_DIR/runs/catalog_norm_short/$ARM"; PRED="$SCRATCH/zz_catalog_norm_short_$ARM"
    EXTRA=(training.validate_frac=0.02 training.iterations=4126 ++data.memmap=false ++data.train_subsample=10000
           ++data.eval_subsample=200 ++training.heterosc_sigma_stage_steps=150
           ++training.heterosc_sigma_stage_validations=5 evaluation.train_subsample=2000)
    if [[ "$ARM" == Sgn* ]]; then
        # catalog_daniel's training processes plus the signed train pools (the same 4126 steps over 1400 processes)
        SUB="$SCRATCH/zz_catalog_signed_ab_train_${SLURM_JOB_ID}.yaml"
        python - "$SUB" <<'PY' || exit 1
import sys, yaml
r = yaml.safe_load(open("recipes/catalog_daniel_train.yaml"))
r["processes"] += yaml.safe_load(open("recipes/catalog_signed_ab_indist.yaml"))["processes"]
yaml.safe_dump(r, open(sys.argv[1], "w")); print(len(r["processes"]), "training processes")
PY
        EXTRA+=(data.processes_file="$SUB")
    fi
fi
# extrap (the user, 2026-10-22, "send those jobs now too"): train on the 236 2->2 training processes only, all 1e5 of
# their train events (1e4 would give 720 steps over 5 epochs), the short runs' 4126 steps and settings otherwise;
# read on the 139 held-out, the 2->3 ones being the multiplicity extrapolation; runs/catalog_norm_extrap/<arm>. With 2->2
# only in training (4-N = 0 on every training event), Btev trains on Bgev's targets and Ds0 on Dless's: each pair is one
# network, read back differently at N = 5 (by (4-N) log 1e6 and (4-N) log 289), so only Bgev and Dless are trained
if [ "$SMOKE" = extrap ]; then
    OUT="$PROJECT_DIR/runs/catalog_norm_extrap/$ARM"; PRED="$SCRATCH/zz_catalog_norm_extrap_$ARM"
    SUB="$SCRATCH/zz_catalog_train_2to2_${SLURM_JOB_ID}.yaml"
    python - "$SUB" <<'PY'
import json, sys, yaml
m = {"dc_" + p["folder"]: p for p in json.load(open("analysis/catalog_daniel/classes_default.json"))["processes"]}
r = yaml.safe_load(open("recipes/catalog_daniel_train.yaml"))
r["processes"] = [p for p in r["processes"] if len(m[p["name"]]["process"].replace(">", " ").split()) == 4]
yaml.safe_dump(r, open(sys.argv[1], "w")); print(len(r["processes"]), "2->2 training processes")
PY
    EXTRA=(training.validate_frac=0.02 training.iterations=4126 ++data.memmap=false data.processes_file="$SUB"
           ++data.eval_subsample=200 ++training.heterosc_sigma_stage_steps=150
           ++training.heterosc_sigma_stage_validations=5 evaluation.train_subsample=2000)
fi
# eval: the held-out scoring only, from the run's best checkpoint (a run that blew up is reported at its best
# checkpoint, CLAUDE.md; B diverged at step 8734 on 2026-10-22). zero_shot_parent.py reads models/model_run0_best.pt.
# eval_short / eval_extrap: the held-out scoring of a finished short or extrap run, from its sigma stage
[ "$SMOKE" = eval_short ] && { OUT="$PROJECT_DIR/runs/catalog_norm_short/$ARM"; PRED="$SCRATCH/zz_catalog_norm_short_$ARM"; SMOKE=eval; }
[ "$SMOKE" = eval_extrap ] && { OUT="$PROJECT_DIR/runs/catalog_norm_extrap/$ARM"; PRED="$SCRATCH/zz_catalog_norm_extrap_$ARM"; SMOKE=eval; }
# FA_HOLDOUT=top: the particle-content test (D93, "every process with ... a top held out of training"): trained without the
# catalog's 142 processes with a top (recipes/catalog_daniel_train_notop.yaml, 1210 processes; the same steps, HPs and
# settings), into <OUT>_notop and <PRED>_notop; scored on SET=top (all 162 catalog processes with a top)
if [ -n "${FA_HOLDOUT:-}" ] && [ "$SMOKE" != short ] && [ "$SMOKE" != eval ]; then
    echo "FA_HOLDOUT is for the short runs and their scoring (mode $SMOKE sets its own processes_file)"; exit 1; fi
if [ "${FA_HOLDOUT:-}" = top ]; then
    OUT="${OUT}_notop"; PRED="${PRED}_notop"; EXTRA+=(data.processes_file="$PROJECT_DIR/recipes/catalog_daniel_train_notop.yaml")
# FA_HOLDOUT=swaptth (extrap_explain step 4, the reverse copy test): g g -> t t~ H trained, the five q q~ -> t t~ H held
# out (recipes/catalog_daniel_train_swaptth.yaml, 1348 processes; the same steps, HPs and settings), into <OUT>_swaptth;
# read by scripts/job_extrap_copy.sh pairs DlessIn_swaptth
elif [ "${FA_HOLDOUT:-}" = swaptth ]; then
    # fp32 matmuls on any GPU: the forward DlessIn trained on a V100, where TF32 does not exist (no GPU model pinned)
    OUT="${OUT}_swaptth"; PRED="${PRED}_swaptth"; EXTRA+=(data.processes_file="$PROJECT_DIR/recipes/catalog_daniel_train_swaptth.yaml"
                                                       ++training.allow_tf32=false)
elif [ -n "${FA_HOLDOUT:-}" ]; then echo "unknown FA_HOLDOUT $FA_HOLDOUT"; exit 1; fi
# FA_SMOKE_STEPS=N (D395 for a new training recipe): the short run's whole path (build of the FA_HOLDOUT recipe, training,
# sigma stage, held-out scoring) at N steps and a 10-step sigma stage, into $SCRATCH/zz_catalog_norm_smoke_<arm>_<job>
if [ -n "${FA_SMOKE_STEPS:-}" ]; then
    [ "$SMOKE" = short ] || { echo "FA_SMOKE_STEPS is for mode short"; exit 1; }
    OUT="$SCRATCH/zz_catalog_norm_smoke_${ARM}_${SLURM_JOB_ID:-$(date +%s)}"; PRED="$OUT/preds"   # HTCondor sets no SLURM_JOB_ID
    EXTRA=("${EXTRA[@]/#training.iterations=*/training.iterations=$FA_SMOKE_STEPS}")
    EXTRA=("${EXTRA[@]/#++training.heterosc_sigma_stage_steps=*/++training.heterosc_sigma_stage_steps=10}")
fi
# FA_CPU_CHECK=N (D734, a recipe change needs no GPU): FA_SMOKE_STEPS's path on CPU with N train and N val events per
# process (every pool of the recipe still opened), held-out scoring of FA_ONLY (default one held-out process, as the
# smoke's); submitted through scripts/job_catalog_norm_cpu.sh
if [ -n "${FA_CPU_CHECK:-}" ]; then
    [ -n "${FA_SMOKE_STEPS:-}" ] || { echo "FA_CPU_CHECK needs FA_SMOKE_STEPS"; exit 1; }
    EXTRA=("${EXTRA[@]/#++data.train_subsample=*/++data.train_subsample=$FA_CPU_CHECK}")
    EXTRA=("${EXTRA[@]/#++data.eval_subsample=*/++data.eval_subsample=$FA_CPU_CHECK}")
    EXTRA=("${EXTRA[@]/#evaluation.train_subsample=*/evaluation.train_subsample=$FA_CPU_CHECK}")
    # a 16384 batch's forward and backward on CPU exceeds 60 GB (lxplus 13278551 and 13278736 held at training start,
    # the build done in < 12 GB): the check's few events go in small batches
    EXTRA+=(training.batchsize=512 evaluation.batchsize=512)
    FA_ONLY="${FA_ONLY:-dc_scx_wmhh}"
fi
# FA_SEED: a rerun at another seed (a run that diverged, 2026-10-23 Dpair), into <OUT>_seed<N> and <PRED>_seed<N>
if [ -n "${FA_SEED:-}" ]; then
    OUT="${OUT}_seed$FA_SEED"; PRED="${PRED}_seed$FA_SEED"; EXTRA+=(seed=$FA_SEED)
fi
# eval_signed (the signed pools' A/B, both arms scored here, SgnHead first): every signed pool on its validation events,
# the 48 trained on and the 14 held out (H5), into $SCRATCH/zz_catalog_signed_ab/<arm>_<indist|heldout>.txt
if [ "$SMOKE" = eval_signed ]; then
    [[ "$ARM" == Sgn* ]] || { echo "eval_signed is the signed A/B's scoring (arm SgnR0 or SgnHead)"; exit 1; }
    D="$SCRATCH/zz_catalog_signed_ab"
    for S in indist heldout; do
        mkdir -p "$D/recipes/$S"
        python - "$D/recipes/$S" "recipes/catalog_signed_ab_$S.yaml" <<'PY'
import sys, yaml
for p in yaml.safe_load(open(sys.argv[2]))["processes"]:
    yaml.safe_dump({"processes": [p]}, open(f"{sys.argv[1]}/{p['name']}_{p['sqrts'][0]}-{p['sqrts'][1]}GeV.yaml", "w"))
PY
    done
    for A in SgnHead SgnR0; do
        ls "$PROJECT_DIR/runs/catalog_norm_short/$A"/models/model_run0_best.pt* >/dev/null 2>&1 || { echo "no best checkpoint for $A"; exit 1; }
    done
    for S in indist heldout; do
        python tools/signed_ab_score.py --run "$PROJECT_DIR/runs/catalog_norm_short/SgnHead" --arm head \
            "$D/recipes/$S"/*.yaml | tee "$D/SgnHead_$S.txt" || exit 1
        python tools/signed_ab_score.py --run "$PROJECT_DIR/runs/catalog_norm_short/SgnR0" --arm r0 \
            --ref "$D/SgnHead_$S.txt" "$D/recipes/$S"/*.yaml | tee "$D/SgnR0_$S.txt" || exit 1
    done
    exit 0
fi
if [ "$SMOKE" = eval ]; then
    ls "$OUT"/models/model_run0_best.pt* >/dev/null 2>&1 || { echo "no best checkpoint in $OUT"; exit 1; }
elif [[ "$ARM" == Sgn* ]]; then
    # the A/B arms train on the MSE: no sigma stage marks them done, their best checkpoint does; scored by mode
    # eval_signed once both are trained
    if [ ! -e "$OUT/models/model_run0_best.pt" ]; then
        test -e "$OUT" && mv "$OUT" "$OUT.partial_$SLURM_JOB_ID"
        python run.py --config-path "$PROJECT_DIR/$SRC" --config-name config run_dir="$OUT" run_name=null warm_start_idx=null \
            base_dir="$PROJECT_DIR" training.is_dyhpo_run=false training.increment_steps=null \
            training.result_path="$OUT/result.json" plot=true "${NORM[@]}" "${EXTRA[@]}" || exit 1
    fi
    exit 0
elif [ ! -e "$OUT/sigma_stage/models" ]; then
    test -e "$OUT" && mv "$OUT" "$OUT.partial_$SLURM_JOB_ID"
    python run.py --config-path "$PROJECT_DIR/$SRC" --config-name config run_dir="$OUT" run_name=null warm_start_idx=null \
        base_dir="$PROJECT_DIR" training.is_dyhpo_run=false training.increment_steps=null \
        training.result_path="$OUT/result.json" plot=true "${NORM[@]}" "${EXTRA[@]}" || exit 1
fi
grep -a -m1 "target_physics_factor ON" "$OUT"/out_*.log 2>/dev/null
python - "$R" "$HELD" "$SET" <<'PY'
import sys, yaml
r = yaml.safe_load(open(sys.argv[2]))
for p in r["processes"]:
    # the loop set holds several sqrt(s) windows of some processes: one recipe file per window
    stem = f"{p['name']}_{p['sqrts'][0]}-{p['sqrts'][1]}GeV" if sys.argv[3] in ("loop", "loopsigned") else p["name"]
    yaml.safe_dump({"processes": [p]}, open(f"{sys.argv[1]}/{stem}.yaml", "w"))
print(len(r["processes"]), "held-out recipes")
PY
P=("$R"/${PFX}*.yaml); [[ "$SMOKE" = smoke* ]] && [ "$SET" = catalog ] && P=("$R/dc_scx_wmhh.yaml" "$R/dc_ssx_vevex.yaml")
# FA_ONLY: score only these processes (space-separated names) into a zz_debug dir, e.g. with CUDA_LAUNCH_BLOCKING=1 to
# locate a crash (2026-10-23: DlessInVirt, an illegal memory access on dE100_ddx_hvmvmx, twice)
if [ -n "${FA_ONLY:-}" ]; then P=(); for n in $FA_ONLY; do P+=("$R/$n.yaml"); done; DEBUG_PRED=1; fi
# eval: the sigma-stage model when the run has one (trunk and mu frozen, so mu is the run's; its sigma is the calibrated
# one, D70), into its own prediction dir
# the sigma stage's model whenever the run has one (mu is the run's, frozen; sigma is the calibrated one): the held-out
# pulls are then the calibrated sigma's (before 2026-10-22 only eval mode did this; the short and extrap runs' first
# scoring read sigma before the stage)
PAR="$OUT"
if ls "$OUT"/sigma_stage/models/model_run0_best.pt* >/dev/null 2>&1; then PAR="$OUT/sigma_stage"; PRED="${PRED}_sigstage"; fi
[ "$SET" != catalog ] && PRED="${PRED}_$SET"
[ -n "${DEBUG_PRED:-}" ] && PRED="$SCRATCH/zz_debug_${ARM}_${SET}_$SLURM_JOB_ID"
mkdir -p "$PRED"
python tools/zero_shot_parent.py --parent "$PAR" --save-dir "$PRED" ${WINDOWS:+--window-names} ${SIGNED:+--signed-magnitude} "${P[@]}"
