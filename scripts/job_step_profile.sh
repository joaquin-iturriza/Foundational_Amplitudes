#!/bin/bash
#SBATCH --job-name=step_profile
#SBATCH --cpus-per-task=5
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=step_profile_%j.out
#SBATCH --error=step_profile_%j.out
#
# Why a catalog step costs 0.45 s on a V100 against 0.35 s for rung 9 (D79, the user: "I'd like to understand what's
# making the steps take longer"). Short timed runs, all in this one job so all on the same GPU, each 500 steps at
# batch 16384 with LLOCA_PROFILE_STEP=1 (the data-wait vs forward/backward split, base_experiment.train), one
# validation, no post-training evaluation, no sigma stage. Variants, each one change from its base:
#   cat          the catalog's best trial as it ran (runs/dancat_het_pre/trial_0058: diagrams, memmap, het loss)
#   cat_nodiag   ... without the diagram encoder
#   cat_19       ... on 19 catalog processes drawn at random (seed 0): the process count alone
#   r9           rung 9 as tp3_jaff_r9 ran (no diagrams, in-memory data, MSE)
#   r9_diag      ... with the catalog's diagram encoder (llm4lhc, width 64)
#   r9_memmap    ... with memory-mapped data
#   r9_het       ... with the het loss
# Prints one PROFILE line per variant: the Finished-training line (avg s/iter) and the profiler's split.
#   site submit ccin2p3 FA scripts/job_step_profile.sh --hdr=--mem=40G
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
export LLOCA_PROFILE_STEP=1
OUT="$SCRATCH/zz_step_profile_$SLURM_JOB_ID"; mkdir -p "$OUT"
nvidia-smi --query-gpu=name --format=csv,noheader
# the supervisor's end marker (RUN_SUMMARY ... rc=N): rc 1 when any profiled run failed, else the script's own status; the trap exits with that rc (without it the job ended COMPLETED with all 16 runs failed, 2026-12-04)
NFAIL=0; trap 'rc=$?; [ "$NFAIL" -gt 0 ] && [ "$rc" -eq 0 ] && rc=1; echo "RUN_SUMMARY step_profile ${SET:-default} failed_runs=$NFAIL rc=$rc"; exit $rc' EXIT
SUB="$OUT/catalog_19.yaml"
python - "$SUB" <<'PY'
import random, sys, yaml
r = yaml.safe_load(open("recipes/catalog_daniel_train.yaml"))
random.Random(0).shuffle(r["processes"]); r["processes"] = r["processes"][:19]
yaml.safe_dump(r, open(sys.argv[1], "w")); print("cat_19:", [p["name"] for p in r["processes"]])
PY
COMMON=(warm_start_idx=null run_name=null base_dir="$PROJECT_DIR" training.is_dyhpo_run=false training.increment_steps=null
        training.iterations=500 training.validate_frac=1.0 evaluate=false ++training.heterosc_sigma_stage_steps=0
        ++training.track_train_eval=false)
HET=(training.loss=HETEROSC training.heterosc_beta=0.0 ++training.heterosc_select=nll ++model.net.sigma_after_pool=true
     ++model.net.detach_sigma_backbone=false training.sign_head=false)
run() {   # name, config dir, overrides...
    local name="$1" dir="$2"; shift 2
    # result_path into the profile's own dir: the source trial's config names its sweep's result file, and this
    # job writing there on 2026-10-22 replaced hp58's recorded val_loss (sweep/prune.py then deleted its model)
    python run.py --config-path "$PROJECT_DIR/$dir" --config-name "${CFG_NAME:-config}" run_dir="$OUT/$name" "${COMMON[@]}" "$@" \
        training.result_path="$OUT/$name/result.json" training.is_dyhpo_run=false $STEP_PROFILE_TAIL \
        > "$OUT/$name.log" 2>&1
    local fin prof
    fin=$(grep -a -m1 "Finished training" "$OUT/$name.log" | sed 's/.*Finished training: //')
    prof=$(grep -a "PROFILE summary" "$OUT/$name.log" | tail -1 | tr '\n' ' ')
    echo "PROFILE $name | ${fin:-FAILED, see $OUT/$name.log} | $prof"
    [ -n "$fin" ] || { tail -5 "$OUT/$name.log"; NFAIL=$((NFAIL + 1)); }
}
C=runs/dancat_het_pre/trial_0058
R=runs/tp3_jaff_r9/trial_0073
SET="${1:-${STEP_PROFILE_SET:-}}"
if [ "$SET" = zng_slim_speed ] || [ "$SET" = zng_slim_speed2 ]; then
    # preproc_settle step 24 (Joaquin 2026-12-03 'What you say is not what suprio sees...'): why our L-GATr slim
    # (layout 2.0, hidden 52/104, 1.55M params) runs 1.4-1.8x our LLoCa's step time on Z+ng while Suprio's figure has
    # them equal. The D747/D749 runs as configured (sweep configs zng{1,4}_{lloca,slim}_*: base run dir + fixed_params),
    # 300 steps each, then one change each toward Suprio's side (backups/collab_zng/their_claude_2026-12-02.txt: his
    # slim 0.93M and LLoCa 1.07M params; his protocol text: Adam): Adam instead of MuonAdamW, float64, LLoCa with the
    # diagram encoder, slim at hidden 40/80 (0.93M params), LLoCa at 6 and 7 heads (0.91M / 1.24M, his 1.07M between);
    # lloca_z1 run twice for the in-job spread; a SETTINGS line per variant from its own log.
    #   site submit auto FA scripts/job_step_profile.sh --env STEP_PROFILE_SET=zng_slim_speed --hdr=--mem=32G --hdr=--time=01:30:00
    zng() {   # sweep config -> its base dir and fixed_params as ++overrides (run_trial.build_command's form)
        python - "$PROJECT_DIR/sweep/$1" <<'PY'
import os, sys, yaml
c = yaml.safe_load(open(sys.argv[1])); P = os.environ["PROJECT_DIR"]
print(c["base_config"].replace("${PROJECT_DIR}/", ""))   # relative: run() prefixes $PROJECT_DIR
for k, v in c["fixed_params"].items():
    print("++%s=%s" % (k, str(v).replace("${PROJECT_DIR}", P)))
PY
    }
    # STEP_PROFILE_ITERS + STEP_PROFILE_TAIL: a short CPU launch check of the same script (submit_guard launch check):
    # ITERS=2, TAIL="++training.batchsize=64 ++evaluation.batchsize=64 ++data.train_subsample=2000 ++data.eval_subsample=2000"
    # (TAIL goes last, after the variant's own overrides; the CPU dense attention mask at batch 1024 was OOM-killed at 32G)
    COMMON=(run_name=null base_dir="$PROJECT_DIR" training.increment_steps=null training.iterations="${STEP_PROFILE_ITERS:-300}" evaluate=false
            ++training.heterosc_sigma_stage_steps=0 ++training.track_train_eval=false
            "hydra.output_subdir=null" "hydra.run.dir=." "hydra/job_logging=none" "hydra/hydra_logging=none")
    # zng_slim_speed2 (step 24 follow-up, after FA-ccin2p3-513453b4: no single change reached Suprio's band): slim with
    # 4 heads (2 heads at 52/104 give a per-head dim 4*26+52=156 > 128, xformers' slow backward kernel), and the
    # combined Suprio-side pair: slim 40/80 + Adam against LLoCa 7 heads + Adam, with and without the diagram encoder.
    #   site submit auto FA scripts/job_step_profile.sh --env STEP_PROFILE_SET=zng_slim_speed2 --hdr=--mem=32G --hdr=--time=01:15:00
    W40=(++model.net.hidden_v_channels=40 ++model.net.hidden_s_channels=80)
    [ "$SET" = zng_slim_speed2 ] && for cell in zng1_lloca_lr_fixed:lloca_z1 zng1_slim_lr_fixed:slim_z1 zng4_lloca_lr_defaults:lloca_z4 zng4_slim_lr_defaults:slim_z4; do
        mapfile -t A < <(zng "sweep_config_${cell%%:*}.yaml"); base="${A[0]}"; A=("${A[@]:1}")
        name="${cell##*:}"
        case "$name" in
            lloca_*) run "$name" "$base" "${A[@]}"
                     run "${name}_h7_adam" "$base" "${A[@]}" ++model.net.num_heads=7 ++training.optimizer=Adam
                     run "${name}_h7_adam_diag" "$base" "${A[@]}" ++model.net.num_heads=7 ++training.optimizer=Adam ++model.use_diagrams=true ;;
            slim_*)  run "$name" "$base" "${A[@]}"
                     run "${name}_w40_adam" "$base" "${A[@]}" "${W40[@]}" ++training.optimizer=Adam ;;
        esac
        if [ "$name" = slim_z4 ]; then
            LLOCA_TORCH_PROFILE=200,10 run slim_z4_heads4 "$base" "${A[@]}" ++model.net.num_heads=4
            # 8 heads does not build under muP: at the base width 52//8 floors the per-head s channels (FA-ccin2p3-74118623)
        fi
    done
    [ "$SET" = zng_slim_speed ] && for cell in zng1_lloca_lr_fixed:lloca_z1 zng1_slim_lr_fixed:slim_z1 zng4_lloca_lr_defaults:lloca_z4 zng4_slim_lr_defaults:slim_z4; do
        mapfile -t A < <(zng "sweep_config_${cell%%:*}.yaml"); base="${A[0]}"; A=("${A[@]:1}")
        name="${cell##*:}"
        case "$name" in
            lloca_z1) run lloca_z1 "$base" "${A[@]}"; run lloca_z1_repeat "$base" "${A[@]}"
                      run lloca_z1_h6 "$base" "${A[@]}" ++model.net.num_heads=6
                      run lloca_z1_h7 "$base" "${A[@]}" ++model.net.num_heads=7 ;;
            slim_z1)  run slim_z1 "$base" "${A[@]}"
                      run slim_z1_w40 "$base" "${A[@]}" ++model.net.hidden_v_channels=40 ++model.net.hidden_s_channels=80 ;;
            *)        LLOCA_TORCH_PROFILE=200,10 run "$name" "$base" "${A[@]}"
                      run "${name}_adam" "$base" "${A[@]}" ++training.optimizer=Adam
                      run "${name}_f64" "$base" "${A[@]}" ++training.dtype=float64 ;;
        esac
        if [ "$name" = lloca_z4 ]; then
            run lloca_z4_diag "$base" "${A[@]}" ++model.use_diagrams=true
            run lloca_z4_h6 "$base" "${A[@]}" ++model.net.num_heads=6
            run lloca_z4_h7 "$base" "${A[@]}" ++model.net.num_heads=7
        fi
        [ "$name" = slim_z4 ] && run slim_z4_w40 "$base" "${A[@]}" ++model.net.hidden_v_channels=40 ++model.net.hidden_s_channels=80
    done
    for f in "$OUT"/lloca_z4.log "$OUT"/slim_z4.log "$OUT"/slim_z4_heads4.log; do [ -f "$f" ] || continue; echo "== $f"; sed -n '/TORCH_PROFILE/,+46p' "$f"; done
    for f in "$OUT"/*.log; do   # what each variant ran with, from its own saved config (a later ++ override wins)
        n=$(basename "$f" .log)
        python - "$OUT/$n/config.yaml" "$n" "$(grep -a -m1 -o '[0-9]* learnable parameters' "$f")" <<'PY'
import sys, yaml
try:
    c = yaml.safe_load(open(sys.argv[1]))
except OSError:
    sys.exit(print("SETTINGS", sys.argv[2], "| no config.yaml"))
t, m = c["training"], c["model"]
print("SETTINGS", sys.argv[2], "|", sys.argv[3], "| dtype", t["dtype"], "| optimizer", t["optimizer"], "| diagrams",
      m.get("use_diagrams"), "| heads", m["net"].get("num_heads"), "| hidden", m["net"].get("hidden_v_channels"),
      m["net"].get("hidden_s_channels"), "| batch", t["batchsize"])
PY
    done
    exit 0
fi
if [ "$SET" = catalog_case ] || [[ "$SET" == catalog_case_nodiag_* ]] || [[ "$SET" == catalog_case_slim_* ]]; then
    # catalog_case step 5: where the catalog_v4 step cost that does not shrink with the batch goes (the batch scan's
    # V100 1000-step times with 12 validations: 655/710/1000/1880 s at batch 2048/4096/16384/32768). 300 steps each.
    # The production cells of the comparison (v4_het_default25 with the design's changed keys) in memory on 10000
    # train events per pool (the whole pools change the host memory, not the per-step gather), then one change each;
    # Daniel's catalogue as dancat_het_pre trial_0058 ran (memmap, the cache on CC at its train cap 55296; his train
    # pools are not in CC's pool cache, so his cell cannot run in memory). v4_b4096 and v4_b16384 also log torch.profiler op tables over steps 200-209.
    #   site submit auto FA scripts/job_step_profile.sh --env STEP_PROFILE_SET=catalog_case --hdr=--mem=40G --hdr=--time=02:00:00
    B=runs/catalog_v4_short/v4_het_default25
    CELL=(data.train_subsample=10000 ++data.target_physics_antenna=true ++data.target_physics_dim_ref=shat
          ++data.target_physics_dim_only=true ++data.target_physics_orders=true ++data.target_physics_iden=true
          "data.internal_mass_pdgs=[23,6,25,24]" training.muon_weight_decay=0.01 training.cosanneal_eta_min=1e-8
          training.cosanneal_warmup_frac=0.10 ema=false training.regularization_lambda=1e-8 training.lr=3.9e-3)
    V4=(data.processes_file="$PROJECT_DIR/recipes/catalog_v4_train.yaml" "${CELL[@]}" training.batchsize=4096)
    COMMON=("${COMMON[@]/training.iterations=500/training.iterations=300}")
    if [ "$SET" = catalog_case_nodiag_dan ]; then
        # catalog_case after D709: Daniel's catalogue in step 4's cell (the same keys, his train pools, prebuilt on CC
        # by scripts/prebuild_recipes.sh recipes/catalog_daniel_train.yaml) without the encoder at the five batches;
        # then trial_0058's own no-encoder run at 16384 (the earlier profile's cat_nodiag, 0.412 s on a V100) as the
        # GPU-speed anchor of this job
        #   site submit auto FA scripts/job_step_profile.sh --env STEP_PROFILE_SET=catalog_case_nodiag_dan --hdr=--mem=40G --hdr=--time=03:00:00
        DAN=(data.processes_file="$PROJECT_DIR/recipes/catalog_daniel_train.yaml" "${CELL[@]}")
        for b in 2048 4096 8192 16384 32768; do run "dan_nodiag_b$b" "$B" "${DAN[@]}" model.use_diagrams=false training.batchsize=$b; done
        run cat_nodiag "$C" model.use_diagrams=false
        exit 0
    fi
    if [ "$SET" = catalog_case_slim_v4 ] || [ "$SET" = catalog_case_slim_dan ]; then
        # catalog_case step 7 (Joaquin 2026-12-01: L-GATr slim the default network, the comparison's cells in slim, same
        # HPs): step 4's cell rebuilt on config/ defaults (model lgatr_slim, no diagram encoder), every non-model key in
        # which v4_het_default25's config differs from the defaults set here, at the batch scan's five batches.
        # The dan set first reruns slim_v4_b4096 as the same-GPU anchor against the v4 job.
        #   site submit auto FA scripts/job_step_profile.sh --env STEP_PROFILE_SET=catalog_case_slim_v4 --hdr=--mem=40G --hdr=--time=03:00:00
        SLIM=(data.source=recipes data.coupling_scalars=true data.internal_mass_scalars=true data.offshell_per_event=true
              data.shared_standardization=true ++data.dimensionless_inputs=true ++data.target_physics_s0=1.0
              data.eval_subsample=200 evaluation.train_subsample=2000 training.loss=HETEROSC training.loss_aggregation=mean
              seed=42 "${CELL[@]}")
        CFG_NAME=amplitudes
        [ "$SET" = catalog_case_slim_dan ] && run slim_v4_b4096 config data.processes_file="$PROJECT_DIR/recipes/catalog_v4_train.yaml" "${SLIM[@]}" training.batchsize=4096
        [ "$SET" = catalog_case_slim_v4 ] && R=catalog_v4_train P=v4 || { R=catalog_daniel_train; P=dan; }
        for b in 2048 4096 8192 16384 32768; do
            run "slim_${P}_b$b" config data.processes_file="$PROJECT_DIR/recipes/$R.yaml" "${SLIM[@]}" training.batchsize=$b
        done
        exit 0
    fi
    if [ "$SET" = catalog_case_nodiag_v4 ]; then
        # catalog_case after D709: step 4's catalog_v4 cell without the diagram encoder at the batch scan's five batches
        #   site submit auto FA scripts/job_step_profile.sh --env STEP_PROFILE_SET=catalog_case_nodiag_v4 --hdr=--mem=40G --hdr=--time=03:00:00
        for b in 2048 4096 8192 16384 32768; do run "v4_nodiag_b$b" "$B" "${V4[@]}" model.use_diagrams=false training.batchsize=$b; done
        exit 0
    fi
    LLOCA_TORCH_PROFILE=200,10 run v4_b4096  "$B" "${V4[@]}"
    LLOCA_TORCH_PROFILE=200,10 run v4_b16384 "$B" "${V4[@]}" training.batchsize=16384
    run v4_b4096_pid    "$B" "${V4[@]}" data.use_PIDs=true
    run v4_b4096_nodiag "$B" "${V4[@]}" model.use_diagrams=false
    run v4_b4096_adamw  "$B" "${V4[@]}" training.optimizer=AdamW
    run dc_mm_b4096     "$C" data.train_subsample=55296 training.batchsize=4096
    run dc_mm_b16384    "$C" data.train_subsample=55296
    for f in "$OUT"/v4_b4096.log "$OUT"/v4_b16384.log; do echo "== $f"; sed -n '/TORCH_PROFILE/,+46p' "$f"; done
    exit 0
fi
run cat        "$C"
run cat_nodiag "$C" model.use_diagrams=false
run cat_19     "$C" data.processes_file="$SUB"
run r9         "$R"
run r9_diag    "$R" model.use_diagrams=true ++model.diagram_encoder_impl=llm4lhc ++model.diagram_encoder_llm4lhc.hidden_size=64
run r9_memmap  "$R" ++data.memmap=true
run r9_het     "$R" "${HET[@]}"
