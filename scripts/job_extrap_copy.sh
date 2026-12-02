#!/bin/bash
#SBATCH --job-name=extrap_copy
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --tmp=0                   # width_check builds its private standalones in $TMPDIR: 3-4 MB each on CC (du of v4_bbx_gwpwm, v4_bbx_ghhwpwm, v4_udx_bbxwp), ~50 MB per job; smix_cause adds a git archive of the old tree (137 MB at ebdf0e444), ~200 MB; idle htc nodes have no node tmp to reserve
#SBATCH --output=extrap_copy_%j.out
#SBATCH --error=extrap_copy_%j.out
#
# CPU only (extrap_explain step 1): the copy test and the representation read of existing pretrainings.
#   site submit ccin2p3 FA scripts/job_extrap_copy.sh --item extrap_explain -- <stage> [arm]
# stages: smoke   neighbour_pools.py for every pair, then DlessInOrd on g g -> t t~ H (own, and u u~ -> t t~ H at its
#                 events) and every training process in one build (its training recipe read once, val split, 200 events each), every parent checked, timing, df, collect (the dry run, D395)
#         pairs   one arm: H and N on their own pools, N at H's events (needs the smoke's neighbour pools)
#         train   one arm: every training process at 200 events in one build of the arm's training recipe, process-mean layer means
#         collect every arm's reads -> COLLECT json and arrays (analysis/extrap_explain/copy_collect.py)
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
set -o pipefail
STAGE="${1:?stage}"; ARM="${2:-DlessInOrd}"
OUT="$SCRATCH/zz_extrap_explain"; mkdir -p "$OUT/recipes"
LAP="$PROJECT_DIR/evaluate_daniels_catalog/model/lap_pe.json"
export ZS_WORKERS="${ZS_WORKERS:-6}"
CC=analysis/extrap_explain/copy_collect.py
# a read that errors (zero_shot_parent prints it and goes on) fails the stage
# every read on the target its parent trained on: the shift tools/unshift_pools.py removed is added back when the
# parent predates the correction (decided per pool from the parent's training time, refused when it cannot tell)
zs() { python tools/zero_shot_parent.py --parent "$(python $CC parent "$ARM")" --lap-pe "$LAP" --reshift-mass-scheme "$@" | tee "$OUT/zs_${STAGE}_$ARM.out"
       ! grep -q '^ZERO_SHOT .*"error"' "$OUT/zs_${STAGE}_$ARM.out"; }
case "$STAGE" in
smoke)
    df -h "$SCRATCH" | tail -1
    for A in $(python $CC arms); do python $CC check_parent "$A" || exit 1; done
    T0=$(date +%s)
    python analysis/extrap_explain/neighbour_pools.py > "$OUT/neighbour_pools.out" || exit 1
    grep '^NEIGHBOUR_POOLS ' "$OUT/neighbour_pools.out" | cut -d' ' -f2- | tee "$OUT/neighbour_pools.json"
    echo "SMOKE_TIME neighbour_pools $(( $(date +%s) - T0 )) s"
    python $CC recipes "$OUT" || exit 1
    R="$OUT/recipes"; T0=$(date +%s)
    zs --layer-means events --save-dir "$OUT/$ARM/own" "$R/dc_gg_ttxh.yaml" "$R/dc_uux_ttxh.yaml" | grep -v ZERO_SHOT_HIST || exit 1
    D="$OUT/data_dc_uux_ttxh_at_dc_gg_ttxh"; AMP_FROZEN_DIR="$D" DATA_DIR="$D" zs --layer-means events --save-dir "$OUT/$ARM/at_dc_gg_ttxh" \
        "$R/dc_uux_ttxh.yaml" | grep -v ZERO_SHOT_HIST || exit 1
    echo "SMOKE_TIME three 2000-event reads $(( $(date +%s) - T0 )) s"; T0=$(date +%s)
    ZS_WORKERS=1 zs --layer-means process --train-subsample 200 --eval-subsample 200 --save-dir "$OUT/$ARM/train_emb" \
        "$(cat "$R/$ARM.train")" | grep -v ZERO_SHOT_HIST || exit 1
    echo "SMOKE_TIME every training process at 200 events, one build: $(( $(date +%s) - T0 )) s"
    du -sh "$OUT"; df -h "$SCRATCH" | tail -1
    python $CC collect "$OUT" | head -c 20000; echo ;;
pairs)
    python $CC recipes "$OUT" || exit 1
    zs --layer-means events --save-dir "$OUT/$ARM/own" $(cat "$OUT/recipes/$ARM.own") | grep -v ZERO_SHOT_HIST || exit 1
    for P in $(cat "$OUT/recipes/$ARM.at"); do       # <N>_at_<H>
        AMP_FROZEN_DIR="$OUT/data_$P" DATA_DIR="$OUT/data_$P" zs --layer-means events --save-dir "$OUT/$ARM/at_${P#*_at_}" \
            "$OUT/recipes/${P%%_at_*}_at.yaml" | grep -v ZERO_SHOT_HIST | sed -u "s/^/$P /" || exit 1
    done ;;
train)
    python $CC train_recipe "$ARM" "$OUT" || exit 1
    ZS_WORKERS=1 zs --layer-means process --train-subsample 200 --eval-subsample 200 --save-dir "$OUT/$ARM/train_emb" \
        "$(cat "$OUT/recipes/$ARM.train")" | grep -v ZERO_SHOT_HIST || exit 1 ;;
trainsmoke)   # the train stage's whole build and a first forward at 5 events per process, nothing saved for collect
    python $CC train_recipe "$ARM" "$OUT" || exit 1
    ZS_WORKERS=1 zs --layer-means process --train-subsample 5 --eval-subsample 5 --save-dir "$OUT/$ARM/train_smoke" \
        "$(cat "$OUT/recipes/$ARM.train")" | grep -v ZERO_SHOT_HIST || exit 1 ;;
collect)
    python $CC collect "$OUT" ;;
# step 3, extra legs: legs_dc <arm> probes|parents (Daniel's 2->4 probes or their 2->3 parents, 2000 events, per event);
# legs_v4 <arm> (catalog_v4's H2, H2p5, H3 as process means, 200 events each, one build); legs_smoke (D395: one probe and
# its parent at DlessInOrd, the catalog_v4 list at 5 events for v4_trial1262, collect_legs); legs_collect
legs_pools)   # every parent's exact |M|^2 at its probe's mapped events (compiles the parents' standalones)
    python analysis/extrap_explain/neighbour_pools.py legs > "$OUT/legs_pools.out" || exit 1
    grep '^LEGS_POOLS ' "$OUT/legs_pools.out" | cut -d' ' -f2- | tee "$OUT/legs_pools.json" ;;
legs_dc)
    python $CC legs_recipes "$OUT" || exit 1
    if [ "${3:?probes|parents|atmap}" = atmap ]; then
        for P in $(cat "$OUT/recipes/legs_dc.atmap"); do       # <parent>_at_<probe>, refused probes have no data dir
            [ -d "$OUT/data_$P" ] || { echo "LEGS_AT skipped $P (refused in legs_pools)"; continue; }
            AMP_FROZEN_DIR="$OUT/data_$P" DATA_DIR="$OUT/data_$P" zs --layer-means events --save-dir "$OUT/$ARM/legs_at_${P#*_at_}" \
                "$OUT/recipes/${P%%_at_*}.yaml" | grep -v ZERO_SHOT_HIST | sed -u "s/^/$P /" || exit 1
        done
    else
        zs --layer-means events --save-dir "$OUT/$ARM/legs_own" $(cat "$OUT/recipes/legs_dc.$3") | grep -v ZERO_SHOT_HIST || exit 1
    fi ;;
legs_v4)
    python $CC legs_recipes "$OUT" || exit 1
    ZS_WORKERS=1 zs --layer-means process --own-stats --train-subsample 200 --eval-subsample 200 --save-dir "$OUT/$ARM/legs_proc" \
        "$OUT/recipes/legs_v4.yaml" | grep -v ZERO_SHOT_HIST || exit 1 ;;
legs_smoke)
    df -h "$SCRATCH" | tail -1; T0=$(date +%s)
    python $CC legs_recipes "$OUT" || exit 1; R="$OUT/recipes"; S="$OUT/legs_smoke"
    ARM=DlessInOrd zs --layer-means events --eval-subsample 200 --save-dir "$S/DlessInOrd/legs_own" "$R/d4_uux_gzz_g.yaml" "$R/dc_uux_gzz.yaml" \
        | grep -v ZERO_SHOT_HIST || exit 1
    echo "SMOKE_TIME two 200-event reads $(( $(date +%s) - T0 )) s"; T0=$(date +%s)
    python analysis/extrap_explain/neighbour_pools.py legs d4_uux_gzz_g | grep '^LEGS_POOLS ' | cut -d' ' -f2- | tee "$S/legs_pools.json"
    echo "SMOKE_TIME one mapped parent pool $(( $(date +%s) - T0 )) s"; T0=$(date +%s)
    D="$OUT/data_dc_uux_gzz_at_d4_uux_gzz_g"; ARM=DlessInOrd AMP_FROZEN_DIR="$D" DATA_DIR="$D" zs --layer-means events --eval-subsample 200 \
        --save-dir "$S/DlessInOrd/legs_at_d4_uux_gzz_g" "$R/dc_uux_gzz.yaml" | grep -v ZERO_SHOT_HIST || exit 1
    echo "SMOKE_TIME the parent at the mapped events, 200 $(( $(date +%s) - T0 )) s"; T0=$(date +%s)
    ARM=v4_trial1262 ZS_WORKERS=1 zs --layer-means process --own-stats --train-subsample 5 --eval-subsample 5 --save-dir "$S/v4_trial1262/legs_proc" \
        "$R/legs_v4.yaml" | grep -v ZERO_SHOT_HIST || exit 1
    echo "SMOKE_TIME catalog_v4 held-out list at 5 events, one build: $(( $(date +%s) - T0 )) s"
    for A in DlessInOrd v4_trial1262; do ln -sfn "$OUT/$A/train_emb" "$S/$A/train_emb"; done
    python $CC collect_legs "$S"; du -sh "$S" ;;
# step 5, catalog_v4 per event (H2 / H2p5 probes whose parent trained, in copy_collect's LEGS_V4E_K chunks, on the
# plain val pools): legs_v4pools <c> (the chunk's mapped parent pools); legs_v4e <arm> own|atmap <c>; legs_v4smoke (D395)
relabel)        # step 7: tools/relabel_pools.py with the arguments given (a --head census, or --apply --manifest), one log per job; @OUT@ in an argument is $OUT
    shift; L="$OUT/relabel_${SLURM_JOB_ID:-local}.out"
    python tools/relabel_pools.py "${@//@OUT@/$OUT}" | grep -v 'PIPE\]' | tee "$L" || exit 1
    ! grep -q '^RELABEL .*"\(error\|refused\)"' "$L" || exit 1 ;;
smix_cause)     # step 7: the processes named relabelled by the generator code of commit $SMIX_COMMIT (git archive, private build)
    export MG5_WORK_DIR="${TMPDIR:?}/sc_mg"; mkdir -p "$MG5_WORK_DIR" "$TMPDIR/sc_code"; shift
    git archive "${SMIX_COMMIT:?}" | tar -x -C "$TMPDIR/sc_code" || exit 1
    python analysis/extrap_explain/smix_cause.py --code "$TMPDIR/sc_code" --commit "$SMIX_COMMIT" "$@" | grep -v 'PIPE\]' | tee "$OUT/smix_cause.out" || exit 1
    ! grep -q '^SMIX_CAUSE .*"error"' "$OUT/smix_cause.out" || exit 1 ;;
width_check)    # step 6: which top width reproduces the val pools of the processes named (private standalone builds)
    export MG5_WORK_DIR="${TMPDIR:?}/wc_mg"; mkdir -p "$MG5_WORK_DIR"; shift
    python analysis/extrap_explain/neighbour_pools.py width_check "$@" | grep -v 'PIPE\]' | tee "$OUT/width_check.out" || exit 1
    ! grep -q '^WIDTH_CHECK .*"error"' "$OUT/width_check.out" || exit 1 ;;
legs_v4pools)
    python $CC legs_recipes "$OUT" || exit 1; C="${2:?chunk}"
    python analysis/extrap_explain/neighbour_pools.py legs_v4 $(cat "$OUT/recipes/legs_v4e.$C.names") > "$OUT/legs_v4pools_$C.out" || exit 1
    grep '^LEGS_POOLS ' "$OUT/legs_v4pools_$C.out" | cut -d' ' -f2- | tee "$OUT/legs_v4pools_$C.json" ;;
legs_v4e)
    python $CC legs_recipes "$OUT" || exit 1; C="${4:?chunk}"
    if [ "${3:?own|atmap}" = atmap ]; then
        for P in $(cat "$OUT/recipes/legs_v4e.$C.atmap"); do
            [ -d "$OUT/data_$P" ] || { echo "LEGS_AT skipped $P (refused in legs_v4pools)"; continue; }
            AMP_FROZEN_DIR="$OUT/data_$P" DATA_DIR="$OUT/data_$P" zs --layer-means events --save-dir "$OUT/$ARM/legs_at_${P#*_at_}" \
                "$OUT/recipes/${P%%_at_*}.yaml" | grep -v ZERO_SHOT_HIST | sed -u "s/^/$P /" || exit 1
        done
    else
        zs --layer-means events --save-dir "$OUT/$ARM/legs_own" $(cat "$OUT/recipes/legs_v4e.$C.own") | grep -v ZERO_SHOT_HIST || exit 1
    fi ;;
legs_v4smoke)   # three probes (+g light beams, +Z, b beams) at 200 events under v4_trial1262, every stage
    df -h "$SCRATCH" | tail -1; T0=$(date +%s); ARM=v4_trial1262
    python $CC legs_recipes "$OUT" || exit 1; R="$OUT/recipes"; S="$OUT/legs_v4smoke"; mkdir -p "$S"
    PS=$(python $CC legs_v4_smoke); echo "SMOKE_PROBES $PS"
    python analysis/extrap_explain/neighbour_pools.py legs_v4 $PS | grep '^LEGS_POOLS ' | cut -d' ' -f2- | tee "$S/legs_v4pools_smoke.json"
    echo "SMOKE_TIME three mapped parent pools $(( $(date +%s) - T0 )) s"; T0=$(date +%s)
    PARS=$(for P in $PS; do python -c "import sys; sys.path.insert(0,'analysis/extrap_explain'); import copy_collect as c; print(c.legs_parent('$P'))"; done)
    zs --layer-means events --eval-subsample 200 --save-dir "$S/$ARM/legs_own" $(for N in $PS $PARS; do echo "$R/$N.yaml"; done) \
        | grep -v ZERO_SHOT_HIST || exit 1
    echo "SMOKE_TIME six 200-event own reads $(( $(date +%s) - T0 )) s"; T0=$(date +%s)
    set -- $PARS
    for P in $PS; do
        Q=$1; shift; D="$OUT/data_${Q}_at_$P"
        [ -d "$D" ] || { echo "LEGS_AT skipped ${Q}_at_$P (refused)"; continue; }
        AMP_FROZEN_DIR="$D" DATA_DIR="$D" zs --layer-means events --eval-subsample 200 --save-dir "$S/$ARM/legs_at_$P" "$R/$Q.yaml" \
            | grep -v ZERO_SHOT_HIST || exit 1
    done
    echo "SMOKE_TIME three parents at the mapped events, 200 each $(( $(date +%s) - T0 )) s"
    ln -sfn "$OUT/$ARM/train_emb" "$S/$ARM/train_emb"
    python $CC collect_legs "$S"; du -sh "$S" "$OUT"/data_*_at_v4_*; df -h "$SCRATCH" | tail -1 ;;
legs_collect)
    python $CC collect_legs "$OUT" ;;
zs_order)       # step 5: is a zero-shot own read independent of the probes read before it? the probes named ($3...), read
                # one worker each way: --build once and --build load, in the order given and reversed; ZS_ORDER per probe and pair
    python $CC legs_recipes "$OUT" || exit 1; shift 2; R="$OUT/recipes"; D="$OUT/zs_order/$ARM"; rm -rf "$D"
    F=(); for p in "$@"; do F+=("$R/$p.yaml"); done; B=(); for ((i=${#F[@]}-1; i>=0; i--)); do B+=("${F[$i]}"); done
    for M in once load; do
        ZS_WORKERS=1 ZS_BUILD=$M zs --save-dir "$D/${M}_fwd" "${F[@]}" | grep -v ZERO_SHOT_HIST || exit 1
        ZS_WORKERS=1 ZS_BUILD=$M zs --save-dir "$D/${M}_rev" "${B[@]}" | grep -v ZERO_SHOT_HIST || exit 1
    done
    python - "$D" "$@" <<'EOF' || exit 1
import json, sys, numpy as np, os
d = sys.argv[1]
for p in sys.argv[2:]:
    z = {v: np.load(f"{d}/{v}/{p}.npz") for v in ("once_fwd", "once_rev", "load_fwd", "load_rev")}
    q = {v: z[v]["q"] for v in z}
    for a, b in (("once_fwd", "once_rev"), ("load_fwd", "load_rev"), ("once_fwd", "load_fwd"), ("once_rev", "load_rev")):
        x = np.abs(q[a] - q[b])
        print("ZS_ORDER " + json.dumps({"probe": p, "pair": f"{a}-{b}", "median": float(np.median(x)), "max": float(x.max()),
                                     "mu_sd": [z[a]["mu_sd"].tolist(), z[b]["mu_sd"].tolist()], "t_same": bool(np.array_equal(z[a]["t"], z[b]["t"]))}))
EOF
    ;;
*) echo "unknown stage $STAGE"; exit 1 ;;
esac
