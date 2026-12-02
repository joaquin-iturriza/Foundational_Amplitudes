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
LAP_REF="$PROJECT_DIR/evaluate_daniels_catalog/model/lap_pe.json"; LAP_V4="$DATA_DIR/lap_pe/catalog_v4_v100.npz"
# the trained-kernel Laplacian PEs: Daniel's catalog (lxplus GPU) and catalog_v4 (CC V100, where trial 1262 trained)
LAP="$LAP_REF,$LAP_V4"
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
zs_order)       # step 5: is a zero-shot own read independent of what the worker read before it? zs_order <arm> <variant> <probes...>
                # variants (one worker each, every read's s_stages printed): once_fwd once_rev load_fwd load_rev (--build once|load,
                # the probes in the order given or reversed); seq (--build once, the 12-01 worker's list: chunk file's own list dealt
                # w::6, up to and including the first probe named); old (once_fwd with the code of $OLD_COMMIT, git archive); thr1_* (once_fwd, OMP/MKL/OpenBLAS threads 1)
    python $CC legs_recipes "$OUT" || exit 1; V="${3:?variant}"; shift 3; R="$OUT/recipes"; D="$OUT/zs_order/$ARM/$V"; rm -rf "$D"
    F=(); for p in "$@"; do F+=("$R/$p.yaml"); done
    case "$V" in
    *_rev) B=(); for ((i=${#F[@]}-1; i>=0; i--)); do B+=("${F[$i]}"); done; F=("${B[@]}") ;;
    seq)   F=($(python - "$R" "$1" <<'EOF'
import glob, sys
r, p = sys.argv[1], sys.argv[2]
for f in sorted(glob.glob(f"{r}/legs_v4e.*.own")):
    L = open(f).read().split(); t = f"{r}/{p}.yaml"
    if t in L:
        i = L.index(t); w = L[i % 6::6]; print(" ".join(w[:w.index(t) + 1])); break
EOF
)); echo "ZS_ORDER_SEQ ${F[*]##*/}" ;;
    esac
    ZS="tools/zero_shot_parent.py"
    if [[ "$V" == old* ]]; then   # old_<commit>: that commit's code (a bisect runs several in parallel, one save dir each)
        [[ "$V" == old_* ]] && OLD_COMMIT="${V#old_}"
        mkdir -p "$TMPDIR/zo_code"; git archive "${OLD_COMMIT:?}" | tar -x -C "$TMPDIR/zo_code" || exit 1; ZS="$TMPDIR/zo_code/$ZS"
        # the archive holds tracked files only: the gitignored diagram sidecars the reads need come from the checkout
        mkdir -p "$TMPDIR/zo_code/data"; ln -sfn "$PROJECT_DIR/data/diagrams" "$TMPDIR/zo_code/data/diagrams"
    fi
    M=once; case "$V" in load_*) M=load ;; esac
    [[ "$V" == thr1* ]] && export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # thr1_<node>: single-threaded kernels
    echo "ZS_HOST $(hostname) $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) threads ${OMP_NUM_THREADS:-unset}/$(python -c 'import torch; print(torch.get_num_threads())')"
    ZS_WORKERS=1 ZS_BUILD=$M python "$ZS" --parent "$(python $CC parent "$ARM")" --lap-pe "$LAP" --reshift-mass-scheme \
        --save-dir "$D" "${F[@]}" | grep -v ZERO_SHOT_HIST | tee "$OUT/zs_order_${ARM}_$V.out" || exit 1
    ! grep -q '^ZERO_SHOT .*"error"' "$OUT/zs_order_${ARM}_$V.out" || exit 1 ;;
lap_table)      # step 5: this node's Laplacian PEs of every catalog_v4 diagram graph whose PE is machine-dependent, against
                # the stored table: lap_table <name> <probes to report...> -> $OUT/lap_table/<name>.npz
                # LAP_ONLY="p1 p2": only those processes' sidecars; LAP_OUT_DIR: another output dir (e.g. under runs/, for site fetch)
    N="${2:?name}"; shift 2; LD="${LAP_OUT_DIR:-$OUT/lap_table}"; mkdir -p "$LD"
    python evaluate_daniels_catalog/lap_pe_table.py --check "$LAP_REF" --sidecars "$PROJECT_DIR/data/diagrams" \
        --out "$LD/$N.npz" --report "$@" ${LAP_ONLY:+--only $LAP_ONLY} ;;
lap_cmp)        # lap_cmp <a> <b> <probes...>: the graphs two node tables disagree on; installs v100's as $LAP_V4 if absent
    A="${2:?}"; B="${3:?}"; shift 3
    python evaluate_daniels_catalog/lap_pe_table.py --compare "$OUT/lap_table/$A.npz" "$OUT/lap_table/$B.npz" \
        --sidecars "$PROJECT_DIR/data/diagrams" --report "$@" || exit 1
    mkdir -p "$(dirname "$LAP_V4")"; cp -nv "$OUT/lap_table/v100.npz" "$LAP_V4" || [[ -e "$LAP_V4" ]] ;;   # -n: never over an installed table (two lap_cmp jobs raced, ef0c2966)
zs_pair)        # zs_pair <arm> <variant a> <variant b> <probes...>: per probe median / max |dq| between two variants and every
                # event with |dq| > 5e-5 (index, q_a, q_b, t); the node test's bar (passed design 2026-12-02 04:33)
    D="$OUT/zs_order/$2"; A="${3:?}"; B="${4:?}"; shift 4
    python - "$D" "$A" "$B" "$@" <<'EOF' || exit 1
import json, sys, numpy as np
d, a, b = sys.argv[1:4]
for p in sys.argv[4:]:
    za, zb = np.load(f"{d}/{a}/{p}.npz"), np.load(f"{d}/{b}/{p}.npz")
    x = np.abs(za["q"] - zb["q"]); i = np.flatnonzero(x > 5e-5)
    print("ZS_PAIR " + json.dumps({"probe": p, "a": a, "b": b, "n": int(x.size), "median": float(np.median(x)), "max": float(x.max()),
          "n_over": int(i.size), "t_same": bool(np.array_equal(za["t"], zb["t"])),
          "over": [[int(k), float(za["q"][k]), float(zb["q"][k]), float(za["t"][k])] for k in i[:50]]}))
EOF
    ;;
zs_order_cmp)   # the zs_order variants' q per probe against once_fwd: median / max |dq|, own (mu, sd), t identical; q[:50]
    D="$OUT/zs_order/$ARM"; shift 2
    python - "$D" "$@" <<'EOF' || exit 1
import json, os, sys, numpy as np
d = sys.argv[1]
for p in sys.argv[2:]:
    z = {v: np.load(f"{d}/{v}/{p}.npz") for v in sorted(os.listdir(d)) if os.path.exists(f"{d}/{v}/{p}.npz")}
    for v in z:
        x = np.abs(z[v]["q"] - z["once_fwd"]["q"])
        print("ZS_ORDER " + json.dumps({"probe": p, "variant": v, "median": float(np.median(x)), "max": float(x.max()),
              "mu_sd": z[v]["mu_sd"].tolist(), "t_same": bool(np.array_equal(z[v]["t"], z["once_fwd"]["t"])),
              "q50": np.round(z[v]["q"][:50].astype(float), 6).tolist()}))
EOF
    ;;
*) echo "unknown stage $STAGE"; exit 1 ;;
esac
