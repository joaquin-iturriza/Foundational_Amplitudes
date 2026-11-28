#!/bin/bash
#SBATCH --job-name=extrap_copy
#SBATCH --cpus-per-task=16
#SBATCH --time=10:00:00
#SBATCH --output=extrap_copy_%j.out
#SBATCH --error=extrap_copy_%j.out
#
# CPU only (extrap_explain step 1): the copy test and the representation read of existing pretrainings.
# 1. analysis/extrap_explain/neighbour_pools.py: each pair's neighbour N labelled on the held-out H's val events.
# 2. per arm (ARMS below), tools/zero_shot_parent.py with per-event layer means: H on its pool, N on its own pool, and
#    N on H's events (DATA_DIR = the pair's data dir); then every training process of the arm's catalog at 200 events,
#    process-mean layer means only (the nearest-neighbour read).
# 3. analysis/extrap_explain/copy_collect.py: reproduction against the stored GPU reads, CKA, nearest neighbours, and
#    the compact per-event arrays (base64 after __B64__).
#   site submit ccin2p3 FA scripts/job_extrap_copy.sh --item extrap_explain [-- <stage: all|pairs|train>]
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
set -o pipefail
STAGE="${1:-all}"
OUT="$SCRATCH/zz_extrap_explain"; mkdir -p "$OUT/recipes"
LAP="$PROJECT_DIR/evaluate_daniels_catalog/model/lap_pe.json"
export ZS_WORKERS="${ZS_WORKERS:-8}"
python analysis/extrap_explain/neighbour_pools.py > "$OUT/neighbour_pools.out" || exit 1
grep '^NEIGHBOUR_POOLS ' "$OUT/neighbour_pools.out" | cut -d' ' -f2- > "$OUT/neighbour_pools.json"
python analysis/extrap_explain/copy_collect.py recipes "$OUT" || exit 1     # one-process recipes, every arm's list
for ARM in $(python analysis/extrap_explain/copy_collect.py arms); do
    PAR=$(python analysis/extrap_explain/copy_collect.py parent "$ARM")
    PM=(); [ "$(python analysis/extrap_explain/copy_collect.py mismatch "$ARM")" = 1 ] && \
        PM=(--allow-physics-mismatch "extrap_explain: catalog_v4 pretraining read on Daniel's pools (massive b, MT 173), as dan_zeroshot_v4's DAN read")
    if [ "$STAGE" != train ]; then
        python tools/zero_shot_parent.py --parent "$PAR" --lap-pe "$LAP" --layer-means events --save-dir "$OUT/$ARM/own" \
            "${PM[@]}" $(cat "$OUT/recipes/$ARM.own") | sed -u "s/^/$ARM own /" || exit 1
        for P in $(cat "$OUT/recipes/$ARM.at"); do       # <N>_at_<H>
            N="${P%%_at_*}"
            DATA_DIR="$OUT/data_$P" python tools/zero_shot_parent.py --parent "$PAR" --lap-pe "$LAP" --layer-means events \
                --save-dir "$OUT/$ARM/at_${P#*_at_}" "${PM[@]}" "$OUT/recipes/$N.yaml" | sed -u "s/^/$ARM $P /" || exit 1
        done
    fi
    if [ "$STAGE" != pairs ]; then
        python tools/zero_shot_parent.py --parent "$PAR" --lap-pe "$LAP" --layer-means process --eval-subsample 200 \
            --save-dir "$OUT/$ARM/train_emb" "${PM[@]}" $(cat "$OUT/recipes/$ARM.train") | grep -v '^ZERO_SHOT_HIST' \
            | sed -u "s/^/$ARM train /" || exit 1
    fi
done
python analysis/extrap_explain/copy_collect.py collect "$OUT"
