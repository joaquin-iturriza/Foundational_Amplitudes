#!/bin/bash
# loop_r step 5 batch (design revision 3, passed 2026-12-05 ~17:55): 30 runs, one per job, --time per D;
# then one eval_delta job per run, afterok on that run's SLURM id. usage: m5_submit.sh <site>
# EXTRA: extra site submit flags (e.g. "--no-sync --allow-stale" when other agents' uncommitted files block the sync);
# GLOBS, STEP: another batch of the same layout (step 13: GLOBS=analysis/loop_r/chunks/lr_m13_vbthr_*.txt STEP=13);
# SKIP: a regex of chunk names already submitted (their runs and evals are left alone)
S=$1; HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); cd "$(git -C "$HERE" rev-parse --show-toplevel)"; source "$HERE/sync_once.sh"; sync_once $S
declare -A T=([d4]=00:20:00 [d5]=00:25:00 [d6]=00:35:00 [d7]=00:50:00 [d8]=00:50:00)
declare -A H=([d4]=0.1 [d5]=0.15 [d6]=0.25 [d7]=0.45 [d8]=0.45)
for f in ${GLOBS:-analysis/loop_r/chunks/lr_m5_vb_*.txt analysis/loop_r/chunks/lr_m5_vbthr_*.txt}; do
  n=$(basename $f .txt); [ -n "$SKIP" ] && [[ $n =~ $SKIP ]] && continue; d=$(echo $n | grep -o '_d[4-8]_' | tr -d _)
  out=$(site submit $S FA scripts/job_seed_batch.sh $EXTRA --item loop_r --est-gpu-hours ${H[$d]} --disk-gb 0.01 \
        --hdr=--time=${T[$d]} --note "loop_r step ${STEP:-5} $n" -- $f 2>&1)
  echo "$out" | tail -3
  jid=$(echo "$out" | grep -oiE 'job(id)?[ =:]*[0-9]{5,}|Submitted batch job [0-9]+' | grep -oE '[0-9]{5,}' | tail -1)
  echo "M5RUN $n $(echo "$out" | grep -oE 'FA-[a-z0-9]+-[0-9a-f]{8}' | head -1) slurm=$jid"
  [ -z "$jid" ] && { echo "M5EVAL_SKIP $n (no slurm id)"; continue; }
  ev=$(site submit $S FA scripts/job_eval_delta.sh $EXTRA --item loop_r --est-gpu-hours 0.05 --disk-gb 0.01 \
        --hdr=--time=00:15:00 --hdr=--dependency=afterok:$jid --note "loop_r step ${STEP:-5} eval_delta $n" -- runs/$n 2>&1)
  echo "M5EVAL $n $(echo "$ev" | grep -oE 'FA-[a-z0-9]+-[0-9a-f]{8}' | head -1)"
done
