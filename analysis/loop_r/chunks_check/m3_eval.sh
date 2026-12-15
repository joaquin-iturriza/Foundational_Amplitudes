#!/bin/bash
# loop_r step 3 Part B: eval_delta of the 90 lr_m3_* runs (all trained on Jean Zay), split over the jobs site pick
# allots there, outputs in Jean Zay's $SCRATCH/zz_delta where matched.py collect --step 3 reads them.
# usage: m3_eval.sh <site> <n_jobs>; EXTRA: extra site submit flags (e.g. "--no-sync --allow-stale")
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); cd "$(git -C "$HERE" rev-parse --show-toplevel)"
S=$1; J=$2; source "$HERE/sync_once.sh"; sync_once $S
R=$(cat analysis/loop_r/chunks/lr_m3_*.txt | awk '{print "runs/"$2}')
echo "$R" | split -n r/$J - /tmp/claude-1000/m3_eval_part_ || exit 1
for f in /tmp/claude-1000/m3_eval_part_*; do
  site submit $S FA scripts/job_eval_delta.sh $EXTRA --item loop_r --est-gpu-hours 0.15 --disk-gb 0.05 \
    --hdr=--time=00:30:00 --note "loop_r step 3 eval_delta $(basename $f)" -- $(cat $f)
  rm -f $f
done
