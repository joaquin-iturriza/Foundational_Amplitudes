#!/bin/bash
# loop_r step 12: eval_delta of the 18 float64 runs (lr_m2d_*, trained on Jean Zay), one job per process, where
# site pick placed them (CC interactive, 2026-12-05 ~18:50): the run dirs are copied there first. usage: m12_eval.sh
# EXTRA: extra site submit flags (e.g. "--no-sync --allow-stale" when other agents' uncommitted files block the sync)
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); cd "$(git -C "$HERE" rev-parse --show-toplevel)"; source "$HERE/sync_once.sh"; sync_once ccin2p3
R=$(cat analysis/loop_r/chunks/lr_m2d_*.txt | awk '{print "runs/"$2}')
site copy FA jeanzay ccin2p3 --item loop_r $R || exit 1
for p in uubar_ddbar_qcdborn_nlo uubar_ZZ_nlo gg_ttbar_nlo; do
  site submit ccin2p3 FA scripts/job_eval_delta.sh $EXTRA --interactive --item loop_r --est-gpu-hours 0.1 --disk-gb 0.01 \
    --hdr=--time=00:30:00 --note "loop_r step 12 eval_delta float64 $p" -- $(echo "$R" | grep "_${p}_d8_")
done
