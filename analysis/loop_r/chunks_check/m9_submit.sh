#!/bin/bash
# loop_r step 9 (D828 on V/B - U, D946): the one-loop 2 -> 2 parent pretrained on V/B - U, then u u~ -> d d~ g
# fine-tuned from it on V/B - U. Each parent is the V/B parent's own config rerun with the target flags only
# (ltu_pre_vb_L22tf32off, ltu_pre_vb_L22tf32off_s43: trial_0095 -> trial_0095_rerunvbsu); each fine-tune is the V/B
# fine-tune search's best trial (ftLvbpropsrch, d4-d8) rerun from that parent at seeds 42-44, as its V/B control
# _rerunoff<p>_<s> was (job_rerun_trial.sh, its Delta eval included), into _rerunvbsu<p>_<s>, afterok on its parent.
# The scratch arms are m15_fill.sh's (STEP=9 GLOBS='analysis/loop_r/chunks/lr_m9_*.txt').   usage: m9_submit.sh <site>
set -o pipefail; S=$1; cd /home/joaquin/work/FA
F="data.target_loop_subtract=U data.target_loop_factor_forward=true data.target_loop_factor_soft_x0=0.7"
X="--allow-jeanzay --allow-dirty --no-sync --allow-stale --env FA_RUNS_ON_SCRATCH=1"
declare -A T=([4]=00:30:00 [5]=00:30:00 [6]=00:40:00 [7]=01:00:00 [8]=01:00:00)
declare -A H=([4]=0.1 [5]=0.15 [6]=0.25 [7]=0.45 [8]=0.45)
reg() { python3 -c "import sqlite3,sys; r=sqlite3.connect('$HOME/.local/share/ccorch/runs.db').execute(\"select sched_id from runs where note=? and state not in ('FAILED','CANCELLED') order by submitted desc\",(sys.argv[1],)).fetchone(); print(r[0] if r else '')" "$1"; }
site sync $S FA --allow-dirty >/dev/null 2>&1 || { echo "SYNC_FAILED $S"; exit 1; }
for p in 42 43; do
  P=runs/ltu_pre_vb_L22tf32off$([ $p = 43 ] && echo _s43)/trial_0095
  n="loop_r step 9 parent vbsu$p"; jid=$(reg "$n")
  if [ -z "$jid" ]; then
    site submit $S FA scripts/job_rerun_trial.sh $X --item loop_r --est-gpu-hours 4.5 --disk-gb 0.2 \
      --hdr=--time=06:00:00 --note "$n" -- $P - vbsu $F 2>&1 | tail -2
    jid=$(reg "$n"); echo "M9PARENT $p slurm=$jid"; [ -z "$jid" ] && continue
  fi
  for k in 4 5 6 7 8; do
    sw=ltumk_shstd_ftLvbpropsrch$([ $k -ge 7 ] && echo 16k)_uubar_ddbarg_qcdborn_nlo_d$k
    tr=$(python3 -c "import sys; sys.path.insert(0, 'analysis/loop_r'); import matched; print(matched.best_trial('$sw'))")
    for s in 42 43 44; do
      m="loop_r step 9 ft vbsu${p}_$s $sw/$tr"; [ -n "$(reg "$m")" ] && continue
      site submit $S FA scripts/job_rerun_trial.sh $X --item loop_r --est-gpu-hours ${H[$k]} --disk-gb 0.05 \
        --hdr=--time=${T[$k]} --hdr=--dependency=afterok:$jid --note "$m" -- \
        runs/$sw/$tr ${P}_rerunvbsu/models/model_run0_best.pt vbsu${p}_$s seed=$s $F 2>&1 | tail -1
      echo "M9FT $m $(reg "$m")"
    done
  done
done
