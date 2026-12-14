#!/bin/bash
# loop_r step 15 K_L reruns: submit every _r2 run or eval_delta that m5_submit.sh left out (a failed site submit
# registers nothing; concurrent submitters race on the site checkout's sync, hence --no-sync --allow-stale).
# A missing eval gets afterok on its run's SLURM id from the registry. usage: [STEP=2m GLOBS="..."] m15_fill.sh <site>
set -o pipefail; S=$1; cd /home/joaquin/work/FA
P="loop_r step ${STEP:-15}"; G=${GLOBS:-"analysis/loop_r/chunks/lr_m15_vbkl_*_r2.txt analysis/loop_r/chunks/lr_m15s_vbkl_*_r2.txt"}
X="--allow-jeanzay --allow-dirty --no-sync --allow-stale"
declare -A T=([d4]=00:20:00 [d5]=00:25:00 [d6]=00:35:00 [d7]=00:50:00 [d8]=00:50:00)
declare -A H=([d4]=0.1 [d5]=0.15 [d6]=0.25 [d7]=0.45 [d8]=0.45)
reg() { python3 -c "import sqlite3,sys; r=sqlite3.connect('$HOME/.local/share/ccorch/runs.db').execute(\"select sched_id from runs where note=? and state not in ('FAILED','CANCELLED') order by submitted desc\",(sys.argv[1],)).fetchone(); print(r[0] if r else '')" "$1"; }
state() { python3 -c "import sqlite3,sys; r=sqlite3.connect('$HOME/.local/share/ccorch/runs.db').execute(\"select %s from runs where note=? order by submitted desc\" % (sys.argv[2] if len(sys.argv) > 2 else 'state'),(sys.argv[1],)).fetchone(); print(r[0] if r else '')" "$@"; }
# the submits below skip the sync (concurrent submitters race on it): sync once here, so the chunks exist on the site
# concurrent agents' syncs race on the site checkout (E27827): retry, and keep the last error
for i in 1 2 3; do se=$(site sync $S FA --allow-dirty 2>&1) && break; sleep 20; done || { echo "$se" | tail -3; echo "SYNC_FAILED $S"; exit 1; }
for f in $G; do
  n=$(basename $f .txt); d=$(echo $n | grep -o '_d[4-8]_' | tr -d _)
  jid=$(reg "$P $n")
  if [ -z "$jid" ]; then
    out=$(site submit $S FA scripts/job_seed_batch.sh $X --item loop_r --est-gpu-hours ${H[$d]} --disk-gb 0.01 \
          --hdr=--time=${T[$d]} --note "$P $n" -- $f 2>&1)
    echo "$out" | tail -2; jid=$(reg "$P $n")
    echo "FILLRUN $n slurm=$jid"; [ -z "$jid" ] && continue
  fi
  [ -n "$(reg "$P eval_delta $n")" ] && continue
  # Slurm refuses afterok on a job that already left the queue: poll the run first (the registry lags), and a
  # COMPLETED run gets no dependency
  site poll $(state "$P $n" id) >/dev/null 2>&1
  dep="--hdr=--dependency=afterok:$jid"; [ "$(state "$P $n")" = COMPLETED ] && dep=""
  site submit $S FA scripts/job_eval_delta.sh $X --item loop_r --est-gpu-hours 0.05 --disk-gb 0.01 \
       --hdr=--time=00:15:00 $dep --note "$P eval_delta $n" -- runs/$n 2>&1 | tail -1
  echo "FILLEVAL $n $(reg "$P eval_delta $n")"
done
echo "MISSING_AFTER_FILL: $(for f in $G; do n=$(basename $f .txt); [ -z "$(reg "$P $n")" ] && echo -n "$n "; [ -z "$(reg "$P eval_delta $n")" ] && echo -n "eval:$n "; done)"
