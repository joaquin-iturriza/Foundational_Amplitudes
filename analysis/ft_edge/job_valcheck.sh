#!/bin/bash
# ft_edge step 22 revision 10 F1 (step22_design.txt): trajectory.py --val-check on each run dir given (the 33 probed runs
# and the 18 continuations' read/ dirs): the best checkpoint's val mu-MSE by the run's own _validate against its result
# json's val_mse_curve at best_step. Then F3's input: max|z| of every outputs-only read (runs/ftedge_s22_check/*.npz).
# Outputs runs/ftedge_s22_valcheck/<sweep>_<trial>[_read].json and maxz.json; a run with its json is skipped (a resubmit continues).
#     site submit ccin2p3 FA analysis/ft_edge/job_valcheck.sh --env VALCHECK_ARGS=analysis/ft_edge/data/step22_valcheck_args.txt
# revision 11 (F1'): --env VALCHECK_REPEAT=10 --env VALCHECK_HASH=1 --env VALCHECK_OUT=runs/ftedge_s22_valcheck_r3
#SBATCH --job-name=ft_edge_valcheck
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=%x_%j.out
# a GPU job, as job_check.sh (the runs' own float32 build on the GPU; CC CPU jobs OOM at 2 GB per CPU)
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
[ $# -eq 0 ] && [ -n "$VALCHECK_ARGS" ] && set -- $(cat "$VALCHECK_ARGS")
[ $# -gt 0 ] || { echo "VALCHECK_FAIL no run dirs (give them or VALCHECK_ARGS)"; exit 2; }
OUT="${VALCHECK_OUT:-runs/ftedge_s22_valcheck}"; mkdir -p "$OUT"   # VALCHECK_OUT: a rerun's own dir (the skip is by name)
RC=0
for d in "$@"; do
    n="$(basename "$(dirname "$d")")_$(basename "$d")"
    [ "$(basename "$d")" = read ] && n="$(basename "$(dirname "$(dirname "$d")")")_$(basename "$(dirname "$d")")_read"
    o="$OUT/$n.json"
    [ -e "$o" ] && { echo "VALCHECK_SKIP $o"; continue; }
    t0=$(date +%s)
    python analysis/ft_edge/trajectory.py "$d" --val-check --repeat "${VALCHECK_REPEAT:-1}" ${VALCHECK_HASH:+--hash-frames} ${VALCHECK_DET:+--deterministic} --out "$o"; x=$?
    [ "$x" -eq 137 ] && { echo "VALCHECK_OOM $d: the job stops"; exit 137; }
    [ "$x" -eq 0 ] || { echo "VALCHECK_FAIL $d rc $x"; RC=1; }
    echo "VALCHECK_TIME $d $(( $(date +%s) - t0 )) s"
done
VALCHECK_OUT="$OUT" python - <<'PY' || RC=1
import glob, json, numpy as np
fs = sorted(glob.glob("runs/ftedge_s22_check/*_outs.json.npz"))
assert fs, "no outputs-only npz in runs/ftedge_s22_check"
m = {f: {k: float(np.abs(v).max()) for k, v in np.load(f).items() if k.startswith("z_")} for f in fs}
import os; json.dump(m, open(os.path.join(os.environ.get("VALCHECK_OUT", "runs/ftedge_s22_valcheck"), "maxz.json"), "w"), indent=1)
print(f"MAXZ_DONE {len(m)} files")
PY
exit $RC
