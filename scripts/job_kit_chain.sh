#!/bin/bash
#SBATCH --job-name=kitchain
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --gres=gpu:1
# kit_benchmark step 34: protocol A, then protocol B (+hard) continued from that A run, in one job (site submit has no
# dependency flag). Both are scripts/job_kit.sh, unchanged; the env (KIT_PARENT, KIT_SELECT) reaches both, and B reads
# only KIT_FROM, set here to the A run dir.
#     site submit <site> FA scripts/job_kit_chain.sh --item kit_benchmark --env ... -- <dataset> <n_train> <stepsA> <stepsB> <tagB> <A args ...>
# The A args carry tag=<tagA> and seed=<s>; B gets tag=<tagB> seed=<s>. A's RUN_DONE line is dropped, so the job's
# clean-end marker is B's alone; a failed A ends the job with A's code and B never starts.
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
DS="$1"; N="$2"; TA="$3"; TB="$4"; TAGB="$5"; shift 5
SEED=; for x in "$@"; do case "$x" in seed=*) SEED="$x";; esac; done
[ -n "$SEED" ] || { echo "job_kit_chain: the A args need seed=<s>"; exit 2; }
LOG=$(mktemp)
bash "$_CCORCH_ROOT/scripts/job_kit.sh" "$DS" "$N" "$TA" A "$@" 2>&1 | tee "$LOG" | sed -u '/^RUN_DONE /d'
RC=${PIPESTATUS[0]}
A=$(sed -n 's/^KIT_DONE rc=0 //p' "$LOG" | tail -1); rm -f "$LOG"
[ "$RC" -eq 0 ] && [ -n "$A" ] || { echo "KITCHAIN A failed rc=$RC"; exit "${RC/#0/1}"; }
echo "KITCHAIN A done $A; B from it"
KIT_FROM="runs/kit/$(basename "$A")" exec bash "$_CCORCH_ROOT/scripts/job_kit.sh" "$DS" "$N" "$TB" B "tag=$TAGB" "$SEED"
