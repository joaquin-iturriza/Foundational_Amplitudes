#!/bin/bash
# NOSYNC=1: submit against the code already deployed (a batch: `site sync ccin2p3 FA` once, then every job with
# NOSYNC=1 in parallel; one sync per job serialised a batch at ~25 s a job, and two syncs at once collide)
# Launch-queue run command for a one-job submission whose inputs live only on CC-IN2P3 (a run dir written there):
# plan with `site pick --only ccin2p3` (the job cannot run elsewhere; planning over every site deferred it for as long
# as another site looked faster, which with CC busy was indefinitely) and submit; defer (exit 75; the supervisor
# requeues and retries on its next pass) only when CC is not in the plan, i.e. down.
#     [MEM=40G] bash scripts/launch_cc_only.sh <item> <est_gpu_h> "<note>" <job.sh> [job args...]
# MEM: the host memory to plan and request (default: the site template's)
# TIME: the time limit to request (HH:MM:SS), when the job script's own does not fit
# CPUS, GPUS: what to plan for (default 4 CPUs, the site pick default for GPUs; GPUS=0 for a CPU-only job)
# FA_SEED: passed to the job (a rerun at another seed; job_catalog_norm.sh reads it); FA_HOLDOUT likewise (a held-out training subset)
cd "$(dirname "$0")/.." || exit 1
ITEM="$1"; EST="$2"; NOTE="$3"; JOB="$4"; shift 4
# a submission already made for this item, job and arguments is skipped (exit 0): a launch that loops over several
# jobs and defers on a later one is retried whole by the supervisor, which otherwise submitted the earlier ones twice
DONE="$HOME/.local/share/ccorch/launch/FA/$ITEM.cc_only.submitted"; KEY="${FA_HOLDOUT:+FA_HOLDOUT=$FA_HOLDOUT }${FA_SEED:+FA_SEED=$FA_SEED }${FA_ONLY:+FA_ONLY=$FA_ONLY }$JOB $*"
# RESUBMIT=1 submits again on purpose (a run that failed and is to be redone)
# the check and the record are one critical section per key (2026-11-06: a hand run of a launch script and the
# supervisor's run of the same launch started together, both passed the check before either recorded, and two jobs
# were submitted twice); held until exit, so the second run waits and then sees the first's record
mkdir -p "$(dirname "$DONE")"
exec 9>"$DONE.$(printf '%s' "$KEY" | md5sum | cut -c1-12).lock"; flock 9
[ -z "$RESUBMIT" ] && grep -qxF "$KEY" "$DONE" 2>/dev/null && { echo "already submitted: $KEY"; exit 0; }
p=$(timeout 250 site pick FA --no-record --only ccin2p3 --jobs 1 --mem "${MEM:-16G}" --cpus "${CPUS:-4}" ${GPUS:+--gpus $GPUS} --hours "$EST" 2>&1 | tail -1 | sed "s/^ *//")
echo "$p"
[ "$p" = "pick: ccin2p3" ] || exit 75
# a submission counts only once it printed its run id (2026-10-23: submits refused for an uncommitted file went
# unnoticed behind a filtered output, and the scorings were never queued)
# NOSYNC only against the code this checkout has (the same commit, or one that differs only in plan/, which every plan
# write commits; scripts/same_code.sh): a failed batch sync (a dirty tree) once let two jobs run on old code
# SYNC_FIRST=1 (a single queued launch): sync right after the pick, so a commit landed during the pick
# (minutes) does not trip the check (2026-10-25: a sync before the launcher lost the race to a parallel commit)
if [ -n "$NOSYNC" ] && [ -n "$SYNC_FIRST" ]; then
    site sync --allow-dirty ccin2p3 FA >/dev/null 2>&1 || { echo "deferred: site sync failed"; exit 75; }
fi
if [ -n "$NOSYNC" ]; then
    here=$(git -C "$(dirname "$0")/.." rev-parse HEAD)
    there=$(site run ccin2p3 FA -- git rev-parse HEAD 2>/dev/null | grep -oE '^[0-9a-f]{40}$' | tail -1)
    # the same job code is enough: commits between the two that touch only plan/ (plan writes) change no code
    [ "$here" = "$there" ] || bash scripts/same_code.sh "$there" "$here" || { echo "NOSYNC refused: CC is at ${there:-?}, this checkout at $here, and the code differs; run site sync first"; [ -n "$SYNC_FIRST" ] && exit 75; exit 2; }
fi
out=$(site submit ccin2p3 FA "$JOB" ${NOSYNC:+--no-sync} ${MEM:+--hdr=--mem=$MEM} ${TIME:+--hdr=--time=$TIME} ${FA_SEED:+--env FA_SEED=$FA_SEED} ${FA_HOLDOUT:+--env FA_HOLDOUT=$FA_HOLDOUT} ${FA_ONLY:+--env "FA_ONLY=$FA_ONLY"} ${CUDA_LAUNCH_BLOCKING:+--env CUDA_LAUNCH_BLOCKING=$CUDA_LAUNCH_BLOCKING} ${DANIEL_SPEC:+--env DANIEL_SPEC=$DANIEL_SPEC} ${DANIEL_PREFIX:+--env DANIEL_PREFIX=$DANIEL_PREFIX} ${AMP_LHE_MARGIN:+--env AMP_LHE_MARGIN=$AMP_LHE_MARGIN} ${V3_AXES:+--env "V3_AXES=$V3_AXES"} ${AMP_LHE_CORES:+--env AMP_LHE_CORES=$AMP_LHE_CORES} ${ARMS:+--env "ARMS=$ARMS"} --item "$ITEM" --est-gpu-hours "$EST" --note "$NOTE" -- "$@" 2>&1); rc=$?
echo "$out"
# CC full for this memory right now (site submit's fit check): defer, the supervisor retries on its next pass
# the code transfer to CC failed (two launches syncing at once collide on the push; a dropped bundle): defer and retry
[ $rc -ne 0 ] && echo "$out" | grep -qE "bundle fetch failed|Could not read from remote repository|early EOF" && { echo "deferred: code transfer to CC failed"; exit 75; }
[ $rc -ne 0 ] && echo "$out" | grep -q "fits NOWHERE now" && { echo "deferred: no node fits ${MEM:-the request} now"; exit 75; }
[ $rc -eq 0 ] || { echo "LAUNCH FAILED (exit $rc): $NOTE" >&2; exit $rc; }
echo "$out" | grep -q "run FA-ccin2p3-" || { echo "LAUNCH FAILED (no run id printed): $NOTE" >&2; exit 1; }
echo "$KEY" >> "$DONE"
