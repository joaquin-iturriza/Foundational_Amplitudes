#!/bin/bash
#SBATCH --job-name=store_move
#SBATCH --cpus-per-task=1
#SBATCH --time=04:00:00
#SBATCH --output=store_move_%j.out
#SBATCH --error=store_move_%j.out
# CPU only, on a partition that sees $STORE (Jean Zay: archive). Moves checked tars from a staging folder to STORE: for
# each <src>/*.tar, copy to <dest>/<name>, compare the copy byte for byte with the source (cmp), and only then remove
# the source. A destination name that already exists is never overwritten: identical -> the source is removed; different
# -> both are kept and the job ends with rc 1 (or, with CLASH_SUFFIX, the source goes beside it under its own name). Staged by the dev-QOS archive_runs.sh jobs (SCRATCH is purged after 30 d).
#     site submit jeanzay FA scripts/job_store_move.sh --hdr=--partition=archive ... -- <src_dir> <dest_dir>   (@STORE@ = $STORE)
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
set -uo pipefail
SRC="$1"; DEST="${2//@STORE@/$STORE}"
mkdir -p "$DEST" || exit 1
rc=0; n=0
for f in "$SRC"/*.tar; do
    [ -e "$f" ] || { echo "no tars in $SRC"; break; }
    d="$DEST/$(basename "$f")"
    # CLASH_SUFFIX=<s> (env): a name that exists on STORE with other content goes as <name>.<s>.tar beside it
    if [ -n "${CLASH_SUFFIX:-}" ] && [ -e "$d" ] && ! cmp -s "$f" "$d"; then d="${d%.tar}.$CLASH_SUFFIX.tar"; fi
    if [ -e "$d" ]; then
        if cmp -s "$f" "$d"; then rm -f "$f"; echo "SAME $(basename "$f"): already in $DEST, staging copy removed"
        else echo "CLASH $(basename "$f"): $d exists and differs, both kept"; rc=1; fi
        continue
    fi
    cp "$f" "$d.part" && cmp -s "$f" "$d.part" && mv "$d.part" "$d" \
        || { echo "FAIL $(basename "$f"): copy or compare failed, staging copy kept"; rm -f "$d.part"; rc=1; continue; }
    rm -f "$f"; n=$((n + 1)); echo "MOVED $(basename "$f") $(stat -c %s "$d")"
done
echo "STORE_MOVE_DONE moved=$n rc=$rc left_in_src=$(ls "$SRC"/*.tar 2>/dev/null | wc -l)"
exit $rc
