#!/bin/bash
#SBATCH --job-name=archive_runs
#SBATCH --cpus-per-task=2
#SBATCH --time=20:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
# Pack finished studies' run directories into one tar per study, to free inodes on a site with a file quota
# (Jean Zay $WORK: 500k files; the user approved archiving the finished studies, 2026-10-02). A family is
# runs/<family>_*, matched on the name's leading underscore-separated fields (runs/scaling_p1_* and
# runs/scaling_p1ext_* are separate families; runs/<family> itself is one). For each family: tar into <dest>/<family>.tar, check that the
# archive lists exactly as many entries as the directories hold and that every member compares equal to the disk
# (tar --compare: content and metadata), and only then remove the directories. A family whose archive exists is
# skipped. Restore with:  tar -xf <dest>/<family>.tar -C "$PROJECT_DIR/runs" [member ...]
# (analysis/divergences/extract.sh reads two finetune_scaling trials: restore them first.)
# A finished sweep's checkpoint_index points into its runs: restore the family before any --extend of it.
#     site submit <site> FA scripts/archive_runs.sh -- [--top sweeps] <dest_dir> <family> [<family> ...]
#     site submit <site> FA scripts/archive_runs.sh -- --auto <dest_dir> <keep-prefix> [...]   (@STORE@ in dest = $STORE)
#     site submit <site> FA scripts/archive_runs.sh -- --keep <list> <dest_dir> <family> [...]
# --keep <list>: archive a finished search's trial dirs but not the ones still read: each family directory stays, and
# of its subdirectories every one is archived except a rerun (*_rerun*), a trial with a rerun beside it, a symlink, and
# a path listed in <list> (one per line, as $TOP/<dir>/<trial>); the tar is <family>_unkept.tar.
#     site submit jeanzay FA scripts/archive_runs.sh --hdr=--partition=archive -- --scratch <dest_dir> <dir> [<dir> ...]
# --scratch (alone, no --top/--keep/--auto): for each sweep directory <dir> (an exact name, not a prefix), the run
# dirs FA_RUNS_ON_SCRATCH left in $SCRATCH/runs/<dir>/ (runs/<dir>/<trial> on WORK was a symlink to them) and the
# eval_delta outputs $SCRATCH/zz_delta/<dir>__* (never in the run dir) go, tarred from $SCRATCH, into
# <dir>_scratch.tar (a later run adds what no earlier tar holds into <dir>_scratch_<date>.tar), verified; nothing is
# removed (SCRATCH purges itself; any links stay, one WORK file each).
# Restore: tar -xf <tar> -C "$SCRATCH". A dangling link is reported; any miss makes the job exit 1, and the last
# line is ARCHIVE_SCRATCH_DONE ok=<n> failed=<m> dangling=<k>. Jean Zay: STORE is seen from the archive partition.
set -uo pipefail
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
# --auto <dest> <keep>...: every family in runs/ except those whose name starts with a <keep> prefix or equals a
# <keep> name (a study still in use, a fine-tune parent); the family of runs/a_b_c is a_b (its last field dropped),
# a directory without "_" is listed and left alone. Prints the families first, so the job log says what it took.
# --top sweeps (first argument): families of sweeps/ instead of runs/ (same tar, verify, remove).
TOP=runs
if [ "${1:-}" = "--top" ]; then TOP=$2; shift 2; fi
KEEP=""
if [ "${1:-}" = "--keep" ]; then KEEP=$(realpath "$2"); shift 2; fi
SCR=0
if [ "${1:-}" = "--scratch" ]; then SCR=1; shift; fi
AUTO=0
if [ "${1:-}" = "--auto" ]; then AUTO=1; shift; fi
if [ $SCR = 1 ] && { [ $AUTO = 1 ] || [ -n "$KEEP" ] || [ "$TOP" != runs ]; }; then
    echo "--scratch takes no --top, --keep or --auto"; exit 2
fi
case "${1:-}" in -*|"") echo "unknown or misplaced option, or no <dest_dir>: ${1:-} (order: --top, --keep, --scratch, --auto)"; exit 2;; esac
DEST=$(realpath -m "${1//@STORE@/$STORE}"); shift
mkdir -p "$DEST" || exit 1
LINKS="$PROJECT_DIR/$TOP"
cd "$PROJECT_DIR/$TOP" || exit 1
if [ $SCR = 1 ]; then cd "$SCRATCH" || exit 1; fi
ok=0; failed=0; dangling=0
if [ $AUTO = 1 ]; then
    keep=("$@")
    fams=()
    for d in */; do
        d=${d%/}
        skip=0
        for k in "${keep[@]}"; do [[ "$d" == "$k"* ]] && skip=1; done
        [ $skip = 1 ] && continue
        if [[ "$d" != *_* ]]; then echo "left alone (no family): $d"; continue; fi
        fams+=("${d%_*}")
    done
    set -- $(printf '%s\n' "${fams[@]}" | sort -u)
    echo "families to archive ($#): $*"
fi
for fam in "$@"; do
    dirs=$(ls -d "${fam}"/ "${fam}"_*/ 2>/dev/null | sed 's#/$##' | awk -F_ -v f="$fam" \
        '{n = split(f, a, "_"); k = $1; for (i = 2; i <= n; i++) k = k "_" $i; if (k == f) print}')
    if [ $AUTO = 1 ]; then   # a kept directory never goes into another family's archive
        dirs=$(for d in $dirs; do s=0; for k in "${keep[@]}"; do [[ "$d" == "$k"* ]] && s=1; done; [ $s = 0 ] && echo "$d"; done)
    fi
    out="$DEST/$fam.tar"
    if [ -n "$KEEP" ]; then   # the family's unkept trial dirs; the sweep dirs and the kept trials stay
        dirs=$(for d in $dirs; do for c in "$d"/*; do
            [ -d "$c" ] && [ ! -L "$c" ] || continue
            [[ "${c##*/}" == *_rerun* ]] && continue
            compgen -G "${c}_rerun*" > /dev/null && continue
            grep -qxF "$TOP/$c" "$KEEP" && continue
            echo "$c"; done; done)
        out="$DEST/${fam}_unkept.tar"
    fi
    if [ $SCR = 1 ]; then   # every trial dir under $SCRATCH/runs/<dir> and every $SCRATCH/zz_delta/<dir>__* read
        # (not chosen by the links in runs/: an archive of runs/<dir> by the other modes removes them, 2026-12-15)
        [ -d "runs/$fam" ] || { echo "$fam: no $SCRATCH/runs/$fam"; failed=$((failed + 1)); continue; }
        dirs=""
        for t in "runs/$fam"/* "zz_delta/${fam}__"*; do [ -d "$t" ] && [ ! -L "$t" ] && dirs+="$t"$'\n'; done
        [ -L "$LINKS/$fam" ] || for l in "$LINKS/$fam"/*; do   # a link whose SCRATCH dir is gone (purged)
            [ -L "$l" ] && [[ "$(readlink "$l")" == "$SCRATCH/runs/$fam/"* ]] && [ ! -e "$l" ] \
                && { echo "$fam: dangling link $l -> $(readlink "$l")" >&2; dangling=$((dangling + 1)); }
        done
        dirs=${dirs%$'\n'}
        out="$DEST/${fam}_scratch.tar"
        if [ -e "$out" ]; then   # a later run: only what no earlier tar of this dir holds, into a dated tar
            have=$(for a in "$DEST/${fam}"_scratch*.tar; do tar -tf "$a"; done | sed 's#/$##' | sort -u)
            dirs=$(echo "$dirs" | grep -vxF -f <(echo "$have") || true)
            [ -z "$dirs" ] && { echo "$fam: every SCRATCH dir already in $DEST/${fam}_scratch*.tar"; ok=$((ok + 1)); continue; }
            out="$DEST/${fam}_scratch_$(date +%Y%m%d%H%M%S).tar"
        fi
    fi
    if [ -z "$dirs" ]; then echo "$fam: no directories"; failed=$((failed + 1)); continue; fi
    if [ -e "$out" ]; then echo "$fam: $out exists, skipped"; continue; fi
    n_dirs=$(echo "$dirs" | wc -l)
    n_files=$(find $dirs | wc -l)
    if ! tar -cf "$out.part" $dirs; then echo "$fam: tar failed"; rm -f "$out.part"; failed=$((failed + 1)); continue; fi
    n_tar=$(tar -tf "$out.part" | wc -l)
    if [ "$n_tar" != "$n_files" ]; then
        echo "$fam: archive lists $n_tar entries, the directories hold $n_files: kept both"; failed=$((failed + 1)); continue
    fi
    if ! tar -df "$out.part" > "$DEST/$fam.compare.log" 2>&1; then
        echo "$fam: archive differs from the disk ($DEST/$fam.compare.log): kept both"; failed=$((failed + 1)); continue
    fi
    rm -f "$DEST/$fam.compare.log"
    mv "$out.part" "$out"
    if [ $SCR = 1 ]; then ok=$((ok + 1)); echo "$fam: $n_dirs SCRATCH dirs, $n_files files -> $out ($(du -h "$out" | cut -f1)), originals kept"; continue; fi
    rm -rf $dirs
    echo "$fam: $n_dirs directories, $n_files files -> $out ($(du -h "$out" | cut -f1)), originals removed"
done
if [ $SCR = 1 ]; then
    echo "ARCHIVE_SCRATCH_DONE ok=$ok failed=$failed dangling=$dangling"
    [ $failed = 0 ] && [ $dangling = 0 ] || exit 1
fi
