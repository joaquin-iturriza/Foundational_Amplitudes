#!/bin/bash
#SBATCH --job-name=cc_move
#SBATCH --cpus-per-task=2
#SBATCH --time=04:00:00
#SBATCH --output=cc_move_%j.out
#SBATCH --error=cc_move_%j.out
#
# CPU only. Moves finished run families off CC to another site (Joaquin 2026-12-03: "Move whatever you need to move
# from CC to somewhere where the is space, I don't care"; catalog_case: room for the memmap caches), in three steps:
#   src <fam>...      on CC: list every regular file of runs/<fam> and digest it (size, md5) -> $SCRATCH/zz_ccmove/src.json
#   srcsel <days>     the same over the run dirs tools/cc_move_select.py picks (finished: older than <days>)
#   split <inodes>    on CC: this move in two (tags <tag>s, <tag>e), the first fitting an inode-capped destination
#   gone              on CC: drop from src.json the files removed at the source since the digest (gone.txt)
#   pack <n>          on CC: list.txt into n checked tar archives (pack/), for a destination that drops small-file creates
#   dst <root>        on the destination, after `site copy` put the families under <root> and src.json in $SCRATCH/zz_ccmove/:
#                     digest the same files there -> $SCRATCH/zz_ccmove/dst.json
#   delete            on CC, with dst.json copied back to $SCRATCH/zz_ccmove/dst_remote/: compare (every file present and
#                     identical, else stop), check each file still has the size it was digested at, write the manifest
#                     $SCRATCH/zz_ccmove/deleted.tsv (bytes, path), then delete the files and the empty dirs
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
set -euo pipefail
# CCMOVE_TAG (env) names a separate move: its files in $SCRATCH/zz_ccmove_<tag> (none: $SCRATCH/zz_ccmove, the first move)
O="$SCRATCH/zz_ccmove${CCMOVE_TAG:+_$CCMOVE_TAG}"; mkdir -p "$O"
mode=$1; shift
case $mode in
  src)
    (cd runs && find "$@" -type f) > "$O/list.txt"
    echo "files $(wc -l < "$O/list.txt"); not regular files (left in place): $(cd runs && find "$@" ! -type f ! -type d | wc -l)"
    python tools/copy_digest.py digest "$PROJECT_DIR/runs" "$O/list.txt" "$O/src.json" ;;
  srcsel)   # the run dirs tools/cc_move_select.py picks (older than $1 days, no parent, no live job)
    python tools/cc_move_select.py --days "$1" > "$O/dirs.txt"
    (cd runs && tr '\n' '\0' < "$O/dirs.txt" | xargs -0 -r -I{} find {} -type f | sort -u) > "$O/list.txt"
    echo "files $(wc -l < "$O/list.txt")"
    python tools/copy_digest.py digest "$PROJECT_DIR/runs" "$O/list.txt" "$O/src.json" ;;
  split)    # $O's move in two: ${O}s, the families with most bytes per inode up to $1 inodes (an inode-capped
            # destination: Jean Zay STORE), and ${O}e, the rest; each a move of its own (src.json, list.txt)
    python - "$O" "$1" <<'EOF'
import collections, json, os, sys
o, cap = sys.argv[1], int(sys.argv[2])
src = json.load(open(o + "/src.json"))
b, files, dirs = collections.Counter(), collections.Counter(), collections.defaultdict(set)
for p, (x, _) in src.items():
    q = p.split("/"); b[q[0]] += x; files[q[0]] += 1
    dirs[q[0]].update("/".join(q[:i]) for i in range(1, len(q)))
ino = lambda f: files[f] + len(dirs[f])
s, n = set(), 0
for f in sorted(b, key=lambda f: -b[f] / ino(f)):
    if n + ino(f) > cap:
        break
    s.add(f); n += ino(f)
for tag, keep in (("s", lambda f: f in s), ("e", lambda f: f not in s)):
    sub = {p: v for p, v in src.items() if keep(p.split("/")[0])}
    os.makedirs(o + tag, exist_ok=True)
    json.dump(sub, open(o + tag + "/src.json", "w"))
    open(o + tag + "/list.txt", "w").write("".join(p + "\n" for p in sorted(sub)))
    print("SPLIT %s files %d GiB %.2f" % (o + tag, len(sub), sum(v[0] for v in sub.values()) / 2**30))
EOF
    ;;
  gone)     # files of src.json removed at the source since the digest (another job's prune): dropped from the move,
            # listed in $O/gone.txt; a file whose size changed stops it
    python - "$O" <<'EOF'
import json, os, sys
o = sys.argv[1]; root = os.path.join(os.environ["PROJECT_DIR"], "runs")
src = json.load(open(o + "/src.json"))
gone = [p for p in src if not os.path.isfile(os.path.join(root, p))]
changed = [p for p, (b, _) in src.items() if p not in gone and os.path.getsize(os.path.join(root, p)) != b]
assert not changed, "changed since digested: %d, e.g. %s" % (len(changed), changed[:5])
open(o + "/gone.txt", "a").write("".join(p + "\n" for p in gone))
for p in gone:
    del src[p]
json.dump(src, open(o + "/src.json.tmp", "w")); os.replace(o + "/src.json.tmp", o + "/src.json")
print("GONE %d dropped (%s), %d left" % (len(gone), sorted({p.split("/")[0] for p in gone})[:20], len(src)))
EOF
    ;;
  pack)     # for many small files a destination filesystem will not take one by one (EOS FUSE drops creates,
            # 2026-12-04): $O/list.txt into $1 tar archives $O/pack/part_<k>.tar, each member read back from its
            # archive and its md5 checked against src.json; archive md5s in $O/pack/md5.txt (compared at the
            # destination after `site copy`); the members' digest is $O/pack/members.json, the dst.json of `delete`
    mkdir -p "$O/pack"; rm -f "$O"/pack/part_*
    split -n "l/$1" -d -a 2 "$O/list.txt" "$O/pack/part_"
    for l in "$O"/pack/part_??; do tar -C runs -cf "$l.tar" -T "$l"; rm "$l"; done
    python - "$O" <<'EOF'
import glob, hashlib, json, sys, tarfile
o = sys.argv[1]
src, got = json.load(open(o + "/src.json")), {}
for t in sorted(glob.glob(o + "/pack/part_*.tar")):
    with tarfile.open(t) as tf:
        for m in tf:
            if m.isfile():
                got[m.name] = [m.size, hashlib.md5(tf.extractfile(m).read()).hexdigest()]
bad = [p for p, v in src.items() if got.get(p) != v]
assert not bad, "archive differs from src.json: %d, e.g. %s" % (len(bad), bad[:5])
json.dump(got, open(o + "/pack/members.json", "w"))
print("PACK %d members identical to src.json" % len(got))
EOF
    (cd "$O/pack" && md5sum part_*.tar > md5.txt && cat md5.txt) ;;
  dst)
    python -c "import json,sys; print('\n'.join(json.load(open(sys.argv[1]))))" "$O/src.json" > "$O/list_dst.txt"
    python tools/copy_digest.py digest "$1" "$O/list_dst.txt" "$O/dst.json" ;;
  delete)
    python tools/copy_digest.py compare "$O/src.json" "$O/dst_remote/dst.json"
    python - "$O" <<'EOF'
import json, os, sys
o = sys.argv[1]
src = json.load(open(o + "/src.json"))
root = os.path.join(os.environ["PROJECT_DIR"], "runs")
changed = [p for p, (b, _) in src.items() if os.path.getsize(os.path.join(root, p)) != b]
assert not changed, "changed since digested: %s" % changed[:5]
with open(o + "/deleted.tsv.tmp", "w") as f:
    for p, (b, _) in src.items():
        f.write("%d\t%s\n" % (b, os.path.join(root, p)))
os.replace(o + "/deleted.tsv.tmp", o + "/deleted.tsv")
for p in src:
    os.remove(os.path.join(root, p))
print("MOVED_DELETED files %d GiB %.2f" % (len(src), sum(b for b, _ in src.values()) / 2**30))
EOF
    for fam in $(cut -d/ -f1 "$O/list.txt" | sort -u); do find "runs/$fam" -depth -type d -empty -delete || true; done
    df -B1G "$SCRATCH" | tail -1 ;;
esac
echo CC_MOVE_DONE
