"""Digest of the files a site copy moved, to show the copy byte-identical to its audited source.

    python tools/copy_digest.py digest <root> <list.txt> <out.json>   # on each site: {path: [bytes, md5]}
    python tools/copy_digest.py compare <src.json> <dst.json>         # locally: missing / differing files
    python tools/copy_digest.py restamp <root> <src.json>             # at the destination: carry the audit stamps over

restamp: a pool's audit stamp (tools/audit_pools.stamp_key) holds its mtime, which a copy changes, so every copied pool
reads "changed since its audit". A pool whose whole bytes (md5) and whose stamp file are identical to the source's digest,
read now at the destination, is the audited pool: its stamp is rewritten with this copy's key, and records the md5 it was carried over on.

<list.txt> holds one path per line, relative to <root> (the --from-file list given to `site copy`).
compare exits 1 when any file of the source is missing or differs at the destination.
"""
import hashlib
import json
import os
import sys


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def digest(root, listfile, out):
    paths = [p.strip() for p in open(listfile) if p.strip()]
    got = {}
    for p in paths:
        full = os.path.join(root, p)
        got[p] = [os.path.getsize(full), md5(full)] if os.path.isfile(full) else None
    json.dump(got, open(out, "w"))
    print(f"DIGEST {len(paths)} listed, {sum(v is None for v in got.values())} absent -> {out}")


def compare(src, dst):
    a, b = json.load(open(src)), json.load(open(dst))
    absent_src = [p for p, v in a.items() if v is None]
    missing = [p for p, v in a.items() if v is not None and b.get(p) is None]
    differ = [p for p, v in a.items() if v is not None and b.get(p) not in (None, v)]
    print(f"COMPARE {len(a)} listed: {len(a) - len(absent_src) - len(missing) - len(differ)} identical, "
          f"{len(missing)} missing at destination, {len(differ)} differ, {len(absent_src)} absent at source")
    for p in (missing + differ)[:20]:
        print("  ", p, a[p], b.get(p))
    return 1 if missing or differ else 0


def restamp(root, src):
    sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    os.path.dirname(os.path.abspath(__file__))]
    from audit_pools import stamp_key
    a = json.load(open(src))
    n = current = differ = unlisted = 0
    for p, v in a.items():
        if not p.endswith(".npy"):
            continue
        st = p + ".audit.json"
        full, fst = os.path.join(root, p), os.path.join(root, p + ".audit.json")
        if a.get(st) is None or v is None:
            unlisted += 1; continue
        if not (os.path.isfile(full) and os.path.isfile(fst)):
            differ += 1; continue
        s = json.load(open(fst))
        key = stamp_key(full)
        if s.get("key") == key:
            current += 1; continue
        # md5 read now, not from a digest: bytes changed after any earlier digest are never vouched for
        if md5(fst) != a[st][1] or md5(full) != v[1] or not s.get("key") \
                or s["key"]["identity"] != key["identity"] or s["key"]["alphas"] != key["alphas"]:
            differ += 1; continue
        s["key"], s["carried_by_md5"] = key, v[1]
        json.dump(s, open(fst + ".tmp", "w"))
        os.replace(fst + ".tmp", fst)   # a gate() reading at that moment never sees a half-written stamp
        n += 1
    print(f"RESTAMP {n} stamps carried over, {current} already current, {differ} not identical to the source "
          f"(left as they are), {unlisted} pools without a listed stamp at the source")


if __name__ == "__main__":
    if sys.argv[1] == "digest":
        digest(*sys.argv[2:5])
    elif sys.argv[1] == "restamp":
        restamp(*sys.argv[2:4])
    else:
        sys.exit(compare(*sys.argv[2:4]))
