"""Digest of the files a site copy moved, to show the copy byte-identical to its audited source.

    python tools/copy_digest.py digest <root> <list.txt> <out.json>   # on each site: {path: [bytes, md5]}
    python tools/copy_digest.py compare <src.json> <dst.json>         # locally: missing / differing files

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


if __name__ == "__main__":
    if sys.argv[1] == "digest":
        digest(*sys.argv[2:5])
    else:
        sys.exit(compare(*sys.argv[2:4]))
