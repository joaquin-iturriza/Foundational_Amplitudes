#!/usr/bin/env python3
"""Old -> new commit ids after a history rewrite (plan kit_benchmark step 30: git filter-repo removing the two-loop
leak of 140e31a0e). The map is filter-repo's commit-map (`<old> <new>` per line, a header line, 40-hex ids).

    python3 tools/sha_remap.py scan  <commit-map> <file>...   every reference to a rewritten commit: file:line old new
    python3 tools/sha_remap.py apply <commit-map> <file>...   rewrite them in place (same prefix length), print counts
    python3 tools/sha_remap.py db    <commit-map> <runs.db>   [--apply] the runs table's commit_sha column
    python3 tools/sha_remap.py check <commit-map> <repo>      every new id of the map exists in <repo>

A reference is a hex token of 7 to 40 characters that is the prefix of exactly one rewritten old commit. A token that
prefixes two old commits is refused (listed as AMBIGUOUS, never rewritten); a token inside a run id (FA-<site>-<hex>,
ccj_<hex>) or a longer word is not a reference. A commit the rewrite left unchanged (old == new) is not mapped.
"""
import bisect, re, sqlite3, sys

TOKEN = re.compile(r"(?<![0-9A-Za-z_-])([0-9a-f]{7,40})(?![0-9A-Za-z_])")
RUN_ID = re.compile(r"(?:FA-[a-z]+-|ccj_)$")


def load(path):
    """{old: new} of the commits whose id changed."""
    m = {}
    for l in open(path):
        p = l.split()
        if len(p) == 2 and len(p[0]) == 40 and p[0] != p[1] and set(p[0]) <= set("0123456789abcdef"):
            m[p[0]] = p[1]
    return m


class Remap:
    def __init__(self, m):
        self.m, self.keys = m, sorted(m)

    def lookup(self, tok):
        """(new id cut to len(tok), None) for a unique rewritten prefix, (None, 'AMBIGUOUS') for two, (None, None)."""
        i = bisect.bisect_left(self.keys, tok)
        hits = []
        while i < len(self.keys) and self.keys[i].startswith(tok) and len(hits) < 2:
            hits.append(self.keys[i])
            i += 1
        if len(hits) == 1:
            return self.m[hits[0]][:len(tok)], None
        return None, ("AMBIGUOUS" if hits else None)

    def refs(self, text):
        """(line no, start, end, old token, new token or None, note) of each reference in `text`."""
        out = []
        for n, line in enumerate(text.split("\n"), 1):
            for mt in TOKEN.finditer(line):
                if RUN_ID.search(line[max(0, mt.start() - 40):mt.start()]):   # a window: the whole prefix made long lines quadratic
                    continue
                new, note = self.lookup(mt.group(1))
                if new or note:
                    out.append((n, mt.start(), mt.end(), mt.group(1), new, note))
        return out

    def apply(self, text):
        """`text` with every unique reference rewritten; (new text, count, ambiguous count)."""
        lines, k, amb = text.split("\n"), 0, 0
        for n, a, b, old, new, note in reversed(self.refs(text)):
            if new:
                lines[n - 1] = lines[n - 1][:a] + new + lines[n - 1][b:]
                k += 1
            else:
                amb += 1
        return "\n".join(lines), k, amb


def main(argv):
    cmd, mp, rest = argv[0], argv[1], argv[2:]
    r = Remap(load(mp))
    if cmd in ("scan", "apply"):
        tot = 0
        for f in rest:
            t = open(f, errors="surrogateescape").read()
            if cmd == "scan":
                for n, _, _, old, new, note in r.refs(t):
                    print("%s:%d\t%s\t%s" % (f, n, old, new or note))
            else:
                t2, k, amb = r.apply(t)
                if k:
                    open(f, "w", errors="surrogateescape").write(t2)
                print("%s\t%d rewritten\t%d ambiguous" % (f, k, amb))
                tot += amb
        return 1 if tot else 0
    if cmd == "db":
        c = sqlite3.connect(rest[0])
        rows = c.execute("SELECT id, commit_sha FROM runs WHERE commit_sha IS NOT NULL AND commit_sha != ''").fetchall()
        ch = [(rid, s, r.lookup(s)[0]) for rid, s in rows if TOKEN.fullmatch(s or "") and r.lookup(s)[0]]
        for rid, s, new in ch:
            print("%s\t%s\t%s" % (rid, s, new))
        if "--apply" in rest:
            c.executemany("UPDATE runs SET commit_sha = ? WHERE id = ?", [(new, rid) for rid, _, new in ch])
            c.commit()
        print("runs: %d of %d rows reference a rewritten commit" % (len(ch), len(rows)), file=sys.stderr)
        return 0
    if cmd == "check":
        import subprocess
        news = "\n".join(r.m.values()) + "\n"
        out = subprocess.run(["git", "-C", rest[0], "cat-file", "--batch-check"], input=news, capture_output=True,
                             text=True).stdout
        bad = [l for l in out.splitlines() if l.endswith("missing")]
        print("%d new ids, %d missing" % (len(r.m), len(bad)))
        return 1 if bad else 0
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) if len(sys.argv) > 2 else __doc__)
