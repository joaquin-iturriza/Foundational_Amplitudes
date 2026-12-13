#!/usr/bin/env python3
"""tools/sha_remap.py: a rewritten commit's id is rewritten at its own prefix length, wherever it is cited; run ids,
unmapped and unchanged commits are left alone; an ambiguous prefix is refused. Run: python3 tests/test_sha_remap.py"""
import os, sqlite3, sys, tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import sha_remap as sr  # noqa: E402

A, A2 = "140e31a0e" + "1" * 31, "aaaaaaaaa" + "2" * 31
B, B2 = "7113f979c" + "3" * 31, "bbbbbbbbb" + "4" * 31
C = "c" * 40                                  # unchanged by the rewrite: not mapped
X1, X2 = "deadbeef1" + "5" * 31, "deadbeef2" + "6" * 31   # share the 8-char prefix deadbeef
MAP = "old new\n%s %s\n%s %s\n%s %s\n%s %s\n%s %s\n" % (A, A2, B, B2, C, C, X1, "e" * 40, X2, "f" * 40)


def _remap():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "commit-map")
    open(p, "w").write(MAP)
    return sr.Remap(sr.load(p)), d, p


def test_prefixes_rewritten_at_their_length():
    r, _, _ = _remap()
    t = "code @140e31a0e and 7113f979c33 and full %s; src: tools/x.py@140e31a\n" % A
    out, k, amb = r.apply(t)
    assert out == "code @aaaaaaaaa and bbbbbbbbb44 and full %s; src: tools/x.py@aaaaaaa\n" % A2, out
    assert (k, amb) == (4, 0)


def test_left_alone():
    r, _, _ = _remap()
    t = ("run FA-ccin2p3-140e31a0 and ccj_140e31a0e12f, unchanged %s, unknown 0123456789ab, word x140e31a0e, six 140e31\n" % C[:9])
    assert r.apply(t) == (t, 0, 0)


def test_ambiguous_refused():
    r, _, _ = _remap()
    out, k, amb = r.apply("see deadbeef and deadbeef1\n")
    assert out == "see deadbeef and eeeeeeeee\n" and (k, amb) == (1, 1)
    assert [x[5] for x in r.refs("deadbeef")] == ["AMBIGUOUS"]


def test_db_and_cli(capsys=None):
    r, d, p = _remap()
    db = os.path.join(d, "runs.db")
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE runs (id TEXT PRIMARY KEY, commit_sha TEXT)")
    c.executemany("INSERT INTO runs VALUES (?, ?)", [("r1", A[:12]), ("r2", C[:12]), ("r3", None)])
    c.commit()
    assert sr.main(["db", p, db, "--apply"]) == 0
    assert dict(sqlite3.connect(db).execute("SELECT id, commit_sha FROM runs")) == {"r1": A2[:12], "r2": C[:12], "r3": None}
    f = os.path.join(d, "plan.yaml")
    open(f, "w").write("@140e31a0e\n")
    assert sr.main(["apply", p, f]) == 0 and open(f).read() == "@aaaaaaaaa\n"


def test_long_line_linear():
    """Replays 2026-12-13: a long one-line file with many hex tokens took hours (the run-id test read the whole prefix)."""
    import time
    r, _, _ = _remap()
    line = " ".join(["FA-ccin2p3-140e31a0", "@140e31a0e", "0123456789ab"] * 20000)
    t = time.time()
    out = r.refs(line)
    assert time.time() - t < 10, time.time() - t
    assert len(out) == 20000 and all(o[3] == "140e31a0e" for o in out)


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
    print("ok")
