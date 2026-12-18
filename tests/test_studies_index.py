"""tools/studies_index.py (design C3, C5, C6, C11): the session-start index lists the studies with runs not ended (runs.db
by item), the unsent outbox reports and the supervisor heartbeat; --questions prints every open question of the
sections with a marker line holding a hash of the set, as its last line.

  Q1  every bullet of every "questions to Joaquin" field (and the older "open questions to Joaquin"), in file order;
      "none" lists nothing
  Q2  the marker changes when a question is added, removed or reworded; not when sections are reordered or rewrapped
  Q3  the marker is the last line --questions prints (what the turn-end check compares)
  I1  runs not ended are listed by item, ended ones are not; an item with no section says so
  I2  unsent outbox reports are listed; a stale heartbeat says STALE
  H1  a study held in its section but active in the item ledger, or the reverse, is flagged; agreeing ones, done
      items and sections with no item are not
"""
import _tmpdir  # noqa: F401
import os, sqlite3, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import studies_index as si  # noqa: E402

DOC = """# Studies

## a: study a

- status: running
- questions to Joaquin:
  - (2026-12-15) Scope: first question?
  - (2026-12-16) Second question,
    wrapped onto a second line?
- checks: none

## b: study b

- status: held
- questions to Joaquin: none

## c: study c

- status: running
- open questions to Joaquin:
  - (2026-12-01) Old-style field question?
- next steps:
  - [1] something (ready)
"""


def test_q1_questions():
    qs = si.open_questions(DOC)
    assert qs == [("a", "(2026-12-15) Scope: first question?"),
                  ("a", "(2026-12-16) Second question, wrapped onto a second line?"),
                  ("c", "(2026-12-01) Old-style field question?")], qs


def test_q2_hash():
    h = si.marker(si.open_questions(DOC))
    head, *secs = DOC.split("\n## ")
    reordered = head + "\n## " + "\n## ".join(s.rstrip("\n") + "\n" for s in (secs[2], secs[0], secs[1]))
    assert [s for s, _ in si.sections(reordered)] == ["c", "a", "b"]
    assert si.marker(si.open_questions(reordered)) == h
    assert si.marker(si.open_questions(DOC.replace("first question?", "first  question?"))) == h
    assert si.marker(si.open_questions(DOC.replace("first question?", "first question, reworded?"))) != h
    assert si.marker(si.open_questions(DOC.replace("  - (2026-12-01) Old-style field question?\n", ""))) != h
    assert si.marker(si.open_questions(DOC.replace("- questions to Joaquin: none",
                                                   "- questions to Joaquin:\n  - (2026-12-18) New?"))) != h


def test_q3_marker_last_line():
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as f:
        f.write(DOC)
    out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "studies_index.py"), "--questions", f.name],
                         capture_output=True, text=True, check=True).stdout
    lines = [l for l in out.splitlines() if l.strip()]
    assert lines[-1] == si.marker(si.open_questions(DOC)) and lines[0].startswith("1. (a) (2026-12-15)"), out
    assert len(lines) == 4


def test_i1_i2_index():
    d = tempfile.mkdtemp()
    db = os.path.join(d, "runs.db")
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE runs (id TEXT, project TEXT, item TEXT, state TEXT, submitted INTEGER)")
    now = int(time.time())
    c.executemany("INSERT INTO runs VALUES (?,?,?,?,?)", [
        ("r1", "FA", "a", "RUNNING", now - 3600), ("r2", "FA", "a", "PENDING", now - 600),
        ("r3", "FA", "a", "COMPLETED", now - 7200), ("r4", "FA", "zz_item", "PENDING", now),
        ("r5", "FA", "b", "FAILED", now), ("r6", "other", "b", "RUNNING", now)])
    c.commit()
    hb = os.path.join(d, "hb")
    open(hb, "w").write(str(now - 5 * 3600))
    md = os.path.join(d, "S.md")
    open(md, "w").write(DOC)
    env = dict(os.environ, STUDIES_RUNS_DB=db, STUDIES_HEARTBEAT=hb,
               STUDIES_OUTBOX_CMD="echo '12345678 [abc] held from a0000000000000001 at 2026-12-18T10:00:00Z: report'")
    out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "studies_index.py"), md], env=env,
                         capture_output=True, text=True, check=True).stdout
    assert "  a: 2 run(s) not ended (PENDING 1, RUNNING 1)" in out, out
    assert "zz_item (no section): 1 run(s)" in out and "  b:" not in out.split("runs not ended")[1], out
    assert "[abc] held from a0000000000000001" in out, out
    assert "supervisor: STALE" in out, out


def test_h1_holds_that_disagree():
    d = tempfile.mkdtemp()
    db = os.path.join(d, "runs.db")
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE items (project TEXT, id TEXT, status TEXT)")
    c.executemany("INSERT INTO items VALUES ('FA',?,?)", [("a", "held"), ("b", "active"), ("c", "active"),
                                                          ("d", "done"), ("e", "held")])
    c.commit()
    doc = DOC + "\n## d: done one\n\n- status: running\n\n## e: agrees\n\n- status: held (D1)\n\n## f: no item\n\n- status: held\n"
    os.environ["STUDIES_RUNS_DB"] = db
    try:
        import importlib
        lines = importlib.reload(si).hold_mismatches(doc)
    finally:
        del os.environ["STUDIES_RUNS_DB"]
        importlib.reload(si)
    assert len(lines) == 2, lines
    assert lines[0].startswith("  a: STUDIES.md status 'running' but site item 'held'")
    assert lines[1].startswith("  b: STUDIES.md status 'held' but site item 'active'")
