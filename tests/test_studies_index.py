"""tools/studies_index.py (design C3, C5, C6, C11): the session-start index lists the studies with runs not ended (runs.db
by item), the unsent outbox reports and the supervisor heartbeat; --questions prints every open question of the
sections, its text only.

  Q1  every bullet of every "questions to Joaquin" field (and the older "open questions to Joaquin"), in file order;
      "none" lists nothing
  Q2  a question's indented sub-bullets ("- why his:", "- details:") and their continuations are not the question
  Q3  --questions prints the questions numbered, nothing else
  I1  runs not ended are listed by item, ended ones are not; an item with no section says so
  I2  unsent outbox reports are listed; a stale heartbeat says STALE
  H1  a study held in its section but active in the item ledger, or the reverse, is flagged; agreeing ones, done
      items and sections with no item are not
  W2  (design H11, H5 review) a not-done section with no item, and one whose item has a --match but no `- runs:` line,
      are listed; done sections and an item with no --match are not; a told line in a done section says so; a runs
      line with no worker named in its in flight field says so; the three section parsers (this one,
      sweep/prune.py sections_text, tools/repo_hygiene.py in_flight_ids) agree on headings and on "Done"
"""
import _tmpdir  # noqa: F401
import json, os, sqlite3, subprocess, sys, tempfile, time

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
    - why his: the record,
      continued here.
    - details: more record.
  - (2026-12-17) Third?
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


def test_q1_q2_questions():
    qs = si.open_questions(DOC)
    assert qs == [("a", "(2026-12-15) Scope: first question?"),
                  ("a", "(2026-12-16) Second question, wrapped onto a second line?"),
                  ("a", "(2026-12-17) Third?"),
                  ("c", "(2026-12-01) Old-style field question?")], qs


def test_q3_prints_questions_only():
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as f:
        f.write(DOC)
    out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "studies_index.py"), "--questions", f.name],
                         capture_output=True, text=True, check=True).stdout
    lines = [l for l in out.splitlines() if l.strip()]
    assert len(lines) == 4 and lines[0].startswith("1. (a) (2026-12-15)") and lines[-1].startswith("4. (c)"), out
    assert "why his" not in out and "record" not in out


def test_i1_i2_index():
    d = tempfile.mkdtemp()
    db = os.path.join(d, "runs.db")
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE runs (id TEXT, project TEXT, item TEXT, state TEXT, submitted INTEGER, sched_id TEXT)")
    c.execute("CREATE TABLE events (id INTEGER, project TEXT, kind TEXT, key TEXT, acked INTEGER)")
    now = int(time.time())
    c.executemany("INSERT INTO runs VALUES (?,?,?,?,?,'1')", [
        ("r1", "FA", "a", "RUNNING", now - 3600), ("r2", "FA", "a", "PENDING", now - 600),
        ("r3", "FA", "a", "COMPLETED", now - 7200), ("r4", "FA", "zz_item", "PENDING", now),
        ("r5", "FA", "b", "FAILED", now), ("r6", "other", "b", "RUNNING", now)])
    c.commit()
    hb = os.path.join(d, "hb")
    open(hb, "w").write(str(now - 5 * 3600))
    md = os.path.join(d, "S.md")
    open(md, "w").write(DOC)
    env = dict(os.environ, STUDIES_RUNS_DB=db, STUDIES_HEARTBEAT=hb, NW_RUNS_DB=db, NW_TRANSCRIPTS=d, NW_PROC=d,
               NW_TOLD=os.path.join(d, "told.json"),
               STUDIES_OUTBOX_CMD="echo '12345678 [abc] held from a0000000000000001 at 2026-12-18T10:00:00Z: report'")
    out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "studies_index.py"), md], env=env,
                         capture_output=True, text=True, check=True).stdout
    assert "  a (its section's in flight names no worker): 2 run(s) not ended (PENDING 1, RUNNING 1)" in out, out
    open(md, "w").write(DOC.replace("## a: study a\n\n", "## a: study a\n\n- in flight: worker a0123456789abcdef, "
                                                       "its site wait\n"))
    out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "studies_index.py"), md], env=env,
                         capture_output=True, text=True, check=True).stdout
    assert "  a: 2 run(s) not ended (PENDING 1, RUNNING 1)" in out, out     # a worker named: no note
    assert "zz_item (no section): 1 run(s)" in out and "  b:" not in out.split("runs not ended")[1], out
    assert "[abc] held from a0000000000000001" in out, out
    assert "supervisor: STALE" in out, out
    assert "  a: no live worker, 2 run(s) not ended wait with nobody" in out and "needs_worker.py failed" not in out, out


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
    assert len(lines) == 3, lines
    assert lines[0].startswith("  a: STUDIES.md status 'running' but site item 'held'")
    assert lines[1].startswith("  b: STUDIES.md status 'held' but site item 'active'")
    assert lines[2].startswith("  d: STUDIES.md status 'running' but site item 'done'")   # design H7


# ------------------------------------------------------------------ design H2-H7: what the index adds
H_DOC = """# Studies

## a: study a

- status: running
- folder: analysis/a/
- at once: "I need the figures quickly" (2026-12-18)
- next steps:
  - [1] send the curves (ready) told Joaquin 2026-12-18: "I'll send you the curves"
  - [2] the cut (ready) told Joaquin 2026-12-16: "I'll redo the cut"

## b: study b

- status: done
- folder: none yet

## c: study c

- status: done
- folder: analysis/c/
- next steps:
  - [1] reads item named_in_step

## d: study d

- status: held
"""


def _hworld(d):
    db = os.path.join(d, "runs.db")
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE runs (id TEXT, project TEXT, item TEXT, state TEXT, submitted INTEGER, site TEXT)")
    c.execute("INSERT INTO runs VALUES ('r', 'FA', 'a', 'COMPLETED', 1, 'ccin2p3')")
    c.execute("CREATE TABLE items (project TEXT, id TEXT, status TEXT)")
    c.executemany("INSERT INTO items VALUES ('FA',?,?)", [("a", "active"), ("orphan_x", "held"),
                                                          ("named_in_step", "active"), ("gone", "done")])
    c.execute("CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, project TEXT, item TEXT, "
              "kind TEXT, key TEXT, msg TEXT, acked INTEGER, ack_note TEXT, mute_until INTEGER)")
    c.executemany("INSERT INTO events (project, kind, key, msg, acked) VALUES (?,?,?,?,?)", [
        (None, "GUARD", "g", "a guard misfired", None), ("FA", "MAINTAIN", "m", "prune exited 255", None),
        ("FA", "ALERT", "site-down:ccin2p3", "ccin2p3 did not answer two passes", None),
        ("FA", "ALERT", "queue:q1:blocked", "no workers", None), ("FA", "ALERT", "x", "acked one", 1),
        ("other", "ALERT", "y", "another project", None), ("FA", "RUN", "r:FAILED", "a run", None)])
    c.execute("CREATE TABLE decisions (id TEXT, project TEXT, note TEXT, quote TEXT, recorded INTEGER, in_force INTEGER)")
    c.executemany("INSERT INTO decisions VALUES (?,?,?,?,1,?)", [
        ("D99901", "FA", "sets data.x", "no row yet", 1), ("D964", "FA", "sets data.target_loop_subtract", "in the table", 1),
        ("D99902", "FA", "sets none", "one figure", 1), ("D99903", "FA", "sets data.x", "no longer in force", 0),
        ("D99904", "FA", None, "older", 1)])
    c.commit()
    log = os.path.join(d, "log.txt")
    t = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 60))
    open(log, "w").write("==== %s | session s | typed | key k1\n-- answers (x):\nx\n-- Joaquin:\nSwitch the g guard off "
                         "for the week, it refuses every figure commit.\n\n" % t)
    dis = os.path.join(d, "disabled.json")
    json.dump({"g.py": {"why": "his request", "words": "Switch the g guard off for the week, it refuses every",
                        "words_key": "k1"},
               "h.py": {"why": "by hand"},
               "l.py@main": {"why": "loop", "expires": "2026-12-18T15:00:00+00:00"}}, open(dis, "w"))
    off = os.path.join(d, "supervisor_off")
    json.dump({"key": "kz", "words": "words nobody typed into the log at any time at all"}, open(off, "w"))
    md = os.path.join(d, "S.md")
    open(md, "w").write(H_DOC)
    return dict(os.environ, STUDIES_RUNS_DB=db, WORDS_LOG=log, STUDIES_DISABLED=dis, STUDIES_SUPERVISOR_OFF=off,
                STUDIES_HEARTBEAT=os.path.join(d, "hb"), STUDIES_OUTBOX_CMD="true"), md


def test_h_index_lines():
    import json as _j  # noqa: F401
    d = tempfile.mkdtemp()
    env, md = _hworld(d)
    out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "studies_index.py"), md], env=env,
                         capture_output=True, text=True, check=True).stdout
    # H7: done sections as one count line, not one line each
    assert "  a: running" in out and "  b: done" not in out and "2 done section(s)" in out, out
    # H2: GUARD (no project) and MAINTAIN each, ALERTs by site with a "no site" group; acked, other project, RUN not
    assert "E1 GUARD g: a guard misfired" in out and "E2 MAINTAIN m" in out
    assert "ALERT ccin2p3: 1 open" in out and "ALERT no site: 1 open" in out
    assert "acked one" not in out and "another project" not in out and "a run" not in out
    # [63]: a decision recorded as setting a key that config/decided.yaml does not cite, and only that one
    assert 'D99901 sets data.x: "no row yet"' in out
    assert not any(q in out for q in ("in the table", "one figure", "no longer in force", "older\""))
    # H3: every disabled.json entry, his words checked against the log
    assert 'g.py' in out and 'his words "Switch the g guard off' in out
    assert "h.py" in out and "not his words" in out.split("h.py", 1)[1].splitlines()[0]
    assert "l.py@main" in out and "expires 2026-12-18T15:00:00+00:00" in out
    assert "supervisor check OFF but NOT honoured" in out
    # H4, H5: at-once and told lines (oldest first)
    assert 'a: at once: "I need the figures quickly" (2026-12-18)' in out
    told = [l for l in out.splitlines() if "told Joaquin 20" in l]
    assert len(told) == 2 and "2026-12-16" in told[0] and "2026-12-18" in told[1], told
    # H7: an active or held item no section names; one named in a step is not an orphan
    assert "  orphan_x (held)" in out and "named_in_step (" not in out and "gone" not in out
    # H6: the sections with no folder line
    assert "Sections with no `- folder:` line (1" in out and ": d" in out.split("no `- folder:` line")[1]


def test_h7_reopened_section_with_done_item_flagged_and_waits_from_next_steps_only():
    d = tempfile.mkdtemp()
    db = os.path.join(d, "runs.db")
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE items (project TEXT, id TEXT, status TEXT)")
    c.execute("INSERT INTO items VALUES ('FA', 'r', 'done')")
    c.commit()
    doc = ("## r: reopened\n\n- status: running (H7)\n- next steps:\n  - [1] x (waits on Joaquin: q)\n"
           "- plan's last steps (history, the study is done):\n  - [1] old (ready)\n")
    os.environ["STUDIES_RUNS_DB"] = db
    try:
        import importlib
        m = importlib.reload(si)
        lines, idx = m.hold_mismatches(doc), m.index(doc)
    finally:
        del os.environ["STUDIES_RUNS_DB"]
        importlib.reload(si)
    assert len(lines) == 1 and "site item 'done'" in lines[0]
    assert idx == ["r: running (H7) | waits on Joaquin: q"], idx


# ------------------------------------------------------------------ W2: field gaps, told lines in done sections, parsers
W_DOC = """# Studies

## a: has item, no runs line

- status: running
- next steps:
  - [1] x (ready) told Joaquin 2026-12-17: "I'll do x"

## b: has item and runs line

- status: held
- runs: b_*

## c: no item

- status: not started

## d: item without --match

- status:running

## e: Done in capitals, no space, no item

- status:Done (2026-12-18)
- next steps:
  - [1] y (ready) told Joaquin 2026-12-16: "I'll do y"

## f: an inner heading

## notes inside f
- status: held
- in flight: worker a0123456789abcdef
"""


def test_w2_field_gaps_and_told_in_done():
    d = tempfile.mkdtemp()
    db = os.path.join(d, "runs.db")
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE items (project TEXT, id TEXT, status TEXT, match TEXT)")
    c.executemany("INSERT INTO items VALUES ('FA',?,?,?)", [("a", "active", "a_*"), ("b", "held", "b_*"),
                                                            ("d", "active", ""), ("f", "held", "f_*")])
    c.commit()
    os.environ["STUDIES_RUNS_DB"] = db
    try:
        import importlib
        m = importlib.reload(si)
        no_item, no_runs = m.field_gaps(W_DOC)
        told = m.told_lines(W_DOC)
    finally:
        del os.environ["STUDIES_RUNS_DB"]
        importlib.reload(si)
    assert no_item == ["c"], no_item                      # e is done ("Done" folded), d has an item
    assert no_runs == ["a", "f"], no_runs                 # d's item has no --match; b has its line
    assert "e (section done)" in told[0] and "a: " in told[1], told


def test_w2_three_section_parsers_agree():
    sys.path.insert(0, os.path.join(ROOT, "sweep"))
    try:
        import prune
    finally:
        sys.path.pop(0)
    path = os.path.join(tempfile.mkdtemp(), "S.md")
    open(path, "w").write(W_DOC)
    os.environ["HYGIENE_STUDIES"] = path
    try:
        import importlib, repo_hygiene
        flight = importlib.reload(repo_hygiene).in_flight_ids()
    finally:
        del os.environ["HYGIENE_STUDIES"]
    ours = {h: si.is_done(sec) for h, sec in si.sections(W_DOC)}
    theirs = {h: v["done"] for h, v in prune.sections_text(W_DOC).items()}
    assert ours == theirs == {"a": False, "b": False, "c": False, "d": False, "e": True, "f": False}, (ours, theirs)
    assert flight == {"a0123456789abcdef": "f"}, flight
