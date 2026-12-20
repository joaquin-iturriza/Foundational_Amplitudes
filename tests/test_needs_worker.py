"""tools/needs_worker.py (agent_redesign step 51): a running study with no live worker and work it can do is listed.

  N1  each wait kind: ready, site (down holds / up clears; the site named before the reachability word), runs (named
      ids, the item's runs), own step, another study's step, date (bare deadline, "YYYY-MM-DD:" deadline, a bare date
      before another kind is only when it was written), his answer (question open holds, none open clears), his
      hold, detach, a worker's own step, unreadable
  N2  liveness: a fresh transcript is live; an ended one with nothing pending is not; an ended one whose background
      launch's output file a live process holds is live, one whose process is gone is not; a turn left on a tool
      result is not; a turn waiting on a foreground Agent call is live only while its session is; only study-workers
      count (a repo-reviewer named for the study does not)
  N3  needs(): held / done / not started sections are never listed; a running one with a live worker is not; one with
      no worker and a ready step is, with the newest worker to resume; one with runs not ended and nothing else is;
      a main-session step is listed whatever the worker; two live study-workers are a note
  N4  --new exits 3 for a key not told, 0 once told; the loop replay: told, a worker goes live (the line leaves the
      listing), take, the worker ends leaving the step unchanged: no new key; a changed step text is new again; take (--told) prints a told line
      only as a count, so it never re-orders the same resume
  N5  a garbage sched_id makes a runs wait unreadable; a step with no wait form is unreadable; DONE/READ text is done;
      only the closing parenthesis is the step's wait (before a told line); "held" inside a wait is no hold; every held section is listed with the sentence taken as its hold
  N6  today's STUDIES.md (tests/fixtures/studies_2026-12-20.md) with no live worker: finetune_mechanism and
      kit_benchmark listed; loop_r [16] and finetune_mechanism [1] done; extrap_explain [10] unreadable;
      kit_benchmark [30], hp_defaults [2] (on agent_redesign [38]) and draft_rewrite [3] [4] hold
"""
import _tmpdir  # noqa: F401
import json, os, sqlite3, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
D = tempfile.mkdtemp()
os.environ.update(NW_RUNS_DB=os.path.join(D, "runs.db"), NW_TRANSCRIPTS=os.path.join(D, "tr"),
                  NW_DETACHED=os.path.join(D, "det"), NW_TOLD=os.path.join(D, "told.json"),
                  NW_PROC=os.path.join(D, "proc"), NW_TODAY="2026-12-20T12:00", NW_SESSION="sess")
import needs_worker as nw  # noqa: E402

SESS = os.path.join(D, "tr", "sess", "subagents")
os.makedirs(SESS)
os.makedirs(nw.DETACHED)
os.makedirs(nw.PROC)


def db(runs=(), down=()):
    if os.path.exists(nw.RUNS_DB):
        os.unlink(nw.RUNS_DB)
    c = sqlite3.connect(nw.RUNS_DB)
    c.execute("CREATE TABLE runs (id TEXT, project TEXT, item TEXT, state TEXT, sched_id TEXT)")
    c.execute("CREATE TABLE events (id INTEGER, ts INTEGER, project TEXT, kind TEXT, key TEXT, acked INTEGER)")
    c.executemany("INSERT INTO runs VALUES (?,?,?,?,?)", [(r[0], "FA", r[1], r[2], r[3] if len(r) > 3 else "123")
                                                          for r in runs])
    c.executemany("INSERT INTO events VALUES (1, 0, 'FA', 'ALERT', ?, NULL)", [("site-down:%s" % s,) for s in down])
    c.commit()
    c.close()


def agent(aid, study, records, age=0, atype="study-worker"):
    json.dump({"description": "%s: work" % study, "agentType": atype},
              open(os.path.join(SESS, "agent-%s.meta.json" % aid), "w"))
    f = os.path.join(SESS, "agent-%s.jsonl" % aid)
    with open(f, "w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    t = time.time() - age
    os.utime(f, (t, t))
    return f


END = {"type": "assistant", "message": {"stop_reason": "end_turn", "content": [{"type": "text", "text": "done"}]}}
OPEN = {"type": "assistant", "message": {"stop_reason": "tool_use", "content": [{"type": "tool_use", "name": "Bash",
                                                                                 "id": "t0", "input": {}}]}}


def bg(out):
    """a background launch whose output file is `out`, then an end of turn."""
    return [{"type": "assistant", "timestamp": "2026-12-20T10:00:00Z", "message": {"content": [
        {"type": "tool_use", "name": "Bash", "id": "toolu_w1", "input": {"command": "site wait X",
                                                                          "run_in_background": True}}]}},
            {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "toolu_w1", "content":
                "Command running in background with ID: bw1. Output is being written to: %s" % out}]}}, END]


def proc_holding(pid, out):
    p = os.path.join(nw.PROC, str(pid), "fd")
    os.makedirs(p, exist_ok=True)
    if os.path.lexists(os.path.join(p, "1")):
        os.unlink(os.path.join(p, "1"))
    os.symlink(out, os.path.join(p, "1"))


def sec(name, status, steps, extra=""):
    return "## %s: t\n\n- status: %s\n- in flight:\n- questions to Joaquin:%s\n- next steps:\n%s\n" % (
        name, status, extra, "".join("  - [%s] do it (%s)\n" % s for s in steps))


def cls(wait, text=None, study="s", down=()):
    text = text or sec("s", "running", [("1", wait)])
    return nw.classify(wait, study, dict(nw.sections(text))[study], text, {"down": set(down)})[:2]


def test_n1_wait_kinds():
    db(runs=[("FA-ccin2p3-0000000a", "s", "RUNNING"), ("FA-ccin2p3-0000000b", "s", "COMPLETED")])
    assert cls("ready") == ("ready", False)
    assert cls("waits on 2026-12-18 Jean Zay reachable again", down=["jeanzay"]) == ("site", True)
    assert cls("waits on 2026-12-18 Jean Zay reachable again") == ("site", False)
    # the site named before the reachability word, not one named later in the text
    assert cls("waits on until 2026-12-18T12:00 Jean Zay login works again: then collect CC's trials",
               down=["jeanzay"]) == ("site", True)
    assert cls("waits on FA-ccin2p3-0000000a FA-ccin2p3-0000000b") == ("runs", True)
    assert cls("waits on FA-ccin2p3-0000000b") == ("runs", False)
    assert cls("waits on FA-ccin2p3-0000000c")[0] == "unreadable"
    assert cls("waits on runs") == ("runs", True)
    db()
    assert cls("waits on runs") == ("runs", False)
    two = sec("s", "running", [("1", "waits on [2]"), ("2", "ready")])
    assert cls("waits on [2]", two) == ("step", True)
    done = sec("s", "running", [("1", "waits on step [2]"), ("2", "done abc")])
    assert cls("waits on step [2]", done) == ("step", False)
    cross = sec("s", "running", [("1", "waits on o step 3")]) + sec("o", "running", [("3", "ready")])
    assert cls("waits on o step 3", cross) == ("step", True)
    assert cls("waits on 2026-12-21 weekly rerun") == ("date", True)
    assert cls("waits on 2026-12-19 weekly rerun") == ("date", False)
    assert cls("waits on 2026-12-28: archive them") == ("date", True)
    assert cls("waits on 2026-12-18 the main session's call") == ("main", True)
    q = sec("s", "running", [("1", "waits on Joaquin: the question")], "\n  - (2026-12-18) A question?")
    assert cls("waits on Joaquin: the question", q) == ("joaquin", True)
    assert cls("waits on Joaquin: the question") == ("joaquin", False)
    assert cls("waits on D952 hold in force") == ("hold", True)
    open(os.path.join(nw.DETACHED, "20261220_drv.log"), "w").close()
    assert cls("waits on detach drv") == ("detach", True)
    open(os.path.join(nw.DETACHED, "20261220_drv.log.done"), "w").close()
    assert cls("waits on detach drv") == ("detach", False)
    assert cls("waits on detach nosuch")[0] == "unreadable"
    assert cls("waits on repo-reviewer pass over abc") == ("worker", False)
    assert cls("ready once x gives the list")[0] == "unreadable"
    assert cls("waits on something else") == ("unreadable", True)


def live(aid):
    return nw.agent_live(aid, nw.metas(), nw.open_outputs())


def test_n2_liveness():
    out = os.path.join(D, "tasks", "bw1.output")
    assert live("a" + "1" * 16) is False                                         # no transcript
    agent("a" + "2" * 16, "s", [END], age=10)
    assert live("a" + "2" * 16)                                                  # fresh
    agent("a" + "3" * 16, "s", [END], age=3600)
    assert not live("a" + "3" * 16)                                              # ended, nothing pending
    agent("a" + "4" * 16, "s", bg(out), age=3600)
    proc_holding(4242, out)
    assert live("a" + "4" * 16)                                                  # its wait runs
    os.unlink(os.path.join(nw.PROC, "4242", "fd", "1"))
    assert not live("a" + "4" * 16)                                              # its wait died with the session
    agent("a" + "5" * 16, "s", [OPEN, {"type": "user", "message": {"content": [{"type": "tool_result"}]}}], age=1800)
    assert not live("a" + "5" * 16)                                              # left on a tool result: killed
    child = {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Agent", "id": "t9"}]}}
    agent("a" + "9" * 16, "s", [child], age=3 * 3600)
    main = os.path.join(D, "tr", "sess.jsonl")
    open(main, "w").close()                                                      # its session alive (written now)
    assert live("a" + "9" * 16)
    t = time.time() - 3600
    os.utime(main, (t, t))
    assert not live("a" + "9" * 16)                                              # dead session
    agent("a" + "b" * 16, "s", [END], age=10, atype="repo-reviewer")
    ws = nw.workers("s", sec("s", "running", []), nw.metas())
    assert "a" + "2" * 16 in ws and "a" + "b" * 16 not in ws


def clean():
    for f in os.listdir(SESS):
        os.unlink(os.path.join(SESS, f))


def test_n3_needs():
    clean()
    db()
    text = (sec("h", "held", [("1", "ready")]) + sec("d", "done", [("1", "ready")]) +
            sec("n", "not started", [("1", "ready")]) + sec("w", "running", [("1", "ready")]) +
            sec("x", "running", [("1", "ready")]) + sec("m", "running", [("1", "waits on the main session: send")]))
    agent("a" + "6" * 16, "w", [END], age=10)                   # w has a live worker
    agent("a" + "7" * 16, "x", [END], age=7200)                 # x's worker ended
    r = nw.needs(text)
    started = [l for _, l in r["start"]]
    assert len(started) == 1 and started[0].startswith("x:") and "resume " + "a" + "7" * 16 in started[0], started
    assert [k.split("|")[:2] for k, _ in r["main"]] == [["m", "1"]]
    db(runs=[("FA-ccin2p3-0000000d", "y", "PENDING")])
    r = nw.needs(sec("y", "running", [("1", "waits on runs")]))
    assert [k.split("|")[:2] for k, _ in r["start"]] == [["y", "runs"]]
    agent("a" + "8" * 16, "w", [END], age=5)
    r = nw.needs(sec("w", "running", [("1", "waits on runs")]))
    assert len(r["two"]) == 1 and not r["start"]


def test_n4_new_told_and_loop_replay():
    clean()
    db()
    p = os.path.join(D, "S.md")
    open(p, "w").write(sec("x", "running", [("1", "ready")]))
    if os.path.exists(nw.TOLD):
        os.unlink(nw.TOLD)
    assert nw.main(["--new", p]) == 3
    nw.main(["--told", p])                                      # take
    assert nw.main(["--new", p]) == 0
    agent("a" + "c" * 16, "x", [END], age=5)                    # a worker started for it: the line leaves the listing
    nw.main(["--told", p])                                      # a take while it works
    clean()                                                     # it ended ROUTINE, the step left as it was
    assert nw.main(["--new", p]) == 0                           # not told again: no loop
    open(p, "w").write(sec("x", "running", [("1", "ready, now with a new part")]))
    assert nw.main(["--new", p]) == 3                           # its text changed: new
    import contextlib, io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        nw.main(["--told", p])                                  # take: the changed line in full
    assert "x: no live worker" in buf.getvalue()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        nw.main(["--told", p])                                  # the next take: no resume order again, a count
    assert "x: no live worker" not in buf.getvalue() and "1 line(s) shown at an earlier take" in buf.getvalue()


def test_n5_forms():
    db(runs=[("FA-jeanzay-0000000e", "s", "UNKNOWN", "gzip: stdin: not in gzip format")])
    assert cls("waits on runs")[0] == "unreadable"
    assert cls("waits on FA-jeanzay-0000000e")[0] == "unreadable"
    db()
    t = sec("s", "running", []) .replace("- next steps:\n", "- next steps:\n  - [1] no form here\n"
                                         "  - [2] DONE 2026-12-18 it\n  - [3] READ 2026-12-19 x\n"
                                         "  - [4] a (ready) b (waits on 2027-01-05: later)\n"
                                         "  - [5] a note (ready: x) then more text\n"
                                         "  - [6] x (waits on runs) told Joaquin 2026-12-20: \"I will\"\n")
    s_ = dict(nw.sections(t))["s"]
    st = {sid: nw.step_state(sid, x, "s", s_, t, {"down": set()})[0] for sid, x in nw.steps(s_) if not nw.is_done(x)}
    assert st == {"1": "unreadable", "4": "holds", "5": "unreadable", "6": "actionable"}, st   # the closing one only
    assert cls("waits on runs (held items too)") == ("runs", False)            # "held" inside: not a hold
    held = sec("hh", "held", []) + "- his words:\n  - \"do it\" (2026-12-01)\n" + \
        sec("hk", "held", []).replace("- status: held", "- status: held\n- his words:\n  - \"leave it for now\"")
    r = nw.needs(held)
    got = dict((k.split("|")[0], l) for k, l in r["held"])
    assert "no sentence of his holds it" in got["hh"] and "leave it for now" in got["hk"], got


def test_n6_todays_studies():
    clean()
    db()
    text = open(os.path.join(ROOT, "tests", "fixtures", "studies_2026-12-20.md")).read()
    S = dict(nw.sections(text))
    r = nw.needs(text)
    listed = {l.split(":")[0] for _, l in r["start"]}
    assert {"finetune_mechanism", "kit_benchmark"} <= listed, listed
    assert step_is_done(S["loop_r"], "16") and step_is_done(S["finetune_mechanism"], "1")
    f = {"down": set()}
    def state(study, sid):
        x = dict(nw.steps(S[study]))[sid]
        return nw.step_state(sid, x, study, S[study], text, f)[0]
    assert state("extrap_explain", "10") == "unreadable"
    assert state("kit_benchmark", "30") == "holds"
    assert state("hp_defaults", "2") == "holds"
    assert state("draft_rewrite", "3") == state("draft_rewrite", "4") == "holds"


def step_is_done(s, sid):
    return nw.step_done(s, sid) is True
