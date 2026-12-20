"""The supervisor off the frozen plan (design H1) and kept to one per project (design H2's supervisor side), on scratch
registries; the code under test is ~/.local/bin/site and site_runends.py. Every site access is stubbed: a test that
reaches for ssh, a scheduler or a local command it did not expect fails.

  S1  a pass over a copy of the real runs.db with the new FA config opens no event outside the allow-list; a
      disk_watch DISK ALERT and a "launch:" ALERT still open; a second pass walks no terminal run again
  S2  a project without the flag: the same events as the pre-H1 site (site.bak-20261218-H1)
  S3  a COMPLETED run whose log has a Traceback: written acked as broke, and `site wait` counts it toward
      max(3, ceil(n/4)) (3 broke in 8 -> exit 4)
  S4  a fresh heartbeat, a site timing out on two passes: ALERT site-down:<site>, a wait on that site exits 6; the
      site answering again acks it
  S5  each allow-listed ALERT opens (a `site event` ALERT, "launch pass failed", queue:*, launch:*, DISK, a
      "check failed"); summary:*, walltarget:*, RUN, RUN_DONE, OVERRUN, STALLED are written acked, once
  S6  one supervisor per project: a second `site supervise --project FA` prints "already running (pid N)" and exits
      0; an all-projects loop holding FA's lock writes FA's heartbeat; the lock fd is not inheritable (os.execv drops it)
  S7  the pause (.claude/pause): no launch, queue or maintain_acts command; disk_watch runs, prune_site does not;
      CCORCH_NO_MAINTAIN without maintain_acts skips every maintain command, as before
  S8  `site supervise --once --project FA` with an empty maintain: no missing-file error, nothing submitted
Run:  .venv-cpu/bin/python -m pytest tests/test_supervisor_h1.py
"""
import _tmpdir  # noqa: F401
import argparse, contextlib, importlib.machinery, importlib.util, io, os, shutil, sqlite3, subprocess, sys, time
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_run_done_waiter import load_site         # noqa: E402

BIN = os.path.expanduser("~/.local/bin")
REAL_DB = os.path.expanduser("~/.local/share/ccorch/runs.db")
OLD_SITE = os.path.join(BIN, "site.bak-20261218-H1")
TRACEBACK_LOG = "LOG_HEAD\nTraceback (most recent call last):\n  File x\nValueError: boom\nLOG_TAIL\n"
DISK = "echo 'DISK ccin2p3 /sps 99% full'; exit 1"


def no_site(*a, **k):
    raise AssertionError("a test reached for a site: %r" % (a[:2],))


def stub(m, tmp, cfg, polls=None, logs=None, local=None):
    """the site module with its registry, config and every way out to a site replaced"""
    m.HOME, m.DB, m.READS = tmp, os.path.join(tmp, "runs.db"), os.path.join(tmp, "reads.log")
    m.cfg_projects = lambda: cfg
    m.selftest = lambda p=None: []
    m.rank_sites = no_site
    def ssh(sc, cmd, timeout=None, **k):
        (logs if logs is not None else []).append(cmd)
        return 0, ""                    # a log read finds nothing: "no log found"
    m.run_ssh = ssh
    m._sched_state = lambda sc, sid: (polls.append(sid) if polls is not None else None) or "COMPLETED"
    m._run_local = lambda cmd, cwd, t: (local.append(cmd) if local is not None else None) or (1, "")
    m._wait_limit = lambda site: 10 ** 9
    return m


def fa_cfg(tmp, **over):
    real = load_site(tmp).cfg_projects()
    fa = dict(real["FA"], local=tmp, maintain=[DISK], selftest=[])
    fa.update(over)
    return {"FA": fa}


def open_events(c, since):
    return c.execute("SELECT kind, key FROM events WHERE acked IS NULL AND id > ?", (since,)).fetchall()


def max_id(c):
    return c.execute("SELECT COALESCE(MAX(id), 0) FROM events").fetchone()[0]


def test_S1_real_registry_pass(tmp_path):
    tmp = str(tmp_path)
    shutil.copy(REAL_DB, os.path.join(tmp, "runs.db"))
    m, polls, logs, local = load_site(tmp), [], [], []
    stub(m, tmp, fa_cfg(tmp), polls, logs, local)
    m.launch_pass = lambda c, name, pr, log=print: m.add_event(c, name, None, "ALERT", "launch:L1:stuck", "stuck")
    c = m.ldb()
    t0 = max_id(c)
    m.supervise_pass("FA", log=lambda s: None, beat=False)
    got = open_events(c, t0)
    allowed = [(k, key) for k, key in got if m.event_opens("FA", k, key)]
    assert got == allowed and ("ALERT", "launch:L1:stuck") in got, got
    assert any(k == "ALERT" and key.startswith("DISK ") for k, key in got), got
    assert not any("plan.py" in x for x in local), local                     # no plan command ran
    walked = len(logs)
    # every terminal run now has its record: a second pass reads no log and polls nothing it polled before
    m.supervise_pass("FA", log=lambda s: None, beat=False)
    assert len(logs) == walked, logs[walked:][:3]
    terminal_unseen = c.execute(
        "SELECT COUNT(*) FROM runs r WHERE project='FA' AND state IN (%s) AND r.id || ':' || r.state NOT IN "
        "(SELECT key FROM events WHERE kind='RUN')" % ",".join("?" * len(m.TERMINAL)), m.TERMINAL).fetchone()[0]
    items = [i["id"] for i in m._items(c, "FA", ("active", "held"))]
    unseen_of_items = c.execute(
        "SELECT COUNT(*) FROM runs r WHERE project='FA' AND item IN (%s) AND state IN (%s) AND r.id || ':' || r.state "
        "NOT IN (SELECT key FROM events WHERE kind='RUN')" % (",".join("?" * len(items)), ",".join("?" * len(m.TERMINAL))),
        items + list(m.TERMINAL)).fetchone()[0]
    assert unseen_of_items == 0, (unseen_of_items, terminal_unseen)


def synthetic(m, project):
    """a registry with one run of each end and a stalled decision, for a project under the ledger"""
    c = m.ldb()
    c.execute("INSERT INTO decisions (id,project,kind,quote,covers,recorded,in_force) VALUES ('D1',?,'go','q','it',1,1)",
              (project,))
    c.execute("INSERT INTO items (project,id,title,decision,match,status,created,updated) VALUES (?,?,?,?,?,?,?,?)",
              (project, "it", "it", "D1", "x_*", "active", 1, 1))
    for i, st in enumerate(("COMPLETED", "FAILED", "PENDING", "RUNNING")):
        c.execute("INSERT INTO runs (id,project,site,sched_id,state,item,submitted,job,remote_path) VALUES (?,?,?,?,?,?,?,?,?)",
                  ("%s-ccin2p3-0000000%d" % (project, i), project, "ccin2p3", str(i), st, "it", 1, "scripts/x.sh", "/r"))
    c.commit()
    return c


def old_site(tmp):
    ld = importlib.machinery.SourceFileLoader("site_pre_h1", OLD_SITE)
    om = importlib.util.module_from_spec(importlib.util.spec_from_loader("site_pre_h1", ld))
    ld.exec_module(om)
    return om


def test_S2_other_project_unchanged(tmp_path):
    rows = []
    for name, mod in (("new", load_site), ("old", old_site)):
        tmp = str(tmp_path / name)
        os.makedirs(tmp)
        m = mod(tmp)
        cfg = {"P": {"local": tmp, "ledger": True, "sites": ["ccin2p3"], "maintain": [DISK]}}   # as finml, critnet
        stub(m, tmp, cfg)
        m.launch_pass = lambda *a, **k: 0
        m._sched_state = lambda sc, sid: "TIMEOUT"
        c = synthetic(m, "P")
        m.supervise_pass("P", log=lambda s: None, beat=False)
        rows.append(sorted(c.execute("SELECT kind, key, acked IS NULL FROM events").fetchall()))
    assert rows[0] == rows[1] and rows[0], rows


def test_S3_traceback_counts_as_failed(tmp_path):
    tmp = str(tmp_path)
    m = load_site(tmp)
    stub(m, tmp, fa_cfg(tmp))
    rx = m._rx()
    rx.read_log = lambda *a, **k: {"head": TRACEBACK_LOG, "tail": TRACEBACK_LOG, "matches": []}
    c = m.ldb()
    ids = ["FA-ccin2p3-%08x" % i for i in range(8)]
    for i, r in enumerate(ids):
        c.execute("INSERT INTO runs (id,project,site,sched_id,state,item,submitted,finished,job,remote_path) VALUES "
                  "(?,?,?,?,?,?,?,?,?,?)", (r, "FA", "ccin2p3", str(i), "COMPLETED", "it", 1, 100 + i, "scripts/x.sh", "/r"))
    c.commit()
    for r in ids[-3:]:         # the last three to end: COMPLETED, their logs carry a Traceback
        rx.run_end(m, c, "FA", m.cfg_projects()["FA"], r, {}, "COMPLETED", "it", lambda *a: None, {})
    recs = c.execute("SELECT key, acked IS NOT NULL, ack_note FROM events WHERE kind='RUN'").fetchall()
    assert len(recs) == 3 and all(a for _, a, _ in recs) and all(", broke" in n for _, _, n in recs), recs
    assert m._wait_broke(c, ids) == set(ids[-3:])
    runs = [{"id": r, "site": "ccin2p3", "state": "COMPLETED", "submitted": 1, "finished": 100 + i, "wall_s": 3600,
             "started": 50, "broke": r in ids[-3:]} for i, r in enumerate(ids)]
    code, why, _ = m.wait_verdict(runs, 1000)
    assert code == m.WAIT_EXIT["failed"] and "3 runs failed" in why, why
    for r in runs:                      # the same batch before H1: every COMPLETED counted as completed
        r["broke"] = False
    assert m.wait_verdict(runs, 1000)[0] == m.WAIT_EXIT["ended"]


def test_S4_site_down_exits_wait(tmp_path):
    tmp = str(tmp_path)
    m = load_site(tmp)
    stub(m, tmp, fa_cfg(tmp, maintain=[]))
    m.launch_pass = lambda *a, **k: 0
    c = m.ldb()
    c.execute("INSERT INTO items (project,id,title,decision,match,status,created,updated) VALUES "
              "('FA','it','it','D1','x_*','active',1,1)")
    c.execute("INSERT INTO runs (id,project,site,sched_id,state,item,submitted) VALUES "
              "('FA-jeanzay-00000001','FA','jeanzay','1','RUNNING','it',?)", (int(time.time()),))
    c.commit()
    m._beat("FA")
    assert m._heartbeat_fresh("FA")
    t0 = time.time() - 1
    def down(sc, sid):
        raise subprocess.TimeoutExpired("ssh", 60)
    m._sched_state = down
    m.supervise_pass("FA", log=lambda s: None, beat=False)
    assert not m.wait_alerts(c, ["jeanzay"], t0)                       # one missed pass: nothing yet
    m.supervise_pass("FA", log=lambda s: None, beat=False)
    al = m.wait_alerts(c, ["jeanzay"], t0)
    assert al and "did not answer" in al[0][1], al
    run = {"id": "FA-jeanzay-00000001", "site": "jeanzay", "state": "RUNNING", "submitted": int(t0), "finished": None,
           "wall_s": 7200, "started": int(t0)}
    assert m.wait_verdict([run], time.time(), alerts=al)[0] == m.WAIT_EXIT["alert"] == 6
    assert not m.wait_alerts(c, ["ccin2p3"], t0)                       # a wait on another site does not exit
    m._sched_state = lambda sc, sid: "RUNNING"
    m.supervise_pass("FA", log=lambda s: None, beat=False)
    assert not m.wait_alerts(c, ["jeanzay"], t0)                       # it answers: acked


def test_S5_allow_list(tmp_path):
    tmp = str(tmp_path)
    m = load_site(tmp)
    stub(m, tmp, fa_cfg(tmp))
    c = m.ldb()
    opens = [("ALERT", "launch pass failed"), ("ALERT", "queue:q1:blocked"), ("ALERT", "launch:L:exit"),
             ("ALERT", "DISK site run ccin2p3"), ("ALERT", "stall check failed"), ("ALERT", "site-down:jeanzay"),
             ("ALERT", "run_ends pass failed: KeyError"), ("ALERT", "summary pass failed"),
             ("GUARD", "x"), ("MAINTAIN", "python3 tools/agent_tasks.py --mechanical")]
    quiet = [("ALERT", "summary:FA-x"), ("ALERT", "walltarget:a|b"), ("RUN", "FA-x:FAILED"), ("RUN_DONE", "runs:ab"),
             ("OVERRUN", "o"), ("STALLED", "stalled:a"), ("REFUSED", "r"), ("READY", "1"), ("ALERT", "gate-off:x")]
    for kind, key in opens:
        assert m.add_event(c, None if kind == "GUARD" else "FA", None, kind, key, "m"), key
    for kind, key in quiet:
        assert not m.add_event(c, "FA", None, kind, key, "m"), key
        assert not m.add_event(c, "FA", None, kind, key, "m"), key                         # written once
    rows = c.execute("SELECT kind, key, acked IS NULL, ack_note FROM events").fetchall()
    assert {(k, key) for k, key, o, _ in rows if o} == set(opens)
    assert len([r for r in rows if not r[2]]) == len(quiet) and all("work_events off" in r[3] for r in rows if not r[2])
    # `site event`: an ALERT opened by hand (D213's mechanical-worker count, tools/agent_tasks.py) opens whatever its key
    a = argparse.Namespace(project="FA", item=None, kind="ALERT", key="mechanical_revert", msg="5 failures",
                           acked_note=None)
    with contextlib.redirect_stdout(io.StringIO()):
        m.cmd_event(a)
    assert c.execute("SELECT acked FROM events WHERE key='mechanical_revert'").fetchone() == (None,)
    # another project (no flag): every kind opens, as before
    assert m.add_event(c, "P", None, "RUN_DONE", "runs:ab", "m")


def supervise(m, project, once=True):
    a = argparse.Namespace(project=project, once=once, launches_only=False, quick=False, interval=1)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        m.cmd_supervise(a)
    return buf.getvalue()


def test_S6_one_supervisor_per_project(tmp_path):
    tmp = str(tmp_path)
    m = load_site(tmp)
    cfg = dict(fa_cfg(tmp, maintain=[]), P={"local": tmp, "maintain": []})
    stub(m, tmp, cfg)
    m.launch_pass = lambda *a, **k: 0
    # another process holds FA's lock
    holder = subprocess.Popen([sys.executable, "-c", "import fcntl,os,sys,time;f=open(sys.argv[1],'a+');"
                               "fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);f.truncate();f.write('%d 1\\n'%os.getpid());"
                               "f.flush();print('ok',flush=True);time.sleep(60)", m.lock_file("FA")],
                              stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "ok"
        out = supervise(m, "FA")
        assert out.strip().splitlines() == ["supervise pid %d start %s" % (os.getpid(), m._proc_start(os.getpid())),
                                            "already running (pid %d)" % holder.pid], out   # its own identity first
        out = supervise(m, None)                         # an all-projects loop: FA skipped, P served
        assert "FA: supervised by pid %d, skipped" % holder.pid in out and "=== " in out, out
        assert m.supervisor_lock("P") and not m.supervisor_lock("FA")
    finally:
        holder.kill(); holder.wait()
    # FA's lock free: an all-projects loop takes it and writes FA's own heartbeat, which outbox and `site wait` read
    m2 = load_site(tmp)
    stub(m2, tmp, cfg)
    m2.launch_pass = lambda *a, **k: 0
    for f in (m2.heartbeat_file("FA"), m2.heartbeat_file(None)):
        if os.path.exists(f):
            os.remove(f)
    m2.supervise_pass(None, log=lambda s: None, beat=True, served=["FA", "P"] if m2.supervisor_lock("FA") else ["P"])
    assert m2._heartbeat_fresh("FA") and os.path.exists(m2.heartbeat_file(None))
    pid, start = open(m2.lock_file("FA")).read().split()
    assert int(pid) == os.getpid() and start == m2._proc_start(os.getpid())
    assert not os.get_inheritable(m2._LOCKS["FA"])     # os.execv on a code reload drops it; the new image retakes it


def test_S7_pause(tmp_path, monkeypatch):
    tmp = str(tmp_path)
    m = load_site(tmp)
    ran = os.path.join(tmp, "ran.txt")
    cmds = ["echo watch >> %s; python3 -c 'print(1)' # scripts/disk_watch.py" % ran,
            "echo prune >> %s # bash scripts/prune_site.sh ccin2p3" % ran,
            "echo feed >> %s # sweep/feed_capped.py tp3_" % ran]
    cfg = fa_cfg(tmp, maintain=cmds)
    stub(m, tmp, cfg)
    calls = []
    m.launch_pass = lambda *a, **k: calls.append("launch") or 0
    rx = m._rx()
    monkeypatch.setattr(rx, "queue_pass", lambda *a, **k: calls.append("queue") or 0)
    os.makedirs(os.path.join(tmp, ".claude"))
    open(os.path.join(tmp, ".claude", "pause"), "w").write("Joaquin: wait\n")
    m.supervise_pass("FA", log=lambda s: None, beat=False)
    assert open(ran).read().split() == ["watch"] and calls == [], (open(ran).read(), calls)
    os.remove(os.path.join(tmp, ".claude", "pause"))
    os.remove(ran)
    m.supervise_pass("FA", log=lambda s: None, beat=False)
    assert open(ran).read().split() == ["watch", "prune", "feed"] and calls == ["launch", "queue"], calls
    # CCORCH_NO_MAINTAIN: with maintain_acts, the acts only; a project without them skips every command (as before)
    os.remove(ran)
    monkeypatch.setenv("CCORCH_NO_MAINTAIN", "1")
    m.supervise_pass("FA", log=lambda s: None, beat=False)
    assert open(ran).read().split() == ["watch"]
    assert m.maintain_skipped({"maintain": cmds}, cmds[0]) is True


def test_S8_once_empty_maintain(tmp_path):
    tmp = str(tmp_path)
    m = load_site(tmp)
    local, logs = [], []
    stub(m, tmp, fa_cfg(tmp, maintain=[]), logs=logs, local=local)
    m.launch_pass = lambda *a, **k: 0
    c = m.ldb()
    t0 = max_id(c)
    out = supervise(m, "FA", once=True)
    assert "No such file" not in out and "can't open file" not in out and "pass failed" not in out, out
    assert not logs and not any("submit" in x or "sbatch" in x for x in local), (logs, local)
    assert open_events(c, t0) == []


def test_S9_review_fixes(tmp_path):
    """repo-reviewer on cff4a5fa5: a fast ssh failure (rc 255, no timeout) is a miss; a site that only the project's
    runs name (lxplus, not in `sites`) is watched; a wait started after the site-down ALERT opened still exits 6; a
    `.claude/pause` in a project without maintain_acts changes nothing; a CPU job that exited nonzero is broke"""
    tmp = str(tmp_path)
    m = load_site(tmp)
    cfg = fa_cfg(tmp, maintain=[])
    cfg["FA"]["sites"] = ["ccin2p3"]
    cfg["Q"] = {"local": os.path.join(tmp, "q"), "maintain": []}
    stub(m, tmp, cfg)
    m.launch_pass = lambda *a, **k: 0
    c = m.ldb()
    c.execute("INSERT INTO items (project,id,title,decision,match,status,created,updated) VALUES "
              "('FA','it','it','D1','x_*','active',1,1)")
    c.execute("INSERT INTO runs (id,project,site,sched_id,state,item,submitted) VALUES "
              "('FA-lxplus-00000001','FA','lxplus','1','RUNNING','it',?)", (int(time.time()),))
    c.commit()
    def refused(sc, sid):
        raise RuntimeError("unreadable sacct output: ssh: connect to host: Connection refused")
    m._sched_state = refused
    for _ in range(2):
        m.supervise_pass("FA", log=lambda s: None, beat=False)
    assert c.execute("SELECT 1 FROM events WHERE key='site-down:lxplus' AND acked IS NULL").fetchone()
    later = time.time() + 60                     # a wait that began after the ALERT opened
    al = m.wait_alerts(c, ["lxplus"], later)
    assert al and m.wait_verdict([{"id": "r", "site": "lxplus", "state": "RUNNING", "submitted": int(later),
                                   "finished": None, "wall_s": 7200, "started": int(later)}], later, alerts=al)[0] == 6
    os.makedirs(os.path.join(tmp, "q", ".claude"))
    open(os.path.join(tmp, "q", ".claude", "pause"), "w").write("x")
    calls = []
    m.launch_pass = lambda *a, **k: calls.append(1) or 0
    m.supervise_pass("Q", log=lambda s: None, beat=False)
    assert calls == [1]
    src = open(os.path.join(BIN, "site_runends.py")).read()
    assert "ended %s, broke, exit %s: its output" in src


def test_S10_bad_sched_id_is_not_site_down(tmp_path):
    """2026-12-20 (agent_redesign step 51): a run whose sched_id is a line of the submit output is not polled, so its
    failing query cannot open site-down; a scheduler that fails for every run (slurmdbd down) still opens it; an open
    site-down on a site no run polls is acked by an `echo ok` probe when the site answers, kept while it does not."""
    tmp = str(tmp_path)
    m = load_site(tmp)
    stub(m, tmp, fa_cfg(tmp, maintain=[]))
    m.launch_pass = lambda *a, **k: 0
    c = m.ldb()
    c.execute("INSERT INTO items (project,id,title,decision,match,status,created,updated) VALUES "
              "('FA','it','it','D1','x_*','active',1,1)")
    c.execute("INSERT INTO runs (id,project,site,sched_id,state,item,submitted) VALUES "
              "('FA-jeanzay-00000002','FA','jeanzay','gzip: stdin: not in gzip format','UNKNOWN','it',?)",
              (int(time.time()),))
    c.commit()
    t0 = time.time() - 1
    polled = []
    def failing(sc, sid):
        polled.append(sid)
        raise RuntimeError("sacct failed (rc 1): 'CCORCH_RC=1'")
    m._sched_state = failing
    m.run_ssh = lambda sc, cmd, timeout=None, **k: (0, "ok\n")
    for _ in range(3):
        m.supervise_pass("FA", log=lambda s: None, beat=False)
    assert not polled and not m.wait_alerts(c, ["jeanzay"], t0)        # never queried: never down
    c.execute("INSERT INTO runs (id,project,site,sched_id,state,item,submitted) VALUES "
              "('FA-jeanzay-00000003','FA','jeanzay','1234','RUNNING','it',?)", (int(time.time()),))
    c.commit()
    for _ in range(2):
        m.supervise_pass("FA", log=lambda s: None, beat=False)
    assert polled == ["1234", "1234"] and m.wait_alerts(c, ["jeanzay"], t0)   # the scheduler fails: down
    c.execute("DELETE FROM runs")
    c.commit()
    probes = []
    def ssh(sc, cmd, timeout=None, **k):
        probes.append(cmd)
        raise subprocess.TimeoutExpired("ssh", 60)
    m.run_ssh = ssh
    m.supervise_pass("FA", log=lambda s: None, beat=False)
    assert "echo ok" in probes and m.wait_alerts(c, ["jeanzay"], t0)   # no run polls it, still down: kept
    m.run_ssh = lambda sc, cmd, timeout=None, **k: (0, "ok\n")
    m.supervise_pass("FA", log=lambda s: None, beat=False)
    assert not m.wait_alerts(c, ["jeanzay"], t0)                       # answers: acked
