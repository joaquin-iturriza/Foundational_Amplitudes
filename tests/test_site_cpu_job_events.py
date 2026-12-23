"""Two cases of live `site` machinery kept from tests retired with notification_absorb (design H3):
  case4 (from test_liveness): a CPU job started by `site run --job --item` is registered, and at its end the
        supervisor's run_end saves its result locally and opens RUN_DONE (exit 0) or RUN;
  add_event (from test_routine_handback): an event opened with an acked note is written acked, one without is open.
    .venv-cpu/bin/python -m pytest tests/test_site_cpu_job_events.py -q"""
import _tmpdir  # noqa: F401
import os, sqlite3, sys, types


def _site(tmp):
    os.environ["CCORCH_HOME"] = tmp
    m = types.ModuleType("site_tool")
    m.__file__ = os.path.expanduser("~/.local/bin/site")
    exec(compile(open(m.__file__).read().split("\nif __name__")[0], m.__file__, "exec"), m.__dict__)
    m.ledger_on = lambda p: True
    m.site_flags = lambda *x: []
    m.merge_site = lambda *x: {}
    m.work_events_on = lambda p: True     # the machinery under the flag's default (FA's is off, design H1)
    return m


def test_case4_cpu_job_registered_and_its_end_recorded(tmp_path):
    m = _site(str(tmp_path))
    m.run_ssh = lambda sc, cmd, timeout=None: (0, "CCJ_SUBMITTED 1494843\n")
    a = types.SimpleNamespace(project="FA", site="jeanzay", timeout=3600, recurring=False, item=["hp_defaults"])
    rc = m.run_as_job(a, {"scheduler": "slurm", "root": "/w"}, {}, "python3 tools/site_scan.py", "python3 tools/site_scan.py")
    assert rc == m.JOB_NONE
    c = m.ldb()
    rid, job, sched, item = c.execute("SELECT id, job, sched_id, item FROM runs").fetchone()
    assert sched == "1494843" and item == "hp_defaults" and job.startswith("ccj_"), (rid, job)
    m.run_as_job(types.SimpleNamespace(project="FA", site="jeanzay", timeout=60, recurring=False, item=["*"]),
                 {"scheduler": "slurm", "root": "/w"}, {}, "x", "y")
    assert c.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 2       # upkeep is registered too (since 2026-12-19), under "*"
    sys.path.insert(0, os.path.expanduser("~/.local/bin"))
    import site_runends as R
    m.run_ssh = lambda sc, cmd, timeout=None: (0, "CCJ_RC 0\nscan: 12 dirs, 3.1 GB\n--- slurm log ---\n")
    c.execute("UPDATE runs SET state='COMPLETED' WHERE id=?", (rid,)); c.commit()
    assert R.run_end(m, c, "FA", {"run_ends": {"enabled": True}}, rid, {"scheduler": "slurm"}, "COMPLETED",
                     "hp_defaults", log=lambda *x: None)
    kinds = [k for k, in c.execute("SELECT kind FROM events WHERE item='hp_defaults' ORDER BY id")]
    assert "RUN_DONE" in kinds and "RUN" in kinds, kinds
    assert "3.1 GB" in open(m.ccj_saved(rid)).read()


def test_add_event_acked_note(tmp_path):
    s = _site(str(tmp_path))
    c = sqlite3.connect(":memory:")
    c.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, ts, project, item, kind, key, msg, acked, ack_note, mute_until)")
    assert s.add_event(c, "FA", None, "HANDBACK", "k1", "m", "routine hand-back, auto-acked")
    assert s.add_event(c, "FA", None, "HANDBACK", "k2", "m")
    assert c.execute("SELECT key, acked IS NULL FROM events ORDER BY id").fetchall() == [("k1", 0), ("k2", 1)]


def test_stale_checkout_blocks_new_job_not_the_read(tmp_path):
    """The misfire: `site run --job` refused to read a finished job's result because the checkout lagged trunk."""
    import pytest
    m = _site(str(tmp_path))
    sc = {"scheduler": "slurm", "root": "/w"}
    a = types.SimpleNamespace(project="FA", site="ccin2p3", timeout=60, recurring=False, item=["x"])
    seen = []
    m.run_ssh = lambda sc_, cmd, timeout=None: (seen.append(cmd), (0, "CCJ_SHA 9e4856f9df\nCCJ_RESULT 0 2026-12-18 10:00:00\nout\n"))[1]
    assert m.run_as_job(a, sc, {}, "x", "y", stale="the checkout is stale") == 0       # finished job: result returned
    assert "[ 1 = 0 ]" in seen[0]                                                      # and submission is off
    m.run_ssh = lambda sc_, cmd, timeout=None: (0, "")
    with pytest.raises(SystemExit):                                                    # nothing to read: would submit
        m.run_as_job(a, sc, {}, "x", "y", stale="the checkout is stale")
    m.run_ssh = lambda sc_, cmd, timeout=None: (0, "CCJ_SUBMITTED 7\n")
    assert m.run_as_job(a, sc, {}, "x", "y") == m.JOB_NONE                             # fresh checkout: submits


def test_upkeep_cpu_job_result_saved_by_the_supervisor(tmp_path):
    """2026-12-21 (kit_benchmark FA-ccin2p3-d7c034ea): a CPU job registered under '*' was never polled by the
    supervisor, so its result was not saved and, unread for 24 h, was discarded by the next call, which resubmitted."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_run_done_waiter import load_site
    m = load_site(str(tmp_path), work_events=True)
    c = m.ldb()
    for rid, sid in (("FA-ccin2p3-0000000a", "11"), ("FA-ccin2p3-0000000b", "12")):
        c.execute("INSERT INTO runs (id,project,site,sched_id,state,item,submitted,job,remote_path,note) VALUES "
                  "(?,?,?,?,?,?,?,?,?,?)", (rid, "FA", "ccin2p3", sid, "SUBMITTED", "*", 1, "ccj_k" + sid, ".ccorch/jobs", "cmd"))
    c.commit()
    m.cfg_projects = lambda: {"FA": {"local": str(tmp_path), "run_ends": {"enabled": True}, "maintain": [], "selftest": []}}
    m.selftest = lambda p=None: []
    m.site_of = lambda s: {"scheduler": "slurm", "ssh": "x"}
    m._sched_state = lambda sc, sid: "COMPLETED"
    m._runends_on = lambda pr: True
    m.run_ssh = lambda sc, cmd, timeout=None: (0, "CCJ_RC %s\nKITZOOM {}\n--- slurm log ---\n" % ("0" if "k11" in cmd else "3"))
    m.supervise_pass("FA", log=lambda s: None, beat=False)
    assert "KITZOOM" in open(m.ccj_saved("FA-ccin2p3-0000000a")).read()
    ev = c.execute("SELECT item, kind, acked IS NULL FROM events ORDER BY id").fetchall()
    assert ("*", "RUN", 0) in ev and not any(k == "RUN_DONE" for _, k, _ in ev), ev     # exit 0: saved, quiet
    assert (None, "MAINTAIN", 1) in ev, ev                                              # exit 3: an open event
    assert c.execute("SELECT state FROM runs WHERE id='FA-ccin2p3-0000000a'").fetchone()[0] == "COMPLETED"


def test_stale_result_is_saved_before_it_is_discarded(tmp_path):
    """A result unread for over 24 h (the supervisor was down) is discarded by the next call; it is saved first, under
    the job's run id, so a resubmission never costs the finished job's output."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_run_done_waiter import load_site
    m = load_site(str(tmp_path), work_events=True)
    m.site_flags = lambda *x: []
    m.merge_site = lambda *x: {}
    cmd = "python3 x.py"
    import hashlib
    key = hashlib.sha1(("FA\0" + cmd).encode()).hexdigest()[:12]
    c = m.ldb()
    c.execute("INSERT INTO runs (id,project,site,sched_id,state,item,submitted,job,remote_path,note) VALUES "
              "('FA-ccin2p3-0000000c','FA','ccin2p3','5','COMPLETED','*',1,?,'.ccorch/jobs','cmd')", ("ccj_" + key,))
    c.commit()
    sent = []
    m.run_ssh = lambda sc, cmd_, timeout=None: (sent.append(cmd_), (0, "CCJ_STALEBODY id=5 rc=0 2026-12-20 10:00:00\nKITZOOM {1}\n\n"
                                                "CCJ_STALEEND\nCCJ_STALE result of job 5 ended 2026-12-20, unread: discarded\n"
                                                "CCJ_SUBMITTED 9\n"))[1]
    a = types.SimpleNamespace(project="FA", site="ccin2p3", timeout=60, recurring=False, item=["*"])
    assert m.run_as_job(a, {"scheduler": "slurm", "root": "/w"}, {}, "y", cmd) == m.JOB_NONE
    assert "CCJ_STALEBODY" in sent[0]                                   # both discard branches dump before they move it
    assert sent[0].count("CCJ_STALEBODY") == 2
    txt = open(m.ccj_saved("FA-ccin2p3-0000000c")).read()
    assert "KITZOOM {1}" in txt and "exit 0" in txt, txt


def _sup(tmp, work_events):
    """the site module on a scratch registry for supervisor passes over CPU-job rows, FA's own work_events setting"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_run_done_waiter import load_site
    m = load_site(str(tmp), work_events=work_events)
    m.site_flags = lambda *x: []
    m.merge_site = lambda *x: {}
    m.cfg_projects = lambda: {"FA": {"local": str(tmp), "run_ends": {"enabled": True}, "maintain": [], "selftest": []}}
    m.selftest = lambda p=None: []
    m.site_of = lambda s: {"scheduler": "slurm", "ssh": "x", "root": "/w"}
    m._sched_state = lambda sc, sid: "COMPLETED"
    m._runends_on = lambda pr: True
    return m


def _row(c, rid, site, sid, key, state="COMPLETED", item="*", sub=1):
    c.execute("INSERT INTO runs (id,project,site,sched_id,state,item,submitted,job,remote_path,note) VALUES "
              "(?,?,?,?,?,?,?,?,?,?)", (rid, "FA", site, sid, state, item, sub, "ccj_" + key, ".ccorch/jobs", "cmd"))
    c.commit()


def test_failed_upkeep_job_is_told_under_fa_settings(tmp_path):
    """review item 3: FA runs with work_events = false, which writes a RUN event already acked: a failed '*' CPU job
    opened nothing there. It opens a MAINTAIN (shown by `outbox take`), with its RUN record acked so it is polled once."""
    m = _sup(tmp_path, False)
    c = m.ldb()
    _row(c, "FA-ccin2p3-0000000d", "ccin2p3", "21", "kx", state="SUBMITTED")
    m.run_ssh = lambda sc, cmd, timeout=None: (0, "CCJ_ID 21\nCCJ_RC 3\nboom\n--- slurm log ---\n")
    m.supervise_pass("FA", log=lambda s: None, beat=False)
    ev = c.execute("SELECT item, kind, acked IS NULL FROM events ORDER BY id").fetchall()
    assert (None, "MAINTAIN", 1) in ev and ("*", "RUN", 0) in ev, ev
    assert "exit 3" in open(m.ccj_saved("FA-ccin2p3-0000000d")).readline()
    n = len(ev)
    m.supervise_pass("FA", log=lambda s: None, beat=False)
    assert c.execute("SELECT COUNT(*) FROM events").fetchone()[0] == n          # not polled or told again


def test_stale_save_survives_the_next_supervisor_pass(tmp_path):
    """review item 1: job A's result saved at the stale discard, job B (same key) submitted by that call; the
    supervisor's next pass over A reads the site, where the files are B's now: A's file and failure stand."""
    import hashlib
    m = _sup(tmp_path, False)
    cmd = "python3 x.py"
    key = hashlib.sha1(("FA\0" + cmd).encode()).hexdigest()[:12]
    c = m.ldb()
    _row(c, "FA-ccin2p3-0000000a", "ccin2p3", "5", key, state="SUBMITTED")
    m.run_ssh = lambda sc, cmd_, timeout=None: (0, "CCJ_STALEBODY id=5 rc=3 2026-12-20 10:00:00\nA OUTPUT\n\nCCJ_STALEEND\n"
                                                "CCJ_STALE result of job 5 discarded\nCCJ_SUBMITTED 9\n")
    a = types.SimpleNamespace(project="FA", site="ccin2p3", timeout=60, recurring=False, item=["*"])
    m.run_as_job(a, {"scheduler": "slurm", "root": "/w"}, {}, "y", cmd)
    pa = m.ccj_saved("FA-ccin2p3-0000000a")
    assert "A OUTPUT" in open(pa).read()
    # B (sched 9) is registered by that call; its files are on the site now, finished with exit 0
    m.run_ssh = lambda sc, cmd_, timeout=None: (0, "CCJ_ID 9\nCCJ_RC 0\nB OUTPUT\n--- slurm log ---\n")
    m.supervise_pass("FA", log=lambda s: None, beat=False)
    txt = open(pa).read()
    assert "A OUTPUT" in txt and "B OUTPUT" not in txt and "exit 3" in txt.splitlines()[0], txt
    ev = c.execute("SELECT item, kind, key FROM events WHERE kind='MAINTAIN'").fetchall()
    assert any(k.startswith("FA-ccin2p3-0000000a") for _, _, k in ev), ev       # A's failure is told
    # a run whose files were overwritten and that has no saved copy says so instead of keeping the later job's output
    _row(c, "FA-ccin2p3-0000000e", "ccin2p3", "6", key, state="SUBMITTED", sub=2)
    m.run_ssh = lambda sc, cmd_, timeout=None: (0, "CCJ_ID 9\nCCJ_OUTNEW 1\nCCJ_RC 0\nB OUTPUT\n--- slurm log ---\n")
    m.supervise_pass("FA", log=lambda s: None, beat=False)
    t2 = open(m.ccj_saved("FA-ccin2p3-0000000e")).read()
    assert "B OUTPUT" not in t2 and "overwritten by job 9" in t2, t2


def test_stale_save_goes_to_the_run_whose_files_they_are(tmp_path):
    """review item 2: the key does not hold the site: the save is chosen by site and scheduler id, never falls to an
    older row of another site, and is skipped when that run's result is already kept."""
    import hashlib
    m = _sup(tmp_path, False)
    cmd = "python3 x.py"
    key = hashlib.sha1(("FA\0" + cmd).encode()).hexdigest()[:12]
    c = m.ldb()
    _row(c, "FA-jeanzay-0000000c", "jeanzay", "3", key, state="CANCELLED", sub=1)       # older, another site, no file
    _row(c, "FA-ccin2p3-0000000a", "ccin2p3", "5", key, sub=2)
    os.makedirs(m.os.path.join(m.HOME, "ccj_results"), exist_ok=True)
    open(m.ccj_saved("FA-ccin2p3-0000000a"), "w").write("# kept: exit 0\nSAVED BY THE SUPERVISOR\n")
    m.run_ssh = lambda sc, cmd_, timeout=None: (0, "CCJ_STALEBODY id=5 rc=0 2026-12-20 10:00:00\nSAME OUTPUT\n\nCCJ_STALEEND\n"
                                                "CCJ_STALE result of job 5 discarded\nCCJ_SUBMITTED 9\n")
    a = types.SimpleNamespace(project="FA", site="ccin2p3", timeout=60, recurring=False, item=["*"])
    m.run_as_job(a, {"scheduler": "slurm", "root": "/w"}, {}, "y", cmd)
    assert not os.path.exists(m.ccj_saved("FA-jeanzay-0000000c"))
    assert "SAVED BY THE SUPERVISOR" in open(m.ccj_saved("FA-ccin2p3-0000000a")).read()
    # no registered row for the job: kept under a name of the key and site
    m.run_ssh = lambda sc, cmd_, timeout=None: (0, "CCJ_STALEBODY id=77 rc=0 2026-12-20 10:00:00\nORPHAN\n\nCCJ_STALEEND\n"
                                                "CCJ_STALE result of job 77 discarded\nCCJ_SUBMITTED 10\n")
    m.run_as_job(a, {"scheduler": "slurm", "root": "/w"}, {}, "y", cmd)
    names = os.listdir(m.os.path.join(m.HOME, "ccj_results"))
    assert any(n.startswith("ccj_%s-ccin2p3-" % key) for n in names), names


def test_output_not_yet_replaced_by_the_later_job_is_kept(tmp_path):
    """re-check B: `.id` changes when job B is submitted but `.out` stays A's until B ends: A's output is saved (exit
    unknown), not dropped as overwritten. Also the `;cluster` suffix of `sbatch --parsable` is no later job."""
    import hashlib
    m = _sup(tmp_path, False)
    key = hashlib.sha1(("FA\0" + "c").encode()).hexdigest()[:12]
    c = m.ldb()
    _row(c, "FA-ccin2p3-0000000f", "ccin2p3", "5", key, state="SUBMITTED")
    m.run_ssh = lambda sc, cmd_, timeout=None: (0, "CCJ_ID 9\nCCJ_OUTNEW 0\nCCJ_RC none\nA STILL HERE\n--- slurm log ---\n")
    m.supervise_pass("FA", log=lambda s: None, beat=False)
    t = open(m.ccj_saved("FA-ccin2p3-0000000f")).read()
    assert "A STILL HERE" in t and "was submitted after this one" in t and "overwritten" not in t, t
    _row(c, "FA-ccin2p3-00000010", "ccin2p3", "6", key, state="SUBMITTED", sub=2)
    m.run_ssh = lambda sc, cmd_, timeout=None: (0, "CCJ_ID 6;cluster\nCCJ_OUTNEW 1\nCCJ_RC 0\nSIX\n--- slurm log ---\n")
    m.supervise_pass("FA", log=lambda s: None, beat=False)
    t = open(m.ccj_saved("FA-ccin2p3-00000010")).read()
    assert "SIX" in t and "overwritten" not in t, t
