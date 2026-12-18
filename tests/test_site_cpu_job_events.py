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
    assert c.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1       # upkeep registers nothing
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
