"""`site cancel` (agent_redesign step 48, 2026-12-19): stops registered runs of one work item on their scheduler and
records them in the registry. The code under test is ~/.local/bin/site (cmd_cancel, _cancel_one, cmd_poll, cmd_run).

  K1  registry terminal: nothing sent, ok
  K2  registry PENDING, sacct already "CANCELLED by 49170" (the 8 runs of step 48): recorded CANCELLED, no scancel
  K3  live on slurm / condor: scancel / condor_rm sent, recorded CANCELLED with finished set
  K4  the cancel command fails, or the site does not answer: registry unchanged, exit 1
  K5  a run of another item, an id not in the registry: refused; a mixed batch still does the good ones, exit 1
  K6  `site poll <id>` keeps a recorded CANCELLED (Jean Zay's sacct may read a cancelled pending job COMPLETED)
  K7  `site run ... -- scancel <id>` of a registered live run refused (site cancel); an unregistered id needs --item, then goes
  K8  a sweep trial needs --trial (its driver's moves); K9 an id the scheduler does not know: nothing written
  K10 Jean Zay reads a cancelled pending job COMPLETED: no start time -> CANCELLED (cancel and supervisor); K11 seen
      running and read ended after the cancel: the read stands; K12 also unseen (an ended short run); K6b the kept
      poll line parses as -> CANCELLED for sweep/drive.py
Run:  .venv-cpu/bin/python -m pytest tests/test_site_cancel.py
"""
import _tmpdir  # noqa: F401
import argparse, os, re, subprocess, sys, tempfile
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_run_done_waiter import load_site      # noqa: E402

SITES = {"cc": {"scheduler": "slurm", "ssh": "cc", "root": "/r"}, "lx": {"scheduler": "condor", "ssh": "lx", "root": "/r"}}


@pytest.fixture
def m(monkeypatch):
    m = load_site(tempfile.mkdtemp())
    monkeypatch.setattr(m, "site_of", lambda s: SITES[s])
    monkeypatch.setattr(m, "ledger_on", lambda p: True)
    c = m.ldb()
    for rid, site, jid, st, item in [("r-term", "cc", "1", "COMPLETED", "a"), ("r-gone", "cc", "2", "PENDING", "a"),
                                     ("r-live", "cc", "3", "PENDING", "a"), ("r-lx", "lx", "4", "IDLE", "a"),
                                     ("r-other", "cc", "5", "PENDING", "b")]:
        c.execute("INSERT INTO runs (id,project,site,sched_id,state,item) VALUES (?,?,?,?,?,?)",
                  (rid, "FA", site, jid, st, item))
    c.commit()
    m.sent = []
    return m


def fake(m, monkeypatch, answers):
    """answers: {job id: scheduler state, a list of successive states, or an exception}; 'rc': the cancel's exit;
    'start': sacct's Start field"""
    def run_ssh(sc, cmd, timeout=120, **k):
        m.sent.append(cmd)
        if cmd.startswith(("scancel", "condor_rm")):
            return answers.get("rc", 0), "" if not answers.get("rc") else "error: Invalid job id specified"
        if "-o Start" in cmd:
            return 0, answers.get("start", "2026-12-19T10:00:00") + "\n"
        condor = "condor_q" in cmd or "condor_history" in cmd
        jid = re.search(r"(?:condor_q|condor_history|sacct -j) '?(\d+)", cmd).group(1)
        a = answers.get(jid, "PENDING")
        if isinstance(a, list):
            a = a.pop(0) if len(a) > 1 else a[0]
        if isinstance(a, Exception):
            raise a
        if condor:
            if "condor_history" in cmd:
                return 0, "CCORCH_RC=0\n"
            return 0, {"PENDING": "1", "IDLE": "1", "UNKNOWN": ""}.get(a, a) + "\nCCORCH_RC=0\n"
        return 0, {"PENDING": "PENDING", "UNKNOWN": ""}.get(a, a) + "\nCCORCH_RC=0\n"
    monkeypatch.setattr(m, "run_ssh", run_ssh)


def cancel(m, runs, item="a"):
    with pytest.raises(SystemExit) as e:
        m.cmd_cancel(argparse.Namespace(runs=runs, item=item))
    return e.value.code


def state(m, rid):
    return m.db().execute("SELECT state, finished FROM runs WHERE id=?", (rid,)).fetchone()


def test_k1_terminal_sends_nothing(m, monkeypatch):
    fake(m, monkeypatch, {})
    assert cancel(m, ["r-term"]) == 0 and m.sent == [] and state(m, "r-term")[0] == "COMPLETED"


def test_k2_already_cancelled_by_hand(m, monkeypatch):
    fake(m, monkeypatch, {"2": "CANCELLED by 49170"})
    assert cancel(m, ["r-gone"]) == 0
    assert not any(c.startswith("scancel") for c in m.sent)
    st, fin = state(m, "r-gone")
    assert st == "CANCELLED" and fin


def test_k3_live_slurm_and_condor(m, monkeypatch):
    fake(m, monkeypatch, {"3": ["PENDING", "CANCELLED"], "4": "IDLE"})
    assert cancel(m, ["r-live", "r-lx"]) == 0
    assert "scancel 3" in m.sent and "condor_rm 4" in m.sent
    assert state(m, "r-live")[0] == "CANCELLED" and state(m, "r-lx")[0] == "CANCELLED" and state(m, "r-lx")[1]


def test_k4_failures_leave_registry(m, monkeypatch):
    fake(m, monkeypatch, {"rc": 1})
    assert cancel(m, ["r-live"]) == 1 and state(m, "r-live")[0] == "PENDING"
    fake(m, monkeypatch, {"3": subprocess.TimeoutExpired(["ssh"], 60)})
    assert cancel(m, ["r-live"]) == 1 and state(m, "r-live")[0] == "PENDING"
    fake(m, monkeypatch, {"3": "client_loop: send disconnect"})      # unreadable answer
    assert cancel(m, ["r-live"]) == 1 and state(m, "r-live")[0] == "PENDING"


def test_k5_other_item_and_unknown_refused(m, monkeypatch, capsys):
    fake(m, monkeypatch, {})
    assert cancel(m, ["r-other", "nope", "r-live"]) == 1
    out = capsys.readouterr().out
    assert "belongs to item 'b'" in out and "not in the registry" in out
    assert state(m, "r-other")[0] == "PENDING" and state(m, "r-live")[0] == "CANCELLED"
    assert not any(" 5" in c for c in m.sent)
    assert cancel(m, ["r-other"], item="b") == 0 and state(m, "r-other")[0] == "CANCELLED"


def test_k6_poll_keeps_cancelled(m, monkeypatch):
    fake(m, monkeypatch, {"3": "COMPLETED"})
    c = m.db(); c.execute("UPDATE runs SET state='CANCELLED' WHERE id='r-live'"); c.commit()
    m.cmd_poll(argparse.Namespace(runs=["r-live"]))
    assert state(m, "r-live")[0] == "CANCELLED" and m.sent == []


def test_k8_sweep_trial_needs_trial_flag(m, monkeypatch):
    fake(m, monkeypatch, {})
    c = m.db(); c.execute("UPDATE runs SET job='sweep/trial_job.sh' WHERE id='r-live'"); c.commit()
    assert cancel(m, ["r-live"]) == 1 and m.sent == [] and state(m, "r-live")[0] == "PENDING"
    with pytest.raises(SystemExit) as e:
        m.cmd_cancel(argparse.Namespace(runs=["r-live"], item="a", trial=True))
    assert e.value.code == 0 and state(m, "r-live")[0] == "CANCELLED"


def test_k9_unknown_id_left_alone(m, monkeypatch, capsys):
    # sacct has no record (purged, wrong cluster): scancel fails, the re-read is still UNKNOWN: nothing written
    fake(m, monkeypatch, {"3": "UNKNOWN", "rc": 1})
    assert cancel(m, ["r-live"]) == 1 and state(m, "r-live")[0] == "PENDING"
    assert "Invalid job id" in capsys.readouterr().out


def test_k10_jean_zay_completed_never_started(m, monkeypatch):
    # cancelled by hand earlier on Jean Zay: sacct reads COMPLETED, Start None: recorded CANCELLED
    fake(m, monkeypatch, {"2": "COMPLETED", "start": "None"})
    assert cancel(m, ["r-gone"]) == 0 and state(m, "r-gone")[0] == "CANCELLED"
    # one that really ran (a start time) and completed: the read stands
    c = m.db(); c.execute("UPDATE runs SET state='PENDING' WHERE id='r-gone'"); c.commit()
    fake(m, monkeypatch, {"2": "COMPLETED"})
    assert cancel(m, ["r-gone"]) == 0 and state(m, "r-gone")[0] == "COMPLETED"
    # the supervisor's read uses the same rule
    fake(m, monkeypatch, {"start": "Unknown"})
    assert m._never_started(SITES["cc"], "9") and not m._never_started(SITES["lx"], "9")


def test_k11_ended_on_its_own_before_the_cancel(m, monkeypatch):
    # seen running, the cancel accepted, the re-read FAILED: it ended before the cancel, the read is recorded
    c = m.db(); c.execute("UPDATE runs SET state='RUNNING', running_seen=1 WHERE id='r-live'"); c.commit()
    fake(m, monkeypatch, {"3": ["RUNNING", "FAILED"]})
    assert cancel(m, ["r-live"]) == 0 and state(m, "r-live")[0] == "FAILED"


def test_k12_unseen_run_that_ended_on_its_own(m, monkeypatch, capsys):
    # never seen running, ended between our read and the cancel (scancel refuses): its COMPLETED stands
    fake(m, monkeypatch, {"3": ["PENDING", "COMPLETED"], "rc": 1})
    assert cancel(m, ["r-live"]) == 0 and state(m, "r-live")[0] == "COMPLETED"
    # Jean Zay: cancel accepted, re-read COMPLETED with no start: ours, CANCELLED, said "cancelled on" (drive.py move)
    c = m.db(); c.execute("UPDATE runs SET state='PENDING' WHERE id='r-live'"); c.commit()
    capsys.readouterr()
    fake(m, monkeypatch, {"3": ["PENDING", "COMPLETED"], "start": "None"})
    assert cancel(m, ["r-live"]) == 0 and state(m, "r-live")[0] == "CANCELLED"
    assert "cancelled on cc" in capsys.readouterr().out


def test_k12b_condor_removed_by_our_cancel(m, monkeypatch, capsys):
    fake(m, monkeypatch, {"4": ["IDLE", "3"]})                  # condor_q JobStatus 3 = REMOVED after condor_rm
    assert cancel(m, ["r-lx"]) == 0 and state(m, "r-lx")[0] == "REMOVED"
    assert "cancelled on lx" in capsys.readouterr().out


def test_k6b_kept_line_parses_for_the_driver(m, monkeypatch, capsys):
    import re
    c = m.db(); c.execute("UPDATE runs SET state='CANCELLED' WHERE id='r-live'"); c.commit()
    m.cmd_poll(argparse.Namespace(runs=["r-live"]))
    line = capsys.readouterr().out
    assert re.search(r"^\s*(\S+)\s+\S+\s+->\s+(\S+)", line, re.M).group(2) == "CANCELLED"   # sweep/drive.py:590
    assert re.search(r"->\s+(\S+)", line).group(1) == "CANCELLED"                              # drive.py:443


def _run(m, monkeypatch, cmd, item=None):
    monkeypatch.setattr(m, "project_of", lambda p: {"local": "/x"})
    monkeypatch.setattr(m, "ensure_gate", lambda sc: None)
    monkeypatch.setattr(m, "holds_env", lambda *a: "")
    monkeypatch.setattr(m, "work_env", lambda *a: "{}")

    def reached(*a, **k):
        raise RuntimeError("reached the site")
    monkeypatch.setattr(m, "run_ssh", reached)
    for f in ("_long_cmd", "run_ssh_input"):
        monkeypatch.setattr(m, f, reached, raising=False)
    monkeypatch.setattr(m.subprocess, "run", reached)
    a = argparse.Namespace(project="FA", site="cc", cmd=["--"] + cmd, quote=False, job=False, recurring=False,
                           item=item, timeout=60, check=False, allow_stale=True)
    m.cmd_run(a)


@pytest.mark.parametrize("cmd", [["scancel", "3"], ["squeue", ";", "scancel", "2", "999"], ["scancel", "3.0"]])
def test_k7_site_run_refuses_cancel_of_registered_run(m, monkeypatch, capsys, cmd):
    with pytest.raises(SystemExit, match="2"):
        _run(m, monkeypatch, cmd, item=["a"])
    assert "site cancel <run-id>" in capsys.readouterr().err


def test_k7b_unregistered_cancel_needs_item_then_passes(m, monkeypatch, capsys):
    with pytest.raises(SystemExit, match="2"):
        _run(m, monkeypatch, ["condor_rm", "999"])              # no item: refused
    assert "name its work item" in capsys.readouterr().err
    with pytest.raises(RuntimeError, match="reached the site"):
        _run(m, monkeypatch, ["scancel", "999"], item=["a"])     # unknown to the registry, item named: goes
    with pytest.raises(RuntimeError, match="reached the site"):
        _run(m, monkeypatch, ["scancel", "1"], item=["a"])       # registered but ended: not ours to guard


# ---- the cancel class closed (design 2, 2026-12-19): the site's scancel/condor_rm gate, records, condor reads
#  G1  the gate's id reading: 123_4, 123_[1-3], 123.0, lists, option values skipped; selectors (-u, --me, -all, a user)
#  G2  the gate refuses ids of another item's live registered run and selectors while runs are live; else runs the real
#      command and logs every id sent with its exit code (sweep_manager cancel's and resubmit_scaling_jobs' argv)
#  G3  record_gate: a cancel record with rc 0 marks the registered live runs among its ids CANCELLED, never goes to
#      gpu_window; rc != 0 leaves the registry to the supervisor
#  G4  site run: an array/list form of a registered live run's id is refused; a selector while runs are live is
#      refused; the command carries CCORCH_CANCEL_OTHER (other items' live base ids) and the gate is required
#  G5  rebalance keeps a sweep whole when its jobs include another item's registered run (no cancel, no MOVED_TO)
#  G6  condor read: queue and history both empty -> UNKNOWN (was COMPLETED); "4 0" COMPLETED, "4 1" FAILED, "3" REMOVED;
#      a failed query -> unread (RuntimeError)
#  G7  a run seen running that its scheduler no longer knows is recorded COMPLETED (its log sorts it), never UNKNOWN
#      for good; G8 record_cancels re-reads (a job ended just before keeps its state) and records whole jobs only
import importlib.util, json as _json, stat


def _gate():
    spec = importlib.util.spec_from_file_location("gate_t", os.path.expanduser("~/.local/bin/site_gate.py"))
    g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
    return g


def test_g1_cancel_ids():
    g = _gate()
    assert g.cancel_ids("scancel", ["123_4", "124_[1-3]", "125,126", "-s", "KILL", "--signal=TERM"]) == (
        ["123", "124", "125", "126"], [])
    assert g.cancel_ids("scancel", ["-u", "joaquin"]) == ([], ["-u"])
    assert g.cancel_ids("scancel", ["--me"])[1] == ["--me"]
    assert g.cancel_ids("condor_rm", ["4567.0", "-name", "bigbird01"]) == (["4567"], [])
    assert g.cancel_ids("condor_rm", ["-all"])[1] == ["-all"] and g.cancel_ids("condor_rm", ["jiturriz"])[1] == ["jiturriz"]


def _real(tmp, rc):
    p = os.path.join(tmp, "realcancel")
    with open(p, "w") as f:
        f.write("#!/bin/sh\nexit %d\n" % rc)
    os.chmod(p, stat.S_IRWXU)
    return p


def test_g2_gate_refuses_and_logs(tmp_path):
    g = _gate()
    log = str(tmp_path / "gate.log")
    env = {"CCORCH_CANCEL_OTHER": "500 501", "CCORCH_CANCEL_LIVE": "1", "CCORCH_GATE_LOG": log, "CCORCH_SITE": "cc"}
    assert g.gate_cancel("scancel", ["499", "500"], env, _real(str(tmp_path), 0)) == 1 and not os.path.exists(log)
    assert g.gate_cancel("scancel", ["-u", "me"], env, _real(str(tmp_path), 0)) == 1
    # sweep_manager.py cancel (scancel <its jids>) and resubmit_scaling_jobs.py (scancel <to_cancel>): pass, logged
    assert g.gate_cancel("scancel", ["700", "701_3"], env, _real(str(tmp_path), 0)) == 0
    assert g.gate_cancel("condor_rm", ["702"], env, _real(str(tmp_path), 1)) == 1
    recs = [_json.loads(l) for l in open(log)]
    assert [(r["cancel"], r["partial"], r["rc"]) for r in recs] == [(["700"], ["701"], 0), (["702"], [], 1)]


def test_g3_record_gate_cancels(m, monkeypatch, capsys):
    fake(m, monkeypatch, {"3": "PENDING"})              # still live at the re-read: ours
    out = "hi\nCCORCH_GPU " + _json.dumps({"cancel": ["3", "999"], "rc": 0, "site": "cc", "t": 5}) + "\n" + \
          "CCORCH_GPU " + _json.dumps({"cancel": ["2"], "rc": 1, "site": "cc"}) + "\n"
    assert m.record_gate("FA", "cc", out) == "hi\n"
    assert state(m, "r-live") == ("CANCELLED", 5) and state(m, "r-gone")[0] == "PENDING"
    assert m.ldb().execute("SELECT COUNT(*) FROM gpu_window").fetchone()[0] == 0
    o = capsys.readouterr().out
    assert "r-live PENDING -> CANCELLED" in o and "exited 1" in o


@pytest.mark.parametrize("cmd", [["scancel", "3_[1-2]"], ["scancel", "999,3"], ["condor_rm", "4.0"]])
def test_g4_site_run_array_forms(m, monkeypatch, capsys, cmd):
    if cmd[0] == "condor_rm":
        monkeypatch.setitem(SITES, "cc", dict(SITES["lx"]))
        c = m.db(); c.execute("UPDATE runs SET site='cc' WHERE id='r-lx'"); c.commit()
    with pytest.raises(SystemExit, match="2"):
        _run(m, monkeypatch, cmd, item=["a"])
    assert "registered runs" in capsys.readouterr().err


def test_g4b_selector_and_env(m, monkeypatch, capsys):
    with pytest.raises(SystemExit, match="2"):
        _run(m, monkeypatch, ["scancel", "-u", "me"], item=["a"])
    assert "cancel by job id" in capsys.readouterr().err
    monkeypatch.setattr(m, "project_of", lambda p: {"local": "/x"})
    monkeypatch.setattr(m, "ensure_gate", lambda sc: None)
    monkeypatch.setattr(m, "holds_env", lambda *a: "")
    monkeypatch.setattr(m, "work_env", lambda *a: "{}")
    a = argparse.Namespace(project="FA", site="cc", cmd=["--", "python", "sweep/rebalance.py"], quote=False,
                           job=False, recurring=False, item=["a"], timeout=60, check=True, allow_stale=True)
    m.cmd_run(a)
    inner = capsys.readouterr().out
    assert "CCORCH_CANCEL_OTHER=5 " in inner and "CCORCH_CANCEL_LIVE=1" in inner   # r-other (item b) only
    assert m._GATE_STAMP in inner                                                   # the gate is required


def test_g5_rebalance_keeps_other_items_runs(monkeypatch):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sweep"))
    import rebalance
    monkeypatch.setenv("CCORCH_CANCEL_OTHER", "500 501")
    assert rebalance._not_others(["499", "500", "501"]) == ["500", "501"]
    assert rebalance._held_back("sw", ["499", "500"]) and not rebalance._held_back("sw", ["499"])
    # release_trials on slurm: a sweep holding another item's registered run is kept whole (no scancel, no MOVED_TO)
    import types
    sent = []
    monkeypatch.setattr(rebalance, "_queue", lambda: {"sw": (0, 2, ["499", "500"]), "ok": (0, 1, ["498"])})
    monkeypatch.setattr(rebalance.subprocess, "run", lambda cmd, **k: sent.append(cmd))
    sd = tempfile.mkdtemp()
    for n in ("sw", "ok"):
        os.makedirs(os.path.join(sd, n))
    monkeypatch.setitem(sys.modules, "siteconf", types.SimpleNamespace(CLUSTER={"scheduler": "slurm"}, SWEEP_DIR=sd))
    rebalance.release_trials("jeanzay", ["sw", "ok"])
    assert sent == [["scancel", "498"]]
    assert not os.path.exists(os.path.join(sd, "sw", "MOVED_TO")) and os.path.exists(os.path.join(sd, "ok", "MOVED_TO"))


def _condor(m, monkeypatch, q, h, qrc=0):
    def run_ssh(sc, cmd, timeout=120, **k):
        if "condor_q" in cmd:
            return 0, "%sCCORCH_RC=%d\n" % (q, qrc)
        return 0, "%sCCORCH_RC=0\n" % h
    monkeypatch.setattr(m, "run_ssh", run_ssh)
    return m._sched_state(SITES["lx"], "4")


def test_g6_condor_reads(m, monkeypatch):
    assert _condor(m, monkeypatch, "", "") == "UNKNOWN"
    assert _condor(m, monkeypatch, "", "4 0\n") == "COMPLETED"
    assert _condor(m, monkeypatch, "", "4 1\n") == "FAILED"
    assert _condor(m, monkeypatch, "", "3 undefined\n") == "REMOVED"
    assert _condor(m, monkeypatch, "2\n", "") == "RUNNING"
    with pytest.raises(RuntimeError):
        _condor(m, monkeypatch, "", "", qrc=1)
    with pytest.raises(RuntimeError):
        _condor(m, monkeypatch, "Error: communication error\n", "")


def test_g7_no_record_settles(m, monkeypatch):
    # seen running, now in neither condor_q nor condor_history: COMPLETED, so the supervisor sorts its log; never seen
    # running: UNKNOWN (pending backstop)
    c = m.db(); c.execute("UPDATE runs SET state='RUNNING', running_seen=1 WHERE id='r-lx'"); c.commit()
    monkeypatch.setattr(m, "run_ssh", lambda sc, cmd, **k: (0, "CCORCH_RC=0\n"))
    m.cmd_poll(argparse.Namespace(runs=["r-lx", "r-live"]))
    assert state(m, "r-lx")[0] == "COMPLETED"
    c.execute("UPDATE runs SET state='IDLE', running_seen=NULL WHERE id='r-lx'"); c.commit()
    m.cmd_poll(argparse.Namespace(runs=["r-lx"]))
    assert state(m, "r-lx")[0] == "UNKNOWN"


def test_g8_record_rereads_and_whole_jobs(m, monkeypatch):
    # rc 0 but the job had completed just before (MinJobAge): the read COMPLETED (with a start) is recorded
    fake(m, monkeypatch, {"3": "COMPLETED"})
    m.record_gate("FA", "cc", "CCORCH_GPU " + _json.dumps({"cancel": ["3"], "rc": 0, "site": "cc"}) + "\n")
    assert state(m, "r-live")[0] == "COMPLETED"
    # one array task cancelled (partial): the run is left to the supervisor
    fake(m, monkeypatch, {"2": "PENDING"})
    m.record_gate("FA", "cc", "CCORCH_GPU " + _json.dumps({"cancel": [], "partial": ["2"], "rc": 0}) + "\n")
    assert state(m, "r-gone")[0] == "PENDING"
    g = _gate()
    assert g.cancel_ids("scancel", ["2_4", "5", "6.0"], with_whole=True)[2] == ["5", "6"]
    assert g.cancel_ids("condor_rm", ["7", "8.1"], with_whole=True)[2] == ["7"]


def test_g9_strict_sacct_and_no_record_timing(m, monkeypatch):
    # slurmdbd down: sacct prints nothing and exits nonzero -> unread, never UNKNOWN; no marker and no answer -> unread
    monkeypatch.setattr(m, "run_ssh", lambda sc, cmd, **k: (0, "CCORCH_RC=1\n"))
    with pytest.raises(RuntimeError):
        m._sched_state(SITES["cc"], "3")
    monkeypatch.setattr(m, "run_ssh", lambda sc, cmd, **k: (255, ""))
    with pytest.raises(RuntimeError):
        m._sched_state(SITES["cc"], "3")
    monkeypatch.setattr(m, "run_ssh", lambda sc, cmd, **k: (0, "CCORCH_RC=0\n"))
    assert m._sched_state(SITES["cc"], "3") == "UNKNOWN"
    # seen running 10 min ago with 1 h wall: a forgotten job stays UNKNOWN; past wall + 1 h: COMPLETED
    import time as _t
    c = m.db(); c.execute("UPDATE runs SET state='RUNNING', running_seen=?, wall_s=3600 WHERE id='r-live'",
                          (int(_t.time()) - 600,)); c.commit()
    assert m._no_record(c, "r-live", "UNKNOWN") == "UNKNOWN"
    c.execute("UPDATE runs SET running_seen=? WHERE id='r-live'", (int(_t.time()) - 3 * 3600,)); c.commit()
    assert m._no_record(c, "r-live", "UNKNOWN") == "COMPLETED" and m._no_record(c, "r-live", "RUNNING") == "RUNNING"


@pytest.mark.parametrize("cmd", [["command", "-v", "scancel", "condor_rm", "sbatch"], ["grep", "-n", "scancel", "sweep/x.py"],
                                 ["ls", "~/.ccorch/bin/scancel"], ["grep", "-n", "'scancel'", "sweep/x.py"]])
def test_g10_naming_a_cancel_is_no_cancel(m, monkeypatch, cmd):
    # 2026-12-19 live misfire: `site run ... -- command -v scancel condor_rm sbatch` was refused as a selector cancel
    with pytest.raises(RuntimeError, match="reached the site"):
        _run(m, monkeypatch, cmd, item=["a"])


@pytest.mark.parametrize("cmd,refused", [(["timeout", "30", "scancel", "3"], True), (["true", "&&", "condor_rm", "4"], True),
                                         (["bash", "-c", "'scancel 3'"], True), (["sh", "-c", '"scancel 3"'], True),
                                         (["echo", "3", "|", "xargs", "scancel"], False)])
def test_g10b_command_position_forms(m, monkeypatch, cmd, refused):
    # after timeout / && the ids are read and refused; xargs takes its ids on stdin: left to the site's gate
    if "condor_rm" in cmd:
        monkeypatch.setitem(SITES, "cc", dict(SITES["lx"]))
        c = m.db(); c.execute("UPDATE runs SET site='cc' WHERE id='r-lx'"); c.commit()
    with pytest.raises(SystemExit if refused else RuntimeError):
        _run(m, monkeypatch, cmd, item=["a"])


def test_g11_long_sacct_and_poll_timeout(m, monkeypatch):
    # an array's many lines (no remote head, so no SIGPIPE exit): the first line's state; a poll whose ssh times out
    # keeps the recorded state and goes on to the next run
    monkeypatch.setattr(m, "run_ssh", lambda sc, cmd, **k: (0, "RUNNING\n" + "PENDING\n" * 500 + "CCORCH_RC=0\n"))
    assert m._sched_state(SITES["cc"], "3") == "RUNNING"

    def run_ssh(sc, cmd, **k):
        if "'3'" in cmd or " 3 " in cmd:
            raise subprocess.TimeoutExpired(["ssh"], 60)
        return 0, "CANCELLED by 1\nCCORCH_RC=0\n"
    monkeypatch.setattr(m, "run_ssh", run_ssh)
    m.cmd_poll(argparse.Namespace(runs=["r-live", "r-gone"]))
    assert state(m, "r-live")[0] == "PENDING" and state(m, "r-gone")[0] == "CANCELLED"
