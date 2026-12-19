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
import argparse, os, subprocess, sys, tempfile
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
        a = answers.get(cmd.split()[1 if cmd.startswith("condor") else 2].strip("'"), "PENDING")
        if isinstance(a, list):
            a = a.pop(0) if len(a) > 1 else a[0]
        if isinstance(a, Exception):
            raise a
        return 0, {"PENDING": "PENDING", "IDLE": "1", "UNKNOWN": ""}.get(a, a) + "\n"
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
