"""`site`'s scheduler state of a job array (2026-12-23: arrays 791729 and a5269492 on CC-IN2P3 read COMPLETED while tasks
still ran, the first sacct line being a finished task; the dependent combine job then failed). `_sched_state` reads every
task line / proc and gives one state: a live task keeps the array live; ended only when all ended.

  slurm: all done; done + running; done + pending range; failed while others run; failed all ended; requeued; cancelled
         mixed; no answer (unknown); a single job; a long array (g11 of test_site_cancel)
  condor: one proc; a cluster with procs in the queue (finished ones are in the history); all in history, one nonzero exit
Run:  .venv-cpu/bin/python -m pytest tests/test_site_array_state.py
"""
import _tmpdir  # noqa: F401
import os, sys, tempfile
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_run_done_waiter import load_site      # noqa: E402

CC = {"scheduler": "slurm", "ssh": "cc", "root": "/r"}
LX = {"scheduler": "condor", "ssh": "lx", "root": "/r"}


@pytest.fixture
def m():
    return load_site(tempfile.mkdtemp())


def slurm(m, monkeypatch, lines):
    monkeypatch.setattr(m, "run_ssh", lambda sc, cmd, **k: (0, "".join(l + "\n" for l in lines) + "CCORCH_RC=0\n"))
    return m._sched_state(CC, "791729")


@pytest.mark.parametrize("lines,want", [
    (["COMPLETED"] * 30, "COMPLETED"),
    (["COMPLETED"], "COMPLETED"),                                      # a single job
    (["RUNNING"], "RUNNING"),
    (["COMPLETED"] * 3 + ["RUNNING"] + ["COMPLETED"] * 3, "RUNNING"),   # the misfire: first line done, a task running
    (["COMPLETED", "PENDING", "COMPLETED"], "PENDING"),                 # a pending range is one line
    (["COMPLETED", "PENDING", "RUNNING"], "RUNNING"),
    (["FAILED", "RUNNING", "COMPLETED"], "RUNNING"),                    # failed while others run: not ended yet
    (["COMPLETED", "FAILED", "COMPLETED"], "FAILED"),                   # all ended, one failed
    (["CANCELLED+", "COMPLETED"], "CANCELLED+"),
    (["CANCELLED", "TIMEOUT", "COMPLETED"], "TIMEOUT"),                 # a failure outranks a cancel
    (["COMPLETED", "REQUEUED"], "REQUEUED"),                            # a requeued task is live
    (["COMPLETED", "REQUEUED", "RUNNING"], "RUNNING"),
    (["COMPLETED", "COMPLETING"], "COMPLETING"),
    (["UNKNOWN"], "UNKNOWN"),
    (["COMPLETED", "DEADLINE"], "DEADLINE"),                            # slurm end states that were missing from TERMINAL
    (["COMPLETED", "PREEMPTED"], "PREEMPTED"),
    (["COMPLETED", "REVOKED"], "REVOKED"),
    (["DEADLINE", "RUNNING"], "RUNNING"),
])
def test_slurm(m, monkeypatch, lines, want):
    assert slurm(m, monkeypatch, lines) == want


def test_slurm_empty_answer_is_unknown(m, monkeypatch):
    assert slurm(m, monkeypatch, []) == "UNKNOWN"      # sacct exit 0, no record (a task missing from the answer is no state)


def test_slurm_garbage_line_anywhere_refused(m, monkeypatch):
    with pytest.raises(RuntimeError):
        slurm(m, monkeypatch, ["COMPLETED", "client_loop: send disconnect"])


def condor(m, monkeypatch, queue, history=()):
    def run_ssh(sc, cmd, **k):
        body = queue if "condor_q" in cmd else history
        return 0, "".join(l + "\n" for l in body) + "CCORCH_RC=0\n"
    monkeypatch.setattr(m, "run_ssh", run_ssh)
    return m._sched_state(LX, "55")


@pytest.mark.parametrize("queue,history,want", [
    (["2"], [], "RUNNING"),                                  # a single job
    (["4", "2", "1"], [], "RUNNING"),                        # array procs: running + idle (+ a stale completed)
    (["1", "1"], [], "IDLE"),
    (["1", "4"], [], "IDLE"),
    ([], ["4 0"], "COMPLETED"),
    ([], ["4 0", "4 0", "4 0"], "COMPLETED"),
    ([], ["4 0", "4 1", "4 0"], "FAILED"),                   # all in history, one nonzero exit
    ([], ["4 0", "3 undefined"], "REMOVED"),
    ([], [], "UNKNOWN"),                                     # history rotated
])
def test_condor(m, monkeypatch, queue, history, want):
    assert condor(m, monkeypatch, queue, history) == want


@pytest.mark.parametrize("st", ["DEADLINE", "PREEMPTED", "REVOKED"])
def test_end_states_are_terminal_and_failures(m, st):
    assert st in m.TERMINAL and m._wait_failed(st)


@pytest.mark.parametrize("starts,want", [
    (["Unknown", "Unknown"], True),                       # an array cancelled while all pending (Jean Zay reads it COMPLETED)
    (["2026-12-19T10:00:00", "Unknown"], True),           # first task started, the rest cancelled pending (read COMPLETED)
    (["Unknown", "2026-12-19T10:00:00"], True),           # first task never started, a later one did
    (["2026-12-19T10:00:00", "2026-12-19T11:00:00"], False),   # every task started: a real completion
    ([], False),                                          # no answer: the recorded read stands
])
def test_never_started_reads_every_task(m, monkeypatch, starts, want):
    monkeypatch.setattr(m, "run_ssh", lambda sc, cmd, **k: (0, "".join(l + "\n" for l in starts)))
    assert m._never_started(CC, "791729") is want


def test_every_list_of_ended_states_covers_site_terminal(m):
    """The lists kept apart from `site`'s TERMINAL (they drifted: REVOKED, DEADLINE, PREEMPTED, BOOT_FAIL missing)."""
    import importlib.util
    lists = {}
    for rel, name in [("tools/collect_run.py", "FINISHED"), ("tools/needs_worker.py", "ENDED"),
                      ("tools/studies_index.py", "ENDED"), ("tools/outbox.py", "ENDED")]:
        src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), rel)).read()
        import re, ast
        lists[rel] = set(ast.literal_eval(re.search(r"^%s = (.*?)\n(?=\S)" % name, src, re.M | re.S).group(1).replace("\n", " ")))
    sr = open(os.path.join(os.path.dirname(m.__file__) if hasattr(m, "__file__") else os.path.expanduser("~/.local/bin"),
                           "site_runends.py")).read()
    lists["site_runends.py"] = set(ast.literal_eval(re.search(r"^WAIT_ENDED = (.*?)\n(?=\S|$)", sr, re.M | re.S).group(1).replace("\n", " ")))
    for rel, got in lists.items():
        assert set(m.TERMINAL) <= got, (rel, sorted(set(m.TERMINAL) - got))
