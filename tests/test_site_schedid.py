"""`site submit` records the scheduler id from the line that carries it, never the first line (agent_redesign step 52,
2026-12-20): runs registered with 'gzip: stdin: not in gzip format' or an sbatch SPS WARNING as sched_id could never
end in the registry. Code under test: parse_sched_id in ~/.local/bin/site.
Run:  .venv-cpu/bin/python -m pytest tests/test_site_schedid.py
"""
import _tmpdir  # noqa: F401
import os, sys, tempfile
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_run_done_waiter import load_site      # noqa: E402

SPS = "sbatch: WARNING: due to an incident affecting SPS storage, jobs may remain pending"
SLURM, CONDOR = {"scheduler": "slurm"}, {"scheduler": "condor"}


@pytest.fixture(scope="module")
def m():
    return load_site(tempfile.mkdtemp())


@pytest.mark.parametrize("out,want", [
    ("gzip: stdin: not in gzip format\n12345\n", "12345"),
    ("gzip: stdin: unexpected end of file\n12345;jean-zay\ngzip: stdin: unexpected end of file\n", "12345;jean-zay"),
    (SPS + "\n2187126\n", "2187126"),
    (SPS + "\nSubmitted batch job 77\n", "77"),
    ("12345\n", "12345"),
    ("gzip: stdin: not in gzip format\n", None),
    (SPS + "\n", None),
    ("", None),
])
def test_slurm(m, out, want):
    assert m.parse_sched_id(SLURM, out) == want


def test_condor(m):
    assert m.parse_sched_id(CONDOR, "gzip: stdin: not in gzip format\n1 job(s) submitted to cluster 987654.\n") == "987654"
    assert m.parse_sched_id(CONDOR, "gzip: stdin: not in gzip format\n") is None


def test_close_only_a_row_without_a_scheduler_id(m):
    """`site close` records the hand-read state of a run whose sched_id is a submit-output line, and refuses a real id."""
    c = m.ldb()
    for rid, sid in (("r-bad", "gzip: stdin: not in gzip format"), ("r-ok", "123")):
        c.execute("INSERT INTO runs (id,project,site,state,sched_id,item) VALUES (?,?,?,?,?,?)",
                  (rid, "FA", "jeanzay", "UNKNOWN", sid, "it"))
    c.commit()
    ns = lambda run, item="it", state="CANCELLED": type("A", (), dict(run=run, item=item, state=state, evidence="ev"))
    for bad in (ns("r-ok"), ns("r-bad", item="other"), ns("r-bad", state="RUNNING"), ns("r-none")):
        with pytest.raises(SystemExit):
            m.cmd_close(bad)
    assert m.ldb().execute("SELECT state FROM runs WHERE id='r-bad'").fetchone()[0] == "UNKNOWN"
    m.cmd_close(ns("r-bad"))
    st, fin, note = m.ldb().execute("SELECT state,finished,note FROM runs WHERE id='r-bad'").fetchone()
    assert st == "CANCELLED" and fin and "ev" in note
