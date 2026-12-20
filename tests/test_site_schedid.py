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
