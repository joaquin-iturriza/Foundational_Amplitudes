"""site logs / the run-end log read / the summary read find a run's log by its scheduler id bounded on both sides
(2026-12-15: CC's 4-digit id 4321 is a substring of the older 8-digit 18432177, and `*4321*` returned that run's log,
whose RESULT_JSON sweep/drive.py then took as an ft_edge trial's)."""
import importlib.machinery, importlib.util, os, subprocess
import pytest

SITE = os.path.expanduser("~/.local/bin/site")


@pytest.fixture(scope="module")
def site():
    l = importlib.machinery.SourceFileLoader("site_idglob", SITE)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(l.name, l))
    l.exec_module(m)
    return m


def names(tmp_path, cmd):
    r = subprocess.run(cmd, shell=True, cwd=tmp_path, capture_output=True, text=True)
    return sorted(os.path.basename(x) for x in r.stdout.split())


@pytest.fixture
def logs(tmp_path):
    for n in ("trial_0007-4321.out", "4321.err", "job_4321", "old_trial-18432177.out", "x-43210.out", "slurm-14321.out"):
        (tmp_path / n).write_text("RESULT_JSON {}\n")
    return tmp_path


def test_find_takes_only_the_bounded_id(site, logs):
    got = names(logs, "find . -maxdepth 3 %s" % site.id_find("4321"))
    assert got == ["4321.err", "job_4321", "trial_0007-4321.out"], got


def test_ls_takes_only_the_bounded_id(site, logs):
    assert names(logs, "ls %s 2>/dev/null" % site.id_ls("4321")) == ["4321.err", "job_4321", "trial_0007-4321.out"]
    assert names(logs, "ls %s 2>/dev/null" % site.id_ls("4321", ".out")) == ["trial_0007-4321.out"]
    assert names(logs, "find . %s" % site.id_find("18432177")) == ["old_trial-18432177.out"]


def test_condor_read_and_non_digit_id(site):
    l = importlib.machinery.SourceFileLoader("rx_idglob", os.path.expanduser("~/.local/bin/site_runends.py"))
    rx = importlib.util.module_from_spec(importlib.util.spec_from_loader(l.name, l))
    l.exec_module(rx)
    cmd = rx.condor_log_read_cmd("4321.0", {"error_patterns": ["Error"], "end_markers": ["RESULT_JSON"],
                                            "limit_line": "DUE TO TIME LIMIT"}, site)
    assert "*4321.0*" not in cmd and "*[!0-9]4321.0[!0-9]*.err" in cmd
    assert site.id_globs("sbatch: WARNING: due to an incident") == ("no-log-for-a-non-numeric-scheduler-id",)
