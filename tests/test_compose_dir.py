"""compose_dir prefers JOBSCRATCH (Jean Zay's per-job fsn1 dir) over TMPDIR: a JZ GPU node's /tmp filled at 7 pools
of a 1411-pool recipe (FA-jeanzay-fea9296d)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mix_compose  # noqa: E402


def test_jobscratch_first(tmp_path, monkeypatch):
    job, tmp = tmp_path / "job", tmp_path / "tmp"
    job.mkdir(); tmp.mkdir()
    monkeypatch.setenv("JOBSCRATCH", str(job)); monkeypatch.setenv("TMPDIR", str(tmp))
    assert mix_compose.compose_dir() == os.path.join(job, "amp_mix_compose")
    monkeypatch.delenv("JOBSCRATCH")
    assert mix_compose.compose_dir() == os.path.join(tmp, "amp_mix_compose")
