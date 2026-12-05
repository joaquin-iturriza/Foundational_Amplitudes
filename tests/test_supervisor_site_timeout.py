"""A site whose ssh times out is skipped for the pass, never aborting it (E18117); its helpers return the default."""
import importlib.machinery, importlib.util, os, subprocess, sys

BIN = os.path.expanduser("~/.local/bin/site")


def _site():
    loader = importlib.machinery.SourceFileLoader("site_tool_to", BIN)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader("site_tool_to", loader))
    loader.exec_module(m)
    return m


def test_timeout_skips_site():
    m = _site()
    sc = {"ssh": "jean-zay", "scheduler": "slurm"}

    def hang():
        raise subprocess.TimeoutExpired(["ssh", "jean-zay"], 60)
    assert m._site_timed_out(sc, hang) is None
    assert "jean-zay" in m._TIMED_OUT
    assert m._site_timed_out({"ssh": "cc"}, lambda: "ok") == "ok" and "cc" not in m._TIMED_OUT


def test_cancelled_by_user_is_cancelled(monkeypatch):
    m = _site()
    monkeypatch.setattr(m, "run_ssh", lambda *a, **k: (0, "CANCELLED by 306910\n"))   # sacct on Jean Zay, a scancelled pending job
    assert m._sched_state({"scheduler": "slurm"}, "1121301") == "CANCELLED"
