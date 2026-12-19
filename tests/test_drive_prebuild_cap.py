"""drive.py resubmits a failing pool build at most PREBUILD_MAX_TRIES times per recipe and site, then leaves it."""
import sys, os, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sweep import drive


def test_prebuild_capped(monkeypatch):
    calls = []

    def fake_site(*a, **k):
        calls.append(a[0])
        return {"run": "MISSING", "submit": "  run FA-x-1  (job 1)", "poll": "  FA-x-1  RUNNING -> FAILED"}.get(a[0], "")
    monkeypatch.setattr(drive, "site", fake_site)
    monkeypatch.setattr(drive.Sweep, "PREBUILD", {})
    sw = drive.Sweep.__new__(drive.Sweep)
    sw.name, sw.spec, sw.seed, sw.st = "a", "recipes/r.yaml", 42, {"trials": {}, "prebuild": {}}
    sw.sidecars = ()
    sw.cfg = {"paths": {"project_dir": "/p"}}         # no base_config or parent: parent_ok needs no read
    sw.save = lambda: None
    a = types.SimpleNamespace(dry_run=False, item="i", prebuild_disk_gb=1.0)
    for _ in range(12):                                 # submit, poll FAILED (cleared), submit, ...
        assert not sw.data_ready("jeanzay", a)
    assert calls.count("submit") == drive.PREBUILD_MAX_TRIES == 3
    assert not sw.data_ready("lxplus", a) and calls.count("submit") == 4   # another site has its own count
