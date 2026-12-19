"""drive.py submits one pool prebuild per recipe and site, shared by every sweep on that recipe (FA-lxplus-0318f5c2:
four searches on one recipe each submitted a prebuild and raced)."""
import sys, os, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sweep import drive


def _sweep(name):
    sw = drive.Sweep.__new__(drive.Sweep)
    sw.name, sw.spec, sw.seed, sw.st = name, "recipes/r.yaml", 42, {"trials": {}, "prebuild": {}}
    sw.sidecars = ()
    sw.cfg = {"paths": {"project_dir": "/p"}}         # no base_config or parent: parent_ok needs no read
    sw.save = lambda: None
    return sw


def test_one_prebuild_per_recipe_and_site(monkeypatch):
    calls = []

    def fake_site(*a, **k):
        calls.append(a[0])
        if a[0] == "run":
            return "MISSING"
        if a[0] == "submit":
            return "  run FA-lxplus-x1  (condor job 1)"
        if a[0] == "poll":
            return "  FA-lxplus-x1  RUNNING -> RUNNING"
        return ""
    monkeypatch.setattr(drive, "site", fake_site)
    monkeypatch.setattr(drive.Sweep, "PREBUILD", {})
    a = types.SimpleNamespace(dry_run=False, item="i", prebuild_disk_gb=1.0)
    s1, s2 = _sweep("a"), _sweep("b")
    assert not s1.data_ready("lxplus", a)
    assert not s2.data_ready("lxplus", a)
    assert calls.count("submit") == 1 and s2.st["prebuild"]["lxplus"]["rid"] == "FA-lxplus-x1"
