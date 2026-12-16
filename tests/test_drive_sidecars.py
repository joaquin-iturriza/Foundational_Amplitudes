"""drive.py places no trial on a site whose pools lack the Born sidecars the trials read (E27667: Jean Zay held the
t t~ one-loop pools without them, 12 step-7 trials failed), and submits no prebuild for them (it makes no Born)."""
import sys, os, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sweep"))
from sweep import drive
import sweep_manager


def test_missing_sidecars(tmp_path):
    pool = str(tmp_path / "ee_ttbar_nlo_350-1000GeV_val_amplitudes.npy")
    ext = (".born.npy", ".born.npy.json")
    assert sweep_manager._missing_sidecars(pool, ext) == [pool[:-4] + e for e in ext]
    open(pool[:-4] + ".born.npy", "w").close()
    assert sweep_manager._missing_sidecars(pool, ext) == [pool[:-4] + ".born.npy.json"]
    loop = str(tmp_path / "gg_hh_loop_250-1000GeV_val_amplitudes.npy")   # loop-induced: no Born
    assert sweep_manager._missing_sidecars(loop, ext) == []
    assert sweep_manager._missing_sidecars(loop, (".alphas.npy",)) == [loop[:-4] + ".alphas.npy"]


def test_drive_refuses_site_without_sidecars(monkeypatch):
    calls = []
    out = {"run": "python -c \"... print('CACHED' ...) 'NOSIDECAR=%s' ...\"\nCACHED\nNOSIDECAR=/d/x_val_amplitudes.born.npy\n"}

    def fake_site(*a, **k):
        calls.append(a[0])
        return out.get(a[0], "")
    monkeypatch.setattr(drive, "site", fake_site)
    monkeypatch.setattr(drive.Sweep, "PREBUILD", {})
    sw = drive.Sweep.__new__(drive.Sweep)
    sw.name, sw.spec, sw.seed, sw.st = "a", "recipes/r.yaml", 42, {"trials": {}, "prebuild": {}}
    sw.sidecars = (".born.npy", ".born.npy.json")
    sw.save = lambda: None
    sw.cfg = {"fixed_params": {}, "paths": {"project_dir": "/p"}}
    a = types.SimpleNamespace(dry_run=False, item="i", prebuild_disk_gb=1.0)
    assert not sw.data_ready("jeanzay", a)
    assert "submit" not in calls and sw.st["prebuild"].get("jeanzay") != "ok"
    out["run"] = "CACHED\n\nAUDIT_OK\n"              # sidecars copied, pools audited: the site is ready
    assert sw.data_ready("jeanzay", a) and sw.st["prebuild"]["jeanzay"] == "ok"


def test_ok_prebuild_still_checks_sidecars(monkeypatch):
    out = {"run": "CACHED\nNOSIDECAR=/d/x.born.npy\n"}
    monkeypatch.setattr(drive, "site", lambda *a, **k: out.get(a[0], ""))
    monkeypatch.setattr(drive.Sweep, "PREBUILD", {})
    sw = drive.Sweep.__new__(drive.Sweep)
    sw.name, sw.spec, sw.seed, sw.st = "a", "recipes/r.yaml", 42, {"trials": {}, "prebuild": {"jeanzay": "ok"}}
    sw.sidecars, sw.save = (".born.npy",), lambda: None
    sw.cfg = {"fixed_params": {}, "paths": {"project_dir": "/p"}}
    a = types.SimpleNamespace(dry_run=False, item="i", prebuild_disk_gb=1.0)
    assert not sw.data_ready("jeanzay", a)
    monkeypatch.setattr(drive, "AUDIT_RECHECK_S", 0)
    out["run"] = "CACHED\nAUDIT_OK\n"
    assert sw.data_ready("jeanzay", a) and sw.data_ready("jeanzay", a)


def test_drive_refuses_site_without_parent_run(monkeypatch):
    out = {"run": "no such directory\n"}
    monkeypatch.setattr(drive, "site", lambda *a, **k: out.get(a[0], ""))
    monkeypatch.setattr(drive.Sweep, "PREBUILD", {})
    sw = drive.Sweep.__new__(drive.Sweep)
    sw.name, sw.spec, sw.seed, sw.st = "a", None, 42, {"trials": {}, "prebuild": {}}
    sw.cfg = {"fixed_params": {}, "paths": {"project_dir": "/p"}, "base_config": "/p/runs/parent"}
    a = types.SimpleNamespace(dry_run=False, item="i", prebuild_disk_gb=1.0)
    assert not sw.data_ready("lxplus", a)
    monkeypatch.setattr(drive, "AUDIT_RECHECK_S", 0)
    out["run"] = "PARENT_OK\n"                       # site-copied: the site takes trials
    assert sw.data_ready("lxplus", a)


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
