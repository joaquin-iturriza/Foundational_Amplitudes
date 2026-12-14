"""drive.py places no trial on a site whose pools fail the audit gate the trial asks for (s4bft 2026-12-14: pools
copied to Jean Zay, never audited there, failed every trial at load); sweep_manager._audit_refusals reads the ask."""
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "sweep"), os.path.join(ROOT, "tools")]


def test_refusals_follow_the_trials_ask(tmp_path, monkeypatch):
    import sweep_manager as sm
    fake = types.ModuleType("audit_pools")
    fake.gate = lambda specs: [("pool.npy", "never audited")]
    monkeypatch.setitem(sys.modules, "audit_pools", fake)
    base = tmp_path / "parent"
    base.mkdir()
    (base / "config.yaml").write_text("data:\n  require_audit: true\n")
    assert sm._audit_refusals("r.yaml", None, str(base)) == [("pool.npy", "never audited")]   # the parent's ask
    assert sm._audit_refusals("r.yaml", "false", str(base)) == []                            # its own wins
    (base / "config.yaml").write_text("data:\n  require_audit: false\n")
    assert sm._audit_refusals("r.yaml", None, str(base)) == []
    assert sm._audit_refusals("r.yaml", True) == [("pool.npy", "never audited")]


def test_driver_holds_trials_on_refusal(monkeypatch):
    import drive
    sw = drive.Sweep.__new__(drive.Sweep)
    sw.spec, sw.name = "recipes/r.yaml", "s"
    sw.cfg = {"fixed_params": {}, "base_config": "/home/x/FA/runs/p", "paths": {"project_dir": "/home/x/FA"}}
    sent = []
    out = {"v": "AUDIT_REFUSED 38 a.npy never audited"}
    monkeypatch.setattr(drive, "site", lambda *a, **k: sent.append(a) or out["v"])
    monkeypatch.setattr(drive, "log", lambda *a: None)
    drive.Sweep.PREBUILD.clear()
    assert not sw.audited("jeanzay")
    assert "'runs/p'" in sent[0][-1]            # the base config as the site's checkout holds it
    assert not sw.audited("jeanzay") and len(sent) == 1   # a refusal is not asked again before AUDIT_RECHECK_S
    drive.Sweep.PREBUILD.clear()
    out["v"] = "AUDIT_OK"
    assert sw.audited("jeanzay") and sw.audited("jeanzay") and len(sent) == 2   # a pass is kept


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
