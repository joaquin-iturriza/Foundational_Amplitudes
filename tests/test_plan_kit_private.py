"""A design recorded on kit_twoloop_data lands only in the gitignored backups file, never in plan.yaml (D808)."""
import _tmpdir  # noqa: F401
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import plan  # noqa: E402


def test_design_goes_only_to_backups(tmp_path, monkeypatch):
    monkeypatch.setattr(plan, "PLAN_FILE", str(tmp_path / "plan" / "plan.yaml"))
    d = {"entries": [{"id": "kit_twoloop_data", "title": "t", "status": "running",
                      "designs": [{"question": "SECRETTEXT 1.23e-4"}], "next": {"1": "SECRETTEXT"}},
                     {"id": "other", "designs": [{"question": "PUBLICTEXT"}]}]}
    out = plan._kit_split(d)
    pub = str(out)
    assert "SECRETTEXT" not in pub and "PUBLICTEXT" in pub
    assert out["entries"][0]["private"] == plan.KIT_FILE
    assert "SECRETTEXT" in open(tmp_path / plan.KIT_FILE).read()
    back = {"entries": [dict(out["entries"][0])]}
    plan._kit_merge(back)
    assert back["entries"][0]["designs"] == d["entries"][0]["designs"]
