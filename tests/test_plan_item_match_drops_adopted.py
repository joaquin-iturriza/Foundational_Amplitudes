"""plan item --match drops the sweeps reconcile_sweeps adopted under the old match that the new one no longer fits
(hp_defaults, 2026-12-14: its match "*" had adopted 568 other entries' sweeps, which blocked plan done). Sweeps
recorded by hand (no "found") and adopted ones that still fit stay."""
import contextlib, os, sys, types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import plan


def test_narrowed_match_drops_adopted(monkeypatch):
    d = {"entries": [{"id": "x", "match": "*", "decisions": ["D1"]}]}
    st = {"x": {"sweeps": [{"site": "s", "name": "tp3_other", "at": "t", "found": "t"},
                           {"site": "s", "name": "hp_scan_1", "at": "t", "found": "t"},
                           {"site": "s", "name": "tp3_mine", "at": "t"}]}}
    monkeypatch.setattr(plan, "transaction", contextlib.contextmanager(lambda: (yield d, st)))
    monkeypatch.setattr(plan, "decision", lambda did: {"in_force": True, "kind": "approve"})
    monkeypatch.setattr(plan, "covers_name", lambda dd, eid: True)
    monkeypatch.setattr(plan, "ensure_item", lambda e, did: (True, ""))
    plan.cmd_item(types.SimpleNamespace(id="x", match="hp_scan_*", decision="D1"))
    assert [x["name"] for x in st["x"]["sweeps"]] == ["hp_scan_1", "tp3_mine"]
    assert d["entries"][0]["match"] == "hp_scan_*"
