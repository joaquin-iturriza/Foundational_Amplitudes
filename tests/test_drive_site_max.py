"""DRIVE_SITE_MAX: the driver leaves CC slots under the 100-job submit cap for other work (qn_embedding, 2026-12-16)."""
import json
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sweep"))
import drive  # noqa: E402


def test_site_max_caps_plan(monkeypatch):
    pick = {"plan": {"ccin2p3": 8}, "rows": [{"site": "ccin2p3", "cap": 100, "cap_left": 9, "state": "UP"}]}
    monkeypatch.setattr(drive, "site", lambda *a, **k: json.dumps(pick))
    s0 = types.SimpleNamespace(mem="11G", cpus=4, hours=0.5, gpu_min_mem=None)
    a = types.SimpleNamespace(sites=None, allow_jeanzay=False)
    monkeypatch.setenv("DRIVE_SITE_MAX", "ccin2p3=94")
    order, _ = drive.plan(8, [s0], a)
    assert order == ["ccin2p3"] * 3          # 91 ours, at most 94
    monkeypatch.delenv("DRIVE_SITE_MAX")
    assert drive.plan(8, [s0], a)[0] == ["ccin2p3"] * 8


def test_file_quota_drops_jeanzay(monkeypatch):
    """Jean Zay WORK at 97% of its 500k-file project quota sends no trial there (E31363: Errno 122, 2026-12-15)."""
    pick = {"plan": {"jeanzay": 5, "ccin2p3": 2}, "rows": []}
    pid = "  run jeanzay:/x $ lfs project -d .\n20305284 P .\n"

    def fake(*a, **k):
        if a[:5] == ("run", "jeanzay", "FA", "--", "lfs") and a[5] == "project":
            return pid
        if a[0] == "run":
            return "  run ... $ lfs quota\n               . 224576940  5368709120 5368709120       -  %d   500000  500000       -\n" % files
        return json.dumps(pick)
    monkeypatch.setattr(drive, "site", fake)
    s0 = types.SimpleNamespace(mem="11G", cpus=4, hours=0.5, gpu_min_mem=None)
    a = types.SimpleNamespace(sites=None, allow_jeanzay=True)
    both = ["jeanzay"] * 5 + ["ccin2p3"] * 2
    for files, want in ((424006, both), (485000, ["ccin2p3"] * 2), (497952, ["ccin2p3"] * 2)):
        drive._full.clear()
        assert drive.plan(7, [s0], a)[0] == want
    drive._full.clear()
    monkeypatch.setattr(drive, "site", lambda *a, **k: "" if a[0] == "run" else json.dumps(pick))   # no answer: not full
    assert drive.plan(7, [s0], a)[0] == both
