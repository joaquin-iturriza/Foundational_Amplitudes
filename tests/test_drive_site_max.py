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
