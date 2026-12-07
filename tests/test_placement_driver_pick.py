"""guardrails step 3: an owner's `site pick` survives a driver's in-loop pick. drive.py's re-pick wrote
~/.local/share/ccorch/placement/FA.json over the owner's quota, so submit_guard refused the owner's next
`site submit <site>`. Scripted pickers now pass --no-record (their own `site submit` runs pass no placement guard)."""
import _tmpdir  # noqa: F401
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
import submit_guard as g  # noqa: E402
import sweep.drive as dr  # noqa: E402


def test_owner_pick_survives_driver_repick(monkeypatch):
    home = tempfile.mkdtemp()
    monkeypatch.setenv("HOME", home)
    pl = os.path.join(home, ".local", "share", "ccorch", "placement")
    os.makedirs(pl)
    f = os.path.join(pl, "FA.json")
    json.dump({"project": "FA", "site": "ccin2p3", "quota": {"ccin2p3": 3}, "ts": int(time.time())}, open(f, "w"))

    def fake_site(*args, **k):        # `site pick` as ~/.local/bin/site cmd_pick: records unless --no-record
        plan = {"lxplus": 2}
        if "--no-record" not in args:
            json.dump({"project": "FA", "site": "lxplus", "quota": plan, "ts": int(time.time())}, open(f, "w"))
        return json.dumps({"plan": plan, "rows": [{"site": "lxplus", "slots_now": 9}]})

    monkeypatch.setattr(dr, "site", fake_site)
    monkeypatch.setattr(dr, "log", lambda *a: None)
    s0 = types.SimpleNamespace(mem="8G", cpus=2, hours=1.0, gpu_min_mem=None)
    a = types.SimpleNamespace(sites=[], allow_jeanzay=False)
    assert dr.plan(2, [s0], a)[0] == ["lxplus", "lxplus"]     # the driver still gets its own allotment
    assert g.spend_unit("FA", "ccin2p3") == "ok"                 # the owner's unit is still there
    assert json.load(open(f))["quota"] == {"ccin2p3": 2}


def test_every_scripted_pick_does_not_record():
    """a script or tool that picks and then submits itself must not overwrite the quota agents submit under"""
    out = subprocess.run(["git", "grep", "-nE", r"site\b.{0,6}pick", "--", "sweep", "scripts", "analysis", "tools",
                          "recipes"], cwd=ROOT, stdout=subprocess.PIPE, text=True).stdout
    bad, n = [], 0
    for l in out.splitlines():
        path, i, code = l.split(":", 2)
        if "help=" in code or not re.search(r"""(^|[$(\s"'\[])site["',\s]+pick["',\s]+FA""", code.split("#")[0]):
            continue
        n += 1
        call = "".join(open(os.path.join(ROOT, path)).readlines()[int(i) - 1:int(i) + 2])   # a call split over lines
        bad += [] if "--no-record" in call else [l]
    assert n, "no scripted site pick found: the pattern is stale"
    assert not bad, "site pick without --no-record:\n" + "\n".join(bad)


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
