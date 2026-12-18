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
