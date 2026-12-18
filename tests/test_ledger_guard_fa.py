"""~/.claude/hooks/ledger_guard.sh (design 2026-12 C10): no turn-end ledger gate for FA (a checkout with STUDIES.md),
and no LEDGER_MARK skip; another project's stop part and FA's session-start index stay."""
import _tmpdir  # noqa: F401
import os, subprocess, tempfile
import pytest

HOOK = os.path.expanduser("~/.claude/hooks/ledger_guard.sh")


def run(mode, studies, plan_mark=False):
    home = tempfile.mkdtemp()
    d = os.path.join(home, "work", "P")
    os.makedirs(os.path.join(d, ".claude", "hooks"))
    os.makedirs(os.path.join(home, "bin"))
    site = os.path.join(home, "bin", "site")
    open(site, "w").write("#!/bin/sh\necho 'open event'; exit 2\n")       # the gate would refuse
    os.chmod(site, 0o755)
    if studies:
        open(os.path.join(d, "STUDIES.md"), "w").write("# studies\n")
    if plan_mark:
        open(os.path.join(d, ".claude", "hooks", "plan_check.py"), "w").write("# LEDGER_MARK: ledger: site guard --stop\n")
    env = dict(os.environ, HOME=home, CLAUDE_PROJECT_DIR=d, PATH=os.path.join(home, "bin") + ":" + os.environ["PATH"])
    return subprocess.run(["bash", HOOK, mode], input="{}", capture_output=True, text=True, env=env).returncode


@pytest.mark.skipif(not os.path.exists(HOOK), reason="no user-level hook")
def test_fa_stop_not_gated_other_project_gated():
    assert run("stop", studies=True) == 0
    assert run("stop", studies=False) == 2
    assert run("stop", studies=False, plan_mark=True) == 2        # the LEDGER_MARK skip is gone
