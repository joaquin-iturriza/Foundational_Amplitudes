"""wait_guard and sleep_guard, cut per design 2026-12 C10: an agent may not run a Monitor or a background loop polling job
state; the exact commands of a worker's `site wait` and the main session's batch holder pass both guards."""
import _tmpdir  # noqa: F401
import json, os, subprocess, sys
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WAIT = os.path.join(REPO, ".claude", "hooks", "wait_guard.py")
SLEEP = os.path.expanduser("~/.claude/hooks/sleep_guard.sh")
AGENT = "a1b2c3d4e5f60718"

# the commands C3 and C5 run: a worker's one background wait on its runs (or its sweep), the main session's holder
SITE_WAITS = ["site wait FA-ccin2p3-1a2b3c4d FA-lxplus-5e6f7a8b",
              "site wait --every 300 FA-jeanzay-0f1e2d3c",
              "cd /home/joaquin/work/FA && site wait FA-ccin2p3-1a2b3c4d",
              "site wait --sweep sweeps_local/ltumk_shstd_d7"]
TIMERS = ["python3 tools/batch_timer.py", "python3 tools/batch_timer.py --session 7a0b7e1d",
          "cd /home/joaquin/work/FA && python3 tools/batch_timer.py --session 7a0b7e1d"]


def call(hook, tool, cmd, bg, agent):
    inp = {"tool_name": tool, "tool_input": {"command": cmd, "run_in_background": bg}}
    if agent:
        inp["agent_id"] = AGENT
    argv = [sys.executable, hook] if hook.endswith(".py") else ["bash", hook]
    return subprocess.run(argv, input=json.dumps(inp), capture_output=True, text=True).returncode


@pytest.mark.parametrize("cmd", SITE_WAITS)
def test_site_wait_passes(cmd):
    for agent in (True, False):
        assert call(WAIT, "Bash", cmd, True, agent) == 0, cmd
        if os.path.exists(SLEEP):
            assert call(SLEEP, "Bash", cmd, True, agent) == 0, cmd


@pytest.mark.parametrize("cmd", TIMERS)
def test_batch_timer_passes(cmd):
    assert call(WAIT, "Bash", cmd, True, False) == 0, cmd
    if os.path.exists(SLEEP):
        assert call(SLEEP, "Bash", cmd, True, False) == 0, cmd


def test_agent_monitor_and_poll_loop_refused():
    assert call(WAIT, "Monitor", "until [ -s out ]; do sleep 5; done", False, True) == 2      # 2026-12-07 catch
    assert call(WAIT, "Bash", "while true; do site poll ccin2p3 FA; sleep 300; done", True, True) == 2   # 10-30 case
    assert call(WAIT, "Bash", "until site runs --project FA | grep -q DONE; do sleep 60; done", True, True) == 2


def test_dropped_refusals_pass():
    """the detach.py routing and the main session's watch rules are gone; an agent's local background work passes."""
    for cmd in ("site pick FA --jobs 8", ".venv-cpu/bin/python -m pytest -q tests/test_hooks_real.py",
                "until grep -q done out.txt; do sleep 5; done", "site runs --project FA"):
        assert call(WAIT, "Bash", cmd, True, True) == 0, cmd
    assert call(WAIT, "Monitor", "tail -f x", False, False) == 0            # the main session's own Monitor
    assert call(WAIT, "Bash", "while true; do site poll ccin2p3 FA; sleep 300; done", True, False) == 0
