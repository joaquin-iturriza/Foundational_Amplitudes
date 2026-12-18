"""~/.claude/hooks/sleep_guard.sh (D558): a plain foreground sleep of at most 5 s outside a loop passes; longer sleeps,
loops, tail -f stay refused. Skipped where the user-level hook is absent."""
import _tmpdir  # noqa: F401
import json, os, subprocess
import pytest

HOOK = os.path.expanduser("~/.claude/hooks/sleep_guard.sh")


def rc(cmd):
    return subprocess.run(["bash", HOOK], input=json.dumps({"tool_input": {"command": cmd}}),
                          capture_output=True, text=True).returncode


@pytest.mark.skipif(not os.path.exists(HOOK), reason="no user-level hook")
def test_short_sleep_passes_rest_refused():
    for c in ("sleep 0; cat f", "sleep 1; tail -25 f", "kill 1 2; sleep 5; kill -0 1"):
        assert rc(c) == 0, c
    for c in ("until grep -q x f; do sleep 5; done", "while true; do sleep 1; done", "sleep 30",
              "timeout 60 tail -f /dev/null", "sleep 6", "sleep 2; sleep 30"):
        assert rc(c) == 2, c


@pytest.mark.skipif(not os.path.exists(HOOK), reason="no user-level hook")
def test_pause_forms_that_misfired_pass():
    """2026-12-18 (design C10, 130 refusals of 0-2 s pauses): redirections, a trailing comment, a loop elsewhere in
    the command, suffixes and decimals pass at 5 s or less; above 5 s in all, or inside a loop, stays refused."""
    for c in ("sleep 0 2>/dev/null; grep a b", "sleep 2 # pause", "sleep 0.5 >/dev/null 2>&1; ls",
              "for f in a b; do echo $f; done; sleep 1; ls", "sleep 5s", "sleep 1.5; ls", "sleep 2 3; ls",
              "git commit -m x || { sleep 2; git commit -m x; }", "cd /x && sleep 2 && cat y"):
        assert rc(c) == 0, c
    for c in ("sleep 5.9; ls", "sleep 1m", "sleep 3 3; ls", "for i in 1 2 3; do sleep 2; done",
              "while sleep 1; do ls; done", "sleep 100; cat out"):
        assert rc(c) == 2, c
