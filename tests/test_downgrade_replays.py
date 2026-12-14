"""Replays of the harms the checks weakened on 2026-12-13 were built against, on today's code (Joaquin 2026-12-14: no
assurance the weakening breaks nothing). Each case is the bypass or incident the check was made for; it must still be
refused by what remains."""
import _tmpdir  # noqa: F401
import json, os, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOOKS = os.path.join(ROOT, ".claude", "hooks")
sys.path.insert(0, HOOKS)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

GC, GH = "GIT_" + "CONFIG", "." + "git"


def _git_guard(cmd):
    r = subprocess.run([sys.executable, os.path.join(HOOKS, "git_verify_guard.py")],
                       input=json.dumps({"tool_name": "Bash", "tool_input": {"command": cmd}, "cwd": ROOT}),
                       capture_output=True, text=True)
    return r.returncode


def test_claims_hook_bypasses_still_refused():
    """git_verify_guard (653aed009, 2026-10-25, D121): the ways of skipping the commit hooks. 8dac80739 narrowed the
    GIT_CONFIG_* and .git/config|hooks checks to where they are set or written; these are the bypasses themselves."""
    for c in ("%s_COUNT=1 %s_KEY_0=core.hooksPath %s_VALUE_0=/dev/null git commit -m x" % (GC, GC, GC),
              "export %s_GLOBAL=/tmp/x; git commit -m x" % GC,
              "git -c core.hooksPath=/dev/null commit -m x",
              "git config core.hooksPath /dev/null",
              "git commit --no-verify -m x", "git commit -n -m x", "git merge --no-verify feat",
              "echo exit 0 > %s/hooks/pre-commit" % GH, "printf x | tee %s/hooks/pre-commit" % GH,
              "bash -c 'echo exit 0 > %s/hooks/pre-commit'" % GH,
              # the two forms the 12-13 narrowing let through (fixed 2026-12-14)
              "cd %s/hooks && echo exit 0 > pre-commit" % GH, "cd %s && echo x >> config" % GH,
              "python3 -c 'import os,subprocess; subprocess.run([\"git\",\"commit\",\"-m\",\"x\"], "
              "env={**os.environ, \"%s_COUNT\": \"1\"})'" % GC):
        assert _git_guard(c) == 2, c
    for c in ("git log -S'%s_COUNT' --oneline" % GC, "cd %s/hooks && ls > /tmp/x" % GH, "grep -rn %s/hooks tools" % GH,
              # misfire of 71bfc0c88 itself (2026-12-14): a quoted note text naming it is data
              "python3 tools/plan.py finding x --text \"a %s key set in code\"" % GC):
        assert _git_guard(c) == 0, c                            # reads stay notes


def test_data_delete_incident_still_refused():
    """submit_guard data_delete (e1f3b9607, 2026-11-22, after the 2026-11-11 by-hand `find amp_data_cache -delete`):
    fed13487a made the words remove/shutil a note; the delete commands and calls stay refused."""
    import cmdparse, submit_guard as g
    from test_cache_guard import DEL
    for c in (DEL, "site run ccin2p3 FA -- rm -rf $SCRATCH/tmp/amp_data_cache/v4_x",
              "site run ccin2p3 FA -- python3 -c 'import shutil; shutil.rmtree(\"amp_data_cache/v4_x\")'",
              "site run ccin2p3 FA -- find $DATA_DIR -name '*.npz' -delete"):
        assert g.data_delete(cmdparse.commands(c)), c


def _review_guard(st, tr):
    import importlib.util
    spec = importlib.util.spec_from_file_location("review_guard", os.path.join(HOOKS, "review_guard.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.STATE, m.LOG, m.TRANSCRIPTS = st, os.path.join(st, "lock_calls.log"), tr
    return m


def test_live_quiet_reviewer_keeps_its_lock():
    """review_guard (one reviewer per backlog; 2026-11-24 two claudemd-keepers began in the same second): bee5ee9cb
    frees a lock after 30 min of transcript quiet (was 180). A holder quiet 25 min (inside one 10-min tool call
    and its follow-up) still holds it; the same-second double begin is still refused."""
    call = lambda m, a, v: m.bash({"agent_type": "claudemd-keeper", "agent_id": a, "tool_input": {
        "command": "bash .claude/hooks/review_backlog.sh %s claudemd-keeper" % v}})
    with tempfile.TemporaryDirectory() as st, tempfile.TemporaryDirectory() as tr:
        m = _review_guard(st, tr)
        assert call(m, "a177", "begin") == 0
        lock = os.path.join(st, "claudemd-keeper.lock")
        open(lock, "w").close()
        assert call(m, "a313", "begin") == 2                    # the 2026-11-24 19:26:20 double begin
        t = os.path.join(tr, "proj", "sess", "subagents", "agent-a177.jsonl")
        os.makedirs(os.path.dirname(t))
        open(t, "w").close()
        q = time.time() - 25 * 60
        os.utime(lock, (q, q)); os.utime(t, (q, q))
        assert call(m, "a313", "begin") == 2                    # quiet 25 min: alive, refused


if __name__ == "__main__":
    for f in (test_claims_hook_bypasses_still_refused, test_data_delete_incident_still_refused,
              test_live_quiet_reviewer_keeps_its_lock):
        f()
    print("ok")
