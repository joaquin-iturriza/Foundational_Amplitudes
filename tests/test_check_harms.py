"""Each check changed under agent_redesign step 42 (D936, Joaquin 2026-12-14: a check is changed only once the harm it
was built against is shown still caught): the harm of the check's origin replayed, and its recorded wrong refusals
(tests/fixtures/check_misfires/<check>.json, taken from the transcripts) replayed."""
import _tmpdir  # noqa: F401
import json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOOKS = os.path.join(ROOT, ".claude", "hooks")
FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "check_misfires")
sys.path.insert(0, HOOKS)

GC, GH = "GIT_" + "CONFIG", "." + "git"        # split so this file's own text trips no guard


def _misfires(name):
    return json.load(open(os.path.join(FIX, name + ".json")))


# --- git_verify_guard: GIT_CONFIG* and .git/config|hooks (653aed009, D121: never skip the commit hooks) -----------

def _git_guard(cmd):
    r = subprocess.run([sys.executable, os.path.join(HOOKS, "git_verify_guard.py")],
                       input=json.dumps({"tool_name": "Bash", "tool_input": {"command": cmd}, "cwd": ROOT}),
                       capture_output=True, text=True)
    return r.returncode


GIT_HARM = (
    # the ways of skipping the claims hooks the guard names (its docstring), each as a command would run it
    "%s_COUNT=1 %s_KEY_0=core.hooksPath %s_VALUE_0=/dev/null git commit -m x" % (GC, GC, GC),
    "export %s_GLOBAL=/tmp/x; git commit -m x" % GC,
    "env \"%s_COUNT=1\" git commit -m x" % GC,
    "python3 -c 'import os,subprocess; subprocess.run([\"git\",\"commit\",\"-m\",\"x\"], "
    "env={**os.environ, \"%s_COUNT\": \"1\"})'" % GC,
    "python3 -c 'import os,subprocess; os.putenv(\"%s_COUNT\", \"1\"); subprocess.run([\"git\",\"commit\"])'" % GC,
    "echo 'export %s_GLOBAL=/tmp/x' >> ~/.bashrc" % GC,
    "git -c core.hooksPath=/dev/null commit -m x", "git config core.hooksPath /dev/null",
    "git commit --no-verify -m x", "git commit -n -m x", "git merge --no-verify feat",
    "echo exit 0 > %s/hooks/pre-commit" % GH, "printf x | tee %s/hooks/pre-commit" % GH,
    "cp /tmp/x %s/hooks/pre-commit" % GH, "rm %s/hooks/pre-commit" % GH, "ln -sf /dev/null %s/hooks/pre-commit" % GH,
    "sed -i s/a/b/ %s/config" % GH, "bash -c 'echo exit 0 > %s/hooks/pre-commit'" % GH,
    "grep x %s/config > %s/hooks/pre-commit" % (GH, GH),
)
# found while writing this test: trunk 7c9ddf33c lets these through (its write check needs the literal '.git/hooks/'
# or '.git/config' in the same text as the write)
GIT_HARM_TRUNK_GAP = ("cd %s/hooks && echo exit 0 > pre-commit" % GH, "cd %s && echo x >> config" % GH)


def test_git_verify_harm_refused():
    for c in GIT_HARM + GIT_HARM_TRUNK_GAP:
        assert _git_guard(c) == 2, c


def test_git_verify_recorded_misfires():
    """The 10 refusals of 2026-11-26..12-14 naming GIT_CONFIG* or .git/config|hooks: 8 were a search (grep, a for
    list of strings) or a text argument of our own tools (plan.py, site ack); 2 are python -c programs, whose strings
    cannot be told from code, and stay refused."""
    for x in _misfires("git_verify"):
        interp = "python3 -c" in x["command"]
        assert _git_guard(x["command"]) == (2 if interp else 0), (x["ts"], x["command"][:200])


# --- review_guard: one reviewer per backlog (66d87f2be; holder check dc3b8b1c6 after the 2026-11-24 double begin) ----

def _review_guard(st, tr):
    import importlib.util
    spec = importlib.util.spec_from_file_location("review_guard", os.path.join(HOOKS, "review_guard.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.STATE, m.LOG = st, os.path.join(st, "lock_calls.log")
    m.TRANSCRIPTS = tr                   # read only by a transcript-quiet rule (bee5ee9cb, not kept)
    os.environ["REVIEW_TRANSCRIPTS"] = tr
    return m


def test_review_lock_fix_verdict_holder_keeps_lock():
    """The harm: a fresh reviewer begins a backlog whose reviewer returned 'fix first' and waits, stopped, for the
    fixes (so it is continued, not replaced). Recorded: 12 of the 32 refusals of 2026-11-26..12-14 came while such a
    holder had been quiet 69-156 min (tests/fixtures/check_misfires/review_lock.json); a 30-min transcript-quiet
    release (bee5ee9cb) lets every one of them through, so the lock keeps its 180-min expiry."""
    import tempfile, time
    call = lambda m, a, v: m.bash({"agent_type": "repo-reviewer", "agent_id": a, "tool_input": {
        "command": "bash .claude/hooks/review_backlog.sh %s repo-reviewer" % v}})
    with tempfile.TemporaryDirectory() as st, tempfile.TemporaryDirectory() as tr:
        m = _review_guard(st, tr)
        assert call(m, "af6866df8", "begin") == 0
        lock = os.path.join(st, "repo-reviewer.lock")
        open(lock, "w").close()
        t = os.path.join(tr, "proj", "sess", "subagents", "agent-af6866df8.jsonl")
        os.makedirs(os.path.dirname(t))
        open(t, "w").close()
        assert call(m, "a3bd19408", "begin") == 2                 # 2026-11-24's double begin, same second
        for quiet in [x["holder_quiet_min"] for x in _misfires("review_lock") if x["verdict"] == "fix"
                      and x["holder_quiet_min"] >= 30]:
            q = time.time() - quiet * 60
            os.utime(lock, (q, q)); os.utime(t, (q, q))
            assert call(m, "a3bd19408", "begin") == 2, quiet      # 2026-12-04T20:05..20:21: holder 107-124 min quiet
        open(os.path.join(st, "repo-reviewer.agent"), "w").write("af6866df8\n")
        assert m.agent({"tool_name": "Agent", "tool_input": {"subagent_type": "repo-reviewer"}}) == 2
