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
