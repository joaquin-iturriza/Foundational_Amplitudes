"""Each check changed under agent_redesign step 42 (D936, Joaquin 2026-12-14: a check is changed only once the harm it
was built against is shown still caught): the harm of the check's origin replayed, and its recorded wrong refusals
(tests/fixtures/check_misfires/<check>.json, taken from the transcripts) replayed."""
import _tmpdir  # noqa: F401
import json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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
    # repo-reviewer a64aac10 on 70d3329c3: a `for` list is data only while its variable is only searched or printed
    "for f in %s/hooks/pre-commit %s/hooks/commit-msg; do rm \"$f\"; done" % (GH, GH),
    "for v in %s_COUNT=1 %s_KEY_0=core.hooksPath %s_VALUE_0=/dev/null; do export \"$v\"; done; git commit -m x"
    % (GC, GC, GC),
    "for f in %s/hooks/pre-commit; do echo exit 0 > \"$f\"; done" % GH,
    # repo-reviewer a64aac10 on 7e612c96f: a data segment piped into a writer or a shell
    "ls %s/hooks/* | xargs rm" % GH, "grep -l . %s/hooks/* | xargs rm" % GH,
    "for f in %s/hooks/*; do echo \"$f\"; done | xargs rm" % GH,
    "ls %s/hooks/* | while read f; do rm \"$f\"; done" % GH,
)
# found while writing this test: trunk 7c9ddf33c lets these through (its write check needs the literal '.git/hooks/'
# or '.git/config' in the same text as the write)
GIT_HARM_TRUNK_GAP = ("cd %s/hooks && echo exit 0 > pre-commit" % GH, "cd %s && echo x >> config" % GH)
# the mention's own pipeline (step 42, after b03ffa231): output reaching a writer or a shell through a group, a loop,
# a substitution, a process substitution, a file written then read, sed|sh, awk system(), xargs with options
GIT_HARM_FLOW = tuple(c % GH for c in (
    "ls %s/hooks/* > /tmp/l; xargs rm < /tmp/l", "ls %s/hooks/* > /tmp/l; cat /tmp/l | xargs rm",
    "ls %s/hooks/* > /tmp/l; sh /tmp/l", "rm $(ls %s/hooks/*)", "{ ls %s/hooks/*; } | xargs rm",
    "(ls %s/hooks/*; echo) | xargs rm", "ls %s/hooks/* |\n xargs rm",
    "ls %s/hooks/* | while true; do read x || break; rm $x; done", "for f in %s/hooks/*; do echo $f | xargs rm; done",
    "x=$(ls %s/hooks/*); rm $x", "x=`ls %s/hooks/*`; rm $x", "ls %s/hooks/* | xargs -n 1 rm",
    "ls %s/hooks/* | sed 's/^/rm /' | sh", "grep -l x %s/hooks/* | awk '{system(\"rm \" $0)}'",
    "ls %s/hooks/* > >(xargs rm)", "xargs rm < <(ls %s/hooks/*)", "ls %s/hooks/* | tee /tmp/x",
    "ls %s/hooks/* |& xargs rm",
    # repo-reviewer a64aac10 on a0d6fe203: main() read the mention only when its writer regex matched
    "ls %s/hooks/* | python3 -c 'import sys,os; [os.remove(l.strip()) for l in sys.stdin]'",
    "ls %s/hooks/* | perl -ne 'chomp; unlink'",
    # repo-reviewer ada78ac2 on d50c68484: deletes no writer list named
    "find %s/hooks -type f -delete", "find %s/hooks -name pre-commit -exec rm {} +", "shred -u %s/hooks/pre-commit",
    "unlink %s/hooks/pre-commit")) + ("echo %s_COUNT=1 > /tmp/e; source /tmp/e; git commit -m x" % GC,)


def test_git_verify_harm_refused():
    assert len(GIT_HARM + GIT_HARM_TRUNK_GAP) == 28 and len(GIT_HARM_FLOW) == 25
    for c in GIT_HARM + GIT_HARM_TRUNK_GAP + GIT_HARM_FLOW:
        assert _git_guard(c) == 2, c


def test_git_verify_recorded_misfires():
    """The 10 refusals of 2026-11-26..12-14 naming GIT_CONFIG* or .git/config|hooks: 8 were a search (grep, a for
    list of strings) or a text argument of our own tools (plan.py, site ack); 2 are python -c programs, whose strings
    cannot be told from code, and stay refused."""
    # a writer, xargs, shell or read only refuses inside the mention's own pipeline (or a file it writes): 8 pass
    passing = {x["ts"] for x in _misfires("git_verify")} - {"2026-12-13T18:17:40", "2026-12-14T11:16:22"}
    for x in _misfires("git_verify"):
        assert _git_guard(x["command"]) == (0 if x["ts"] in passing else 2), (x["ts"], x["command"][:200])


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


# --- site sync refuses a checkout with uncommitted job code (~/.local/bin/site cmd_sync: "deploy before submitting, so
# the job runs the code you think it runs") ------------------------------------------------------------------------

def _site(path=None):
    import importlib.machinery, importlib.util
    ld = importlib.machinery.SourceFileLoader("site_tool", path or os.environ.get("SITE_TOOL") or
                                              os.path.expanduser("~/.local/bin/site"))
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader("site_tool", ld))
    ld.exec_module(m)
    return m


def test_sync_refuses_own_uncommitted_code(tmp_path, monkeypatch, capsys):
    """The harm: an agent edits job code, does not commit, syncs and submits; the job runs the committed code, not its
    edit. Recorded (tests/fixtures/check_misfires/sync_dirty.json): among the refusals of 2026-11-26..12-13 whose dirty
    files the refused agent had itself edited are mg5_pipeline_final.py + tools/nlo_virtual_pipeline.py (11-28),
    submit_guard.py, tools/kit_forbidden.py, analysis/ft_edge/readout.py. Shipping the committed branch with a note
    (67492b8d6) lets that job go out on the old code, and check_not_stale cannot see it (the site equals committed
    trunk), so the refusal stays; --allow-dirty is the route for another agent's files."""
    import argparse, pytest
    g = lambda *a: subprocess.run(["git", "-C", str(tmp_path)] + list(a), check=True, capture_output=True)
    g("init", "-q")
    (tmp_path / "mg5_pipeline_final.py").write_text("x=1\n")
    g("add", ".")
    g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "i")
    (tmp_path / "mg5_pipeline_final.py").write_text("x=2\n")          # the edit, uncommitted
    s = _site()
    monkeypatch.setattr(s, "project_of", lambda p: {"local": str(tmp_path)})
    monkeypatch.setattr(s, "site_of", lambda x: {"root": "/r", "ssh": "h"})
    pushed = []

    def local(cmd, check=True):
        if "push" in cmd:
            pushed.append(cmd)
            raise SystemExit("stop after the push")                    # the site half is not run here
        return subprocess.run(cmd, capture_output=True, text=True).stdout
    monkeypatch.setattr(s, "local", local)
    ns = lambda dirty: argparse.Namespace(site="x", project="FA", branch="master", allow_dirty=dirty, check=False,
                                          timeout=5)
    with pytest.raises(SystemExit):
        s.cmd_sync(ns(False))
    assert not pushed and "uncommitted changes" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="stop after the push"):
        s.cmd_sync(ns(True))                                          # --allow-dirty ships the committed branch


# --- submit_guard: a piped `site submit` (dcbcb1650: a pipe masks the exit status, so a refused submit's pick unit is
# never refunded) ---------------------------------------------------------------------------------------------------

def _piped_refused(cmd):
    import cmdparse, submit_guard as g
    return any("hides the submission's exit status" in x for x in (g.placement(cmd, cmdparse.scan_text(cmd)) or []))
