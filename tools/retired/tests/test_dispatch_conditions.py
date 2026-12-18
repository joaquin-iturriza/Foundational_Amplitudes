"""A loop disables only the condition of plan_check that refused (disabled.json "plan_check.py:<condition>"), and a
core condition (ledger: armed waiter and supervisor; plan_state: owners, open events) is never disabled. Replay of
I-531d1e89 (figures_handed_back refused twice and switched off the whole Stop gate).

    .venv-cpu/bin/python tests/test_dispatch_conditions.py
"""
import _tmpdir  # noqa: F401
import json, os, shutil, subprocess, sys, tempfile, types
import importlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOOKS = os.path.join(ROOT, ".claude", "hooks")


def world(disabled):
    t = tempfile.mkdtemp(prefix="reply_disabled_")
    os.makedirs(os.path.join(t, ".claude", "hooks"))
    with open(os.path.join(t, ".claude", "settings.json"), "w") as fh:
        json.dump({"hooks": {"Stop": [{"hooks": [{"type": "command", "command":
                   "python3 \"$CLAUDE_PROJECT_DIR/.claude/hooks/dispatch.py\" plan_check.py"}]}]}}, fh)
    if disabled is not None:
        with open(os.path.join(t, ".claude", "hooks", "disabled.json"), "w") as fh:
            json.dump(disabled, fh)
    old = {k: v for k, v in os.environ.items() if k.startswith("PLAN_")}
    for k in old:
        del os.environ[k]
    os.environ.update(PLAN_TEST="1", PLAN_ROOT=t, PLAN_SITE="true")
    try:
        sys.path[:0] = [os.path.join(ROOT, "tools"), HOOKS]
        import plan, stop_conditions, plan_check
        importlib.reload(plan)
        sc = importlib.reload(stop_conditions)
        pc = importlib.reload(plan_check)
    finally:
        for k in ("PLAN_TEST", "PLAN_ROOT", "PLAN_SITE"):
            os.environ.pop(k, None)
        os.environ.update(old)
    for part in ("figure_pairs", "context", "ledger", "incidents"):
        setattr(sc, part, lambda *a, **k: ([], []))
    return pc


INP = {"hook_event_name": "Stop", "session_id": "s", "transcript_path": "/nonexistent"}


base = types.SimpleNamespace(HOOKS=HOOKS, world=world, INP=INP)   # was test_plan_check_reply_disabled, deleted in 8e53d6eb0
STUB = '''import os, sys
sys.stdin.read()
sys.stderr.write(open(os.path.join(os.path.dirname(__file__), "msg.txt")).read())
sys.exit(2)
'''
FIG = "PLAN CHECK: the turn cannot end yet.\n  figures handed back for Joaquin not sent: a.png\nDISPATCH-CONDITIONS disableable=figures_handed_back core=\n"
WAITER = "PLAN CHECK: the turn cannot end yet.\n  no armed waiter\nDISPATCH-CONDITIONS disableable= core=ledger\n"


def box():
    d = tempfile.mkdtemp(prefix="dispcond_")
    shutil.copy(os.path.join(HOOKS, "dispatch.py"), d)
    open(os.path.join(d, "plan_check.py"), "w").write(STUB)
    open(os.path.join(d, "tr.jsonl"), "w").close()
    env = dict(os.environ, DISPATCH_STATE=os.path.join(d, "st.json"), DISPATCH_PROJECTS=os.path.join(d, "none.toml"),
               CLAUDE_PROJECT_DIR=d)

    def run(msg, session):
        open(os.path.join(d, "msg.txt"), "w").write(msg)
        inp = {"session_id": session, "transcript_path": os.path.join(d, "tr.jsonl"), "cwd": d, "hook_event_name": "Stop"}
        return subprocess.run([sys.executable, os.path.join(d, "dispatch.py"), "plan_check.py"], input=json.dumps(inp),
                              capture_output=True, text=True, env=env, cwd=d).returncode
    dis = lambda: json.load(open(os.path.join(d, "disabled.json"))) if os.path.exists(os.path.join(d, "disabled.json")) else {}
    return run, dis


def test_loop_on_figures_disables_only_that_condition():
    run, dis = box()
    assert run(FIG, "s") == 2 and run(FIG, "s") == 0
    assert list(dis()) == ["plan_check.py:figures_handed_back@main"], dis()
    assert run(WAITER, "s2") == 2          # the gate is still on: a turn without an armed waiter is refused


def test_loop_on_core_condition_is_not_disabled():
    run, dis = box()
    assert [run(WAITER, "s") for _ in range(3)] == [2, 2, 2]
    assert dis() == {}


def captioned(sc, d, *figs):
    """Each figure's caption checked for Joaquin (tools/check_caption.py OK): only such a figure is owed (2026-12-04)."""
    from urllib.parse import quote
    sc.CAPTIONED = os.path.join(d, "captioned")
    with open(sc.CAPTIONED, "a") as f:
        f.writelines("x 1 %s\n" % quote(os.path.realpath(x)) for x in figs)


def test_hook_incident_accepts_condition():
    t = tempfile.mkdtemp(prefix="incond_")
    shutil.copy(os.path.join(HOOKS, "dispatch.py"), t)
    open(os.path.join(t, "plan_check.py"), "w").close()
    env = dict(os.environ, DISPATCH_STATE=os.path.join(t, "st.json"), DISPATCH_PROJECTS=os.path.join(t, "none.toml"),
               PLAN_TEST="1", PLAN_SITE="true")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "hook_incident.py"), "figures_handed_back", "--why", "t", "--minutes", "5",
                        "--hooks-dir", t], capture_output=True, text=True, env=env, cwd=t)
    assert "no hook" not in r.stderr, r.stderr
    assert "plan_check.py:figures_handed_back@main" in json.load(open(os.path.join(t, "disabled.json"))), (r.stdout, r.stderr)


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
