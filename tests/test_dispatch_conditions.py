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
    assert list(dis()) == ["plan_check.py:figures_handed_back"], dis()
    assert run(WAITER, "s2") == 2          # the gate is still on: a turn without an armed waiter is refused


def test_loop_on_core_condition_is_not_disabled():
    run, dis = box()
    assert [run(WAITER, "s") for _ in range(3)] == [2, 2, 2]
    assert dis() == {}


def test_figure_sent_earlier_in_session_counts():
    sys.path.insert(0, HOOKS)
    import stop_conditions as sc
    d = tempfile.mkdtemp(prefix="figsent_")
    open(os.path.join(d, "9999999999_x"), "w").write("Joaquin, see /w/analysis/e/figs/a.png")
    user = {"type": "user", "timestamp": "2026-11-12T10:00:00Z", "uuid": "u", "message": {"content": "hi"}}
    send = {"type": "assistant", "timestamp": "2026-11-12T09:00:00Z", "message": {"content": [
        {"type": "tool_use", "name": "SendUserFile", "input": {"files": ["/w/analysis/e/figs/a.png"]}}]}}
    assert sc.figures_handed_back({}, [send, user], d)[0] == []          # sent before the hand-back: counts
    assert sc.figures_handed_back({}, [user], d)[0] == []                # file not on disk (to be drawn): nothing to send
    fig = os.path.join(d, "analysis", "e", "figs", "a.png")                               # redraw under the same name after the send
    os.makedirs(os.path.dirname(fig))
    open(fig, "w").write("v2")
    open(os.path.join(d, "9999999999_x"), "w").write("Joaquin, see " + fig)
    assert sc.figures_handed_back({}, [user], d)[0] != []                # existing, never sent: still refused
    send["message"]["content"][0]["input"]["files"] = [fig]
    assert sc.figures_handed_back({}, [send, user], d)[0] != []          # file newer than the send: refused
    os.utime(fig, (1, 1))
    assert sc.figures_handed_back({}, [send, user], d)[0] == []          # file older than the send: counts


def test_figure_resent_only_when_bytes_changed():
    sys.path.insert(0, HOOKS)
    import stop_conditions as sc, send_check
    d = tempfile.mkdtemp(prefix="fighash_")
    sc.SENT_STATE = send_check.SENT_STATE = os.path.join(d, "sent")
    fig = os.path.join(d, "analysis", "e", "figs", "a.png")
    os.makedirs(os.path.dirname(fig))
    open(fig, "w").write("v1")
    open(os.path.join(d, "9999999999_x"), "w").write("Joaquin, see " + fig)
    user = {"type": "user", "timestamp": "2026-11-12T10:00:00Z", "uuid": "u", "message": {"content": "hi"}}
    send_check.record_sent([fig], d)
    os.utime(fig, (4e9, 4e9))
    assert sc.figures_handed_back({}, [user], d)[0] == []                # (a) same bytes, newer mtime: sent
    open(fig, "w").write("v2")
    assert sc.figures_handed_back({}, [user], d)[0] != []                # (b) changed bytes: refused


def test_figure_newer_than_handback_or_skipped():
    sys.path.insert(0, HOOKS)
    import stop_conditions as sc
    d = tempfile.mkdtemp(prefix="figskip_")
    sc.SENT_STATE = os.path.join(d, "sent")
    fig = os.path.join(d, "analysis", "e", "figs", "a.png")
    os.makedirs(os.path.dirname(fig))
    open(fig, "w").write("v1")
    user = {"type": "user", "timestamp": "2026-11-12T10:00:00Z", "uuid": "u", "message": {"content": "hi"}}
    hb = os.path.join(d, "9999999999_x")
    open(hb, "w").write("Joaquin, see " + fig)
    os.utime(fig, (2e10, 2e10))
    assert sc.figures_handed_back({}, [user], d)[0] == []                # (a) file newer than its hand-back: passes
    os.utime(fig, (1, 1))
    r = sc.figures_handed_back({}, [user], d)[0]
    assert r and "--skip-figure" in r[0]                                 # (c) unsent, older, no record: refuses, CLI named
    sc.skip_figure(fig)
    assert sc.figures_handed_back({}, [user], d)[0] == []                # (b) skip record: passes


def test_plan_check_skips_disabled_condition_but_not_core():
    off = {"plan_check.py:figures_handed_back": {}, "plan_check.py:ledger": {}, "plan_check.py:context": {}}
    pc = base.world(off)
    import stop_conditions as sc
    sc.ledger = lambda *a, **k: (["no armed waiter"], [])
    sc.context = lambda *a, **k: (["context"], [])
    pc.REFUSED.clear()
    bad, _ = pc.stop_conditions(base.INP, [])
    assert "no armed waiter" in bad and "context" not in bad, bad    # ledger is core: its entry in disabled.json is ignored
    assert pc.REFUSED == {"ledger": True}, pc.REFUSED


def test_latex_pdfs_must_be_sent():
    # 2026-12-03: target_subsection.txt named figs/preproc/target_zgggg_{hist,ymin,shat}.pdf; the pdfs were not sent
    sys.path.insert(0, HOOKS)
    import stop_conditions as sc
    d = tempfile.mkdtemp(prefix="latexpdf_")
    for n in ("hist", "ymin", "shat"):
        os.makedirs(os.path.join(d, "analysis", "x", "figs"), exist_ok=True)
        open(os.path.join(d, "analysis", "x", "figs", "target_zgggg_%s.pdf" % n), "w").write("p")
    txt = os.path.join(d, "sub.txt")
    open(txt, "w").write("\\includegraphics[width=\\linewidth]{figs/preproc/target_zgggg_{hist,ymin,shat}.pdf}")
    user = {"type": "user", "timestamp": "2026-12-03T10:00:00Z", "uuid": "u", "message": {"content": "hi"}}
    def send(files):
        return {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "SendUserFile", "input": {"files": files}}]}}
    pdfs = [os.path.join(d, "analysis", "x", "figs", "target_zgggg_%s.pdf" % n) for n in ("hist", "ymin", "shat")]
    assert sc.latex_pdfs_sent({}, [user, send([txt])], d)[0]
    assert sc.latex_pdfs_sent({}, [user, send([txt]), send(pdfs[:2])], d)[0]
    assert not sc.latex_pdfs_sent({}, [user, send([txt] + pdfs)], d)[0]
    assert not sc.latex_pdfs_sent({}, [send([txt]), user], d)[0]          # sent in an earlier turn


def test_figure_refused_once_then_note():
    sys.path.insert(0, HOOKS)
    import stop_conditions as sc
    d = tempfile.mkdtemp(prefix="figonce_")
    fig = os.path.join(d, "analysis", "e", "figs", "a.png")
    os.makedirs(os.path.dirname(fig))
    open(fig, "w").write("v1")
    open(os.path.join(d, "9999999999_x"), "w").write("Joaquin, see " + fig)
    user = {"type": "user", "timestamp": "2026-11-12T10:00:00Z", "uuid": "u", "message": {"content": "hi"}}
    seen = os.path.join(d, "seen.json")
    assert sc.figures_handed_back({}, [user], d, seen)[0] != []          # first refusal
    b, n = sc.figures_handed_back({}, [user], d, seen)
    assert b == [] and n                                                 # repeat: a note
    assert sc.figures_handed_back({}, [user], d)[0] != []                # no cap without a seen file


def test_hook_incident_accepts_condition():
    t = tempfile.mkdtemp(prefix="incond_")
    shutil.copy(os.path.join(HOOKS, "dispatch.py"), t)
    open(os.path.join(t, "plan_check.py"), "w").close()
    env = dict(os.environ, DISPATCH_STATE=os.path.join(t, "st.json"), DISPATCH_PROJECTS=os.path.join(t, "none.toml"),
               PLAN_TEST="1", PLAN_SITE="true")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "hook_incident.py"), "figures_handed_back", "--why", "t",
                        "--hooks-dir", t], capture_output=True, text=True, env=env, cwd=t)
    assert "no hook" not in r.stderr, r.stderr
    assert "plan_check.py:figures_handed_back" in json.load(open(os.path.join(t, "disabled.json"))), (r.stdout, r.stderr)


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
