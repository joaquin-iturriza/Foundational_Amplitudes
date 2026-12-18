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
    sc.CAPTIONED = os.path.join(d, "captioned")
    assert sc.figures_handed_back({}, [user], d) == ([], [sc.figures_handed_back({}, [user], d)[1][0]])  # named only: a note
    captioned(sc, d, fig)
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
    captioned(sc, d, fig)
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
    sc.SENT_STATE, sc.SKIP_STATE = os.path.join(d, "sent"), os.path.join(d, "skipped")
    fig = os.path.join(d, "analysis", "e", "figs", "a.png")
    os.makedirs(os.path.dirname(fig))
    open(fig, "w").write("v1")
    user = {"type": "user", "timestamp": "2026-11-12T10:00:00Z", "uuid": "u", "message": {"content": "hi"}}
    hb = os.path.join(d, "9999999999_x")
    open(hb, "w").write("Joaquin, see " + fig)
    captioned(sc, d, fig)
    os.utime(fig, (2e10, 2e10))
    r = sc.figures_handed_back({}, [user], d)[0]
    assert r and "--skip-figure" in r[0] and "--why" in r[0]            # (a) redrawn after its hand-back: still owed
    sc.skip_figure(fig, "superseded by the v2 figure")
    assert sc.figures_handed_back({}, [user], d)[0] == []                # (b) deferred with a reason: passes
    open(fig, "w").write("v2")
    assert sc.figures_handed_back({}, [user], d)[0] != []                # (c) new bytes: owed again


def test_skip_figure_needs_a_reason():
    d = tempfile.mkdtemp(prefix="figwhy_")
    fig = os.path.join(d, "a.png")
    open(fig, "w").write("v1")
    r = subprocess.run([sys.executable, os.path.join(HOOKS, "stop_conditions.py"), "--skip-figure", fig],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "--why" in r.stderr, (r.returncode, r.stderr)


def test_owed_figures_kit_case():
    # 2026-12-04: a hand-back named 17 KIT figures under backups/kit_2026-12-04/figs/ (outside analysis/), 14 were sent
    # (12:16 and 13:04 UTC), 3 never; the gate saw none of them and send_check recorded none of the 14 sends
    sys.path.insert(0, HOOKS)
    import stop_conditions as sc, send_check
    d = tempfile.mkdtemp(prefix="figkit_")
    sc.SENT_STATE = send_check.SENT_STATE = os.path.join(d, "sent")
    sc.SKIP_STATE = os.path.join(d, "skipped")
    figdir = os.path.join(d, "backups", "kit_2026-12-04", "figs")
    os.makedirs(figdir)
    names = ["fig%02d" % i for i in range(17)]
    for n in names:
        open(os.path.join(figdir, n + ".png"), "w").write(n)
    captioned(sc, d, *[os.path.join(figdir, n + ".png") for n in names] + [os.path.join(figdir, "zz.png")])
    spool = os.path.join(d, "spool")
    os.makedirs(spool)
    open(os.path.join(spool, "9999999999_a_b.txt"), "w").write(
        "Joaquin, the KIT figures:\n" + "\n".join(os.path.join(figdir, n + ".png") for n in names))
    assert len(sc.owed_figures([], spool)) == 17
    for n in names[:14]:                                                 # each send goes through send_check's hook path
        assert send_check.evaluate({"tool_input": {"files": [os.path.join(figdir, n + ".png")], "caption": "x"}},
                                   [], d) == 0
    left = [os.path.basename(f) for f, _ in sc.owed_figures([], spool)]
    assert left == [n + ".png" for n in names[14:]], left
    old = os.path.join(spool, "0000000100_a_b.txt")                     # a hand-back before OWED_FROM is history
    open(old, "w").write("Joaquin, " + os.path.join(figdir, "zz.png"))
    open(os.path.join(figdir, "zz.png"), "w").write("zz")
    assert "zz.png" not in str(sc.owed_figures([], spool))


def test_owed_figures_path_scratch_and_bad_line():
    # repo-reviewer 2026-12-04 on owed-gate: a same-named figure in another folder settled the owed one; scratchpad
    # renders and analysis/**/out/ images counted as owed; one malformed record line dropped the rest of the file
    sys.path.insert(0, HOOKS)
    import stop_conditions as sc, send_check
    d = tempfile.mkdtemp(prefix="figpath_")
    sc.SENT_STATE = send_check.SENT_STATE = os.path.join(d, "sent")
    sc.SKIP_STATE = os.path.join(d, "skipped")
    a, b = (os.path.join(d, x, "figs", "tt_ratio_hist.png") for x in ("backups", os.path.join("analysis", "k")))
    scratch, out = os.path.join(d, "scratchpad", "montage.png"), os.path.join(d, "analysis", "q", "out", "audit.png")
    for f in (a, b, scratch, out):
        os.makedirs(os.path.dirname(f), exist_ok=True)
        open(f, "w").write(f)
    captioned(sc, d, a, b, scratch, out)
    spool = os.path.join(d, "spool")
    os.makedirs(spool)
    open(os.path.join(spool, "1900000000_a_b.txt"), "w").write("Joaquin, see %s %s %s %s" % (a, b, scratch, out))
    os.utime(a, (2e9, 2e9))                                              # redrawn after the hand-back
    os.utime(b, (2e9, 2e9))
    assert sorted(f for f, _ in sc.owed_figures([], spool)) == sorted([a, b])
    open(sc.SENT_STATE, "w").write("garbage line\nx y notatime\n")
    open(b, "w").write("b2")                                             # its sent bytes differ from what is on disk now
    send_check.record_sent([b], d)
    open(b, "w").write("b3")
    os.utime(b, (2e9, 2e9))
    assert sorted(f for f, _ in sc.owed_figures([], spool)) == sorted([a, b])   # b's new bytes are not a's
    sc.skip_figure(a, "superseded by the analysis copy")
    assert [f for f, _ in sc.owed_figures([], spool)] == [b]             # deferring a leaves b owed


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
    sc.SENT_STATE = os.path.join(d, "sent")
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
    import send_check
    send_check.SENT_STATE = sc.SENT_STATE
    send_check.record_sent(pdfs, d)                                      # sent in a turn the tail no longer holds
    assert not sc.latex_pdfs_sent({}, [user, send([txt])], d)[0]
    open(pdfs[0], "w").write("redrawn")                                  # new bytes: he has only the old version
    assert sc.latex_pdfs_sent({}, [user, send([txt])], d)[0]


def test_figure_refused_on_every_stop():
    # 67ed88dcb (2026-12-04 05:04) turned the second refusal into a note; an owed figure now refuses every stop
    sys.path.insert(0, HOOKS)
    import stop_conditions as sc
    d = tempfile.mkdtemp(prefix="figevery_")
    sc.SENT_STATE, sc.SKIP_STATE = os.path.join(d, "sent"), os.path.join(d, "skipped")
    fig = os.path.join(d, "analysis", "e", "figs", "a.png")
    os.makedirs(os.path.dirname(fig))
    open(fig, "w").write("v1")
    open(os.path.join(d, "9999999999_x"), "w").write("Joaquin, see " + fig)
    captioned(sc, d, fig)
    later = {"type": "user", "timestamp": "2100-01-01T00:00:00Z", "uuid": "u2", "message": {"content": "hi"}}
    for _ in range(3):
        assert sc.figures_handed_back({}, [later], d)[0] != []           # also after a later message of his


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
