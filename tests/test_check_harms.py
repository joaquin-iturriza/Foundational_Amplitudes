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


def test_piped_real_submit_refused():
    """The harm: a piped submission that spends a pick unit. The 155 recorded refusals of 2026-11-29..12-14 whose
    piped `site submit` submits (tests/fixtures/check_misfires/piped_submit.json, kind 'submits') stay refused."""
    real = [x for x in _misfires("piped_submit") if x["kind"] == "submits"]
    assert len(real) == 155
    for x in real:
        assert _piped_refused(x["command"]), (x["ts"], x["command"][:200])
    cmd = "site submit ccin2p3 FA scripts/job_catalog_v3_short.sh --item x -- v4 --check"   # --check of the job, after --
    assert _piped_refused(cmd + " | tail") and not _piped_refused("set -o pipefail; " + cmd + " | tail")


def test_piped_check_help_spend_no_unit_and_pass():
    """--check and --help submit nothing: submit_guard spends no unit for them (named_submissions), so a pipe hides no
    refund. The 108 recorded refusals whose every piped submit is --check, --help or -h now pass."""
    import cmdparse, submit_guard as g
    misf = [x for x in _misfires("piped_submit") if x["kind"] == "check/help"]
    assert len(misf) == 108
    for x in misf:
        c = x["command"]
        assert not _piped_refused(c), (x["ts"], c[:200])
        units = [sp for sp in g.named_submissions(cmdparse.scan_text(c)) if sp[0] != "auto" and not sp[0].startswith("-")]
        assert not units, (x["ts"], c[:200])


# --- plan ask refuses a repeat of an answered question (653aed009; CLAUDE.md: an open question is argued once, again
# only with something new) -------------------------------------------------------------------------------------------

def _plan():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import plan
    return plan


def test_repeat_ask_padded_reask_refused():
    """The harm: an answered question asked again, here with a paragraph of context in front of it (the form an
    agent's re-ask takes). 7711a8652 asked overlap both ways when one ask is under half the other's length; that
    passes this padded re-ask (the long one's words are not 60% inside the short one), so the rule stays as it was.
    The 5 refusals it would have let through (tests/fixtures/check_misfires/repeat_ask.json: 2026-11-01, 11-09,
    11-17, 12-09, 12-13) were new questions on the answered one's subject; they stay refused (not fixed)."""
    P = _plan()
    rec = {x["ts"]: x for x in _misfires("repeat_ask")}
    same = rec["2026-11-12T03:33"]
    assert same["old"] == same["new"] and P.repeat_ask(same["old"], same["new"])
    padded = ("Since your answer the legends of the scaling figures were found missing twice more, on the "
              "catalogue comparison and on the transfer curves, and the main session again sent both without "
              "looking at them; the claudemd-keeper flagged the rule as the cause in its last pass. Three figures went out with unnamed "
              "curves this week (hp_defaults learning-rate sensitivity, critical batch pilot, zng collaboration "
              "context), each resent later with its legend fixed, costing a second message apiece. " + same["old"])
    assert len(P.words(padded)) > 2 * len(P.words(same["old"]))
    assert P.repeat_ask(same["old"], padded)
    for ts in ("2026-11-01T03:43", "2026-11-09T23:39", "2026-11-17T15:31", "2026-12-09T00:15", "2026-12-13T17:06"):
        assert P.repeat_ask(rec[ts]["old"], rec[ts]["new"]), ts


# --- plan_check's STALLED Stop gate (9f9476fef: catalog_coverage's owner stopped, steps 11 and 14 waiting on runs
# that ended, nothing live, and the main session's Stop let through) -------------------------------------------------

def _stall_gate(tmp_path, owner_mode):
    import test_plan_status as TPS
    env = dict(TPS.world(tmp_path), PLAN_OWNER_MODE=owner_mode)
    r = subprocess.run([sys.executable, os.path.join(HOOKS, "plan_check.py")], input="{}", env=env,
                       capture_output=True, text=True)
    return r.returncode, r.stderr


def test_stalled_entry_refuses_stop_owner_mode(tmp_path):
    """The harm, in the live setup (owner mode: settings.json registers owner_context.py)."""
    rc, err = _stall_gate(tmp_path, "1")
    assert rc == 2 and "catalog_coverage is STALLED" in err, err


def test_stalled_entry_refuses_stop_step_mode(tmp_path):
    """The same world in step mode (no owners): the Stop must still be refused on catalog_coverage, by the STALLED
    gate or by step mode's own 'waited on runs that ended' check. a0968bbd9 ran the STALLED gate in owner mode only."""
    rc, err = _stall_gate(tmp_path, "0")
    assert rc == 2 and "catalog_coverage" in err, err


# --- context_guard: an auto-compaction while a message of Joaquin's has no plan record (92e96e14c, 2026-12-03, after
# the V/B pretraining message of 2026-12-02 13:25 was lost to a compaction; cb2341b07's once-per-cycle bound applies
# to the model's items only, which since 660f7fad6 never hold a compaction) ---------------------------------------

def test_unmapped_message_holds_every_auto_compaction(tmp_path, monkeypatch, capsys):
    """The harm: the second auto-compaction of a cycle (the REFUSED marker written by the first) with his message
    still unmapped, under 1.3x the window. 7cde0e6c3 let it through (read REFUSED); it stays refused. Above 1.3x it
    goes through carrying the item (the bound)."""
    import io, context_guard as cg
    for k in ("WANTED", "CHECKED", "FLUSHED", "REFUSED", "CARRY"):
        monkeypatch.setattr(cg, k, str(tmp_path / k))
    um = "2026-12-02T13:25 'pretrain on V/B, not on the trees': no plan record"
    monkeypatch.setattr(cg, "unmapped_lines", lambda tr: [um])
    monkeypatch.setattr(cg, "pending", lambda tr: [])
    monkeypatch.setattr(cg, "window_tokens", lambda: 500000)
    size = [400000]
    monkeypatch.setattr(cg, "context_tokens", lambda tr: size[0])

    def pre():
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"hook_event_name": "PreCompact", "trigger": "auto",
                                                                   "transcript_path": str(tmp_path / "t.jsonl")})))
        return cg.main()
    assert pre() == 2 and um in capsys.readouterr().err
    assert os.path.exists(cg.REFUSED)
    assert pre() == 2                                  # the second of the cycle: still held
    size[0] = 660000
    assert pre() == 0 and um in open(cg.CARRY).read()  # past 1.3x: through, carried


# --- the supervisor's idle wake, site idle_pass (2026-11-05: warm_start listed RESUME with nothing of it running and
# nothing woke anyone for 19 h; Joaquin 2026-11-05T03:58 "I don't understand why nothing was running, there are a ton
# of things to do") --------------------------------------------------------------------------------------------------

def _idle_world():
    import sqlite3, test_plan_status as TPS
    c = sqlite3.connect(":memory:")
    c.executescript(TPS.RUNS_SCHEMA)
    return c


def _idle(s, c, live_items, now):
    for i, it in enumerate(live_items):
        c.execute("insert into runs (id, project, site, state, item, submitted) values (?, 'FA', 'ccin2p3', "
                  "'RUNNING', ?, ?)", ("FA-ccin2p3-live%d" % i, it, now - 3600))
    out = "RESUME warm_start a0stopped: ready step 3 of warm_start has no one working on it\n"
    s.idle_pass(c, "FA", ROOT, next_out=out, now=now - 31 * 60)        # first seen
    s.idle_pass(c, "FA", ROOT, next_out=out, now=now)                  # 31 min later
    return [m for m, in c.execute("select msg from events where kind='STALLED'")]


def test_idle_wake_per_entry():
    """The harm: an entry `plan next` lists for RESUME, nothing of it running, and no event for 30 min. idle_pass
    counted every job of the project, so any other entry's live job kept it silent: it never fired (`site events
    --all` holds no idle: key). Per entry, another entry's job no longer hides it; the entry's own live job still
    does (its end wakes its owner)."""
    import time
    s = _site()
    now = int(time.time())
    assert any("warm_start" in m for m in _idle(s, _idle_world(), [], now))                # the 11-05 state itself
    assert not _idle(s, _idle_world(), ["warm_start"], now)                                 # its own job live
    assert any("warm_start" in m for m in _idle(s, _idle_world(), ["catalog_case"], now))  # another entry's job live
    c = _idle_world()
    c.execute("insert into events (ts, project, item, kind, key, msg) values (?, 'FA', 'warm_start', 'STALLED', "
              "'stalled:warm_start', 'warm_start is STALLED')", (now,))
    assert _idle(s, c, [], now) == ["warm_start is STALLED"]                                # stalled_pass's event: no second
