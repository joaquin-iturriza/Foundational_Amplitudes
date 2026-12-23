"""The words log (C1) and the outbox and its batch holder (C5) of
plan/design_2026-12.txt, each replayed on transcript fixtures shaped like the harness's records (2.1.347).

    .venv-cpu/bin/python -m pytest tests/test_words_outbox.py -q
"""
import re
import _tmpdir  # noqa: F401
import importlib, json, os, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOOKS = os.path.join(ROOT, ".claude", "hooks")
A = "a0123456789abcdef"            # a worker
B = "afedcba9876543210"
S = "sess-test"


def J(x):
    return json.dumps(x, separators=(",", ":"))          # the harness writes compact JSON


class World:
    def __init__(self):
        self.d = tempfile.mkdtemp(prefix="outbox_")
        self.tr = os.path.join(self.d, S + ".jsonl")
        open(self.tr, "w").close()
        self.env = {"OUTBOX_DIR": os.path.join(self.d, "outbox"), "OUTBOX_PAUSE": os.path.join(self.d, "pause"),
                    "OUTBOX_RUNS_DB": os.path.join(self.d, "runs.db"), "OUTBOX_STUDIES": os.path.join(self.d, "S.md"),
                    "OUTBOX_NOTICES": os.path.join(self.d, "notices.pending"), "WORDS_LOG": os.path.join(self.d, "log.txt"),
                    "BATCH_POLL": "0.1", "BATCH_ONCE_S": "0.2", "CLAUDE_PROJECT_DIR": ROOT,
                    "OUTBOX_SUPERVISOR_LOCK": os.path.join(self.d, "supervisor.lock"),
                    "OUTBOX_SUPERVISOR_HEARTBEAT": os.path.join(self.d, "supervisor.hb"),
                    "OUTBOX_SUPERVISOR_OFF": os.path.join(self.d, "supervisor_off"),
                    "OUTBOX_EVENTS_SEEN": os.path.join(self.d, "events_seen.json"),
                    "BATCH_NEEDS_CMD": "exit 0", "BATCH_NEEDS_S": "0.1", "OUTBOX_NEEDS_CMD": "true"}
        os.environ.update(self.env)
        sys.path[:0] = [HOOKS, os.path.join(ROOT, "tools")]
        import words_log, outbox, batch_timer
        self.wl = importlib.reload(words_log)
        self.ob = importlib.reload(outbox)
        self.bt = importlib.reload(batch_timer)
        self.n = 0
        self.procs = []
        self.supervisor(os.getpid())                       # a live supervisor with a fresh beat, unless a test says not

    def supervisor(self, pid, beat_age=None, start=None):
        """the lock names `pid` with its start ticks (None: no lock file), the heartbeat is beat_age seconds old
        (default: fresh with a pid, 3 hours old without one)"""
        beat_age = (0 if pid else 3 * 3600) if beat_age is None else beat_age
        lk = self.env["OUTBOX_SUPERVISOR_LOCK"]
        if pid is None:
            if os.path.exists(lk):
                os.unlink(lk)
        else:
            open(lk, "w").write("%d %s\n" % (pid, start or self.ob.proc_ticks(pid)))
        open(self.env["OUTBOX_SUPERVISOR_HEARTBEAT"], "w").write("%d\n" % (time.time() - beat_age))

    def close(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()

    def add(self, *recs):
        with open(self.tr, "a") as f:
            for r in recs:
                f.write(J(r) + "\n")

    def uid(self):
        self.n += 1
        return "u%d" % self.n

    def say(self, text):                     # the main session's text
        self.add({"type": "assistant", "uuid": self.uid(), "message": {"content": [{"type": "text", "text": text}]}})

    def typed(self, text, ts="2026-12-18T10:00:00.000Z"):
        u = self.uid()
        self.add({"type": "user", "uuid": u, "promptId": "p" + u, "origin": {"kind": "human"}, "promptSource": "typed",
                  "timestamp": ts, "message": {"role": "user", "content": text}})
        return "p" + u

    def queued(self, text, kind="human", ts="2026-12-18T10:01:00.000Z"):
        self.add({"type": "attachment", "uuid": self.uid(), "timestamp": ts, "attachment": {
            "type": "queued_command", "prompt": text, "origin": {"kind": kind}, "commandMode": "prompt"}})

    def notification_start(self, text):
        self.add({"type": "user", "uuid": self.uid(), "origin": {"kind": "task-notification"}, "promptSource": "system",
                  "message": {"role": "user", "content": text}})

    def bash_bg(self, tu, command, task):
        self.add({"type": "assistant", "uuid": self.uid(), "message": {"content": [{"type": "tool_use", "id": tu,
                  "name": "Bash", "input": {"command": command, "run_in_background": True}}]}},
                 {"type": "user", "uuid": self.uid(), "message": {"content": [{"type": "tool_result", "tool_use_id": tu,
                  "content": "Command running in background with ID: %s. Output is being written to: %s" % (
                      task, os.path.join(self.d, task + ".output"))}]}, "toolUseResult": {"backgroundTaskId": task}})

    def bash_end(self, tu, task, out_lines=()):
        of = os.path.join(self.d, task + ".output")
        open(of, "w").write("".join(l + "\n" for l in out_lines))
        self.add({"type": "queue-operation", "operation": "enqueue", "content":
                  "<task-notification>\n<task-id>%s</task-id>\n<tool-use-id>%s</tool-use-id>\n<output-file>%s"
                  "</output-file>\n<status>completed</status>\n</task-notification>" % (task, tu, of)})

    def agent_launch(self, tu, agent, description, prompt):
        self.add({"type": "assistant", "uuid": self.uid(), "message": {"content": [{"type": "tool_use", "id": tu,
                  "name": "Agent", "input": {"description": description, "prompt": prompt}}]}},
                 {"type": "user", "uuid": self.uid(), "message": {"content": [{"type": "tool_result", "tool_use_id": tu,
                  "content": [{"type": "text", "text": "Async agent launched successfully.\nagentId: %s (internal ID)"
                               % agent}]}]}, "toolUseResult": {"agentId": agent}})

    def hook(self, script, mode, inp):
        inp = dict({"session_id": S, "transcript_path": self.tr, "cwd": ROOT}, **inp)
        r = subprocess.run([sys.executable, os.path.join(HOOKS, script), mode], input=J(inp), capture_output=True,
                           text=True, env=dict(os.environ, **self.env))
        return r.returncode, r.stdout, r.stderr

    def report(self, agent, text, routine=False):
        body = ("[Subagent hand-back] The text below is the final report of a subagent. The report follows:\n  %s%s"
                % ("ROUTINE: " if routine else "", text))
        return '<agent-message from="%s">\n%s\n</agent-message>' % (agent, body)

    def prompt(self, p):
        rc, out, err = self.hook("outbox_hook.py", "prompt", {"hook_event_name": "UserPromptSubmit", "prompt": p})
        assert rc == 0, err
        return json.loads(out) if out.strip() else None

    def entries(self):
        return self.ob.load(S)

    def holder(self):
        """a real holder process, launched in the transcript and alive by its pid file"""
        p = subprocess.Popen([sys.executable, os.path.join(ROOT, "tools", "batch_timer.py"), "--session", S,
                              "--transcript", self.tr],
                             stdout=subprocess.PIPE, text=True, env=dict(os.environ, **self.env))
        self.procs.append(p)
        for _ in range(100):
            if self.ob.pid_ok(S):
                break
            time.sleep(0.05)
        self.bash_bg("toolu_hold%d" % len(self.procs), "python3 tools/batch_timer.py", "bhold%d" % len(self.procs))
        return p


def log_text(w):
    return open(w.env["WORDS_LOG"]).read() if os.path.exists(w.env["WORDS_LOG"]) else ""


# ------------------------------------------------------------------ C1 the words log
def test_c1_typed_message_logged_with_what_it_answers():
    w = World()
    w.say("Two options: 1. rerun at 8k, 2. keep 4k. Which do you want?")
    rc, _, _ = w.hook("words_log.py", "prompt", {"hook_event_name": "UserPromptSubmit", "prompt": "1. 8k is fine."})
    t = log_text(w)
    assert rc == 0 and "-- Joaquin:\n1. 8k is fine." in t and "1. rerun at 8k, 2. keep 4k" in t and "| typed |" in t


def test_c1_queued_message_logged_by_the_turn_end_scan():
    w = World()
    w.typed("first message")
    w.say("working on it")
    w.queued("And also check the Jean Zay disk, it was full yesterday")
    rc, _, _ = w.hook("words_log.py", "stop", {"hook_event_name": "Stop"})
    t = log_text(w)
    assert rc == 0 and "check the Jean Zay disk" in t and "| queued |" in t and "first message" in t
    w.hook("words_log.py", "stop", {"hook_event_name": "Stop"})          # a second scan logs nothing again
    assert log_text(w).count("check the Jean Zay disk") == 1


def test_c1_typed_then_scanned_is_logged_once():
    w = World()
    pid = w.typed("Yes, do that now")
    w.hook("words_log.py", "prompt", {"hook_event_name": "UserPromptSubmit", "prompt": "Yes, do that now",
                                      "prompt_id": pid})
    w.hook("words_log.py", "stop", {"hook_event_name": "Stop"})
    assert log_text(w).count("-- Joaquin:\nYes, do that now") == 1


def test_c1_agent_report_and_notifications_not_logged():
    w = World()
    rep = w.report(A, "the figure is done")
    w.hook("words_log.py", "prompt", {"hook_event_name": "UserPromptSubmit", "prompt": rep})
    w.hook("words_log.py", "prompt", {"hook_event_name": "UserPromptSubmit",
                                      "prompt": "<task-notification>\n<task-id>b1</task-id></task-notification>"})
    w.queued(rep, kind="peer")
    w.notification_start("<task-notification><task-id>b2</task-id></task-notification>")
    w.hook("words_log.py", "stop", {"hook_event_name": "Stop"})
    assert "-- Joaquin:" not in log_text(w)


def test_c1_subagent_prompt_not_logged():
    w = World()
    w.hook("words_log.py", "prompt", {"hook_event_name": "UserPromptSubmit", "prompt": "do the step", "agent_id": A})
    assert log_text(w) == ""


# ------------------------------------------------------------------ C5 holding
def test_c5_replay_12_16_no_holder_report_goes_through():
    """12-16 03:29: a report arrived after the waiter had returned; it was held for a wake that never came. Now: no
    holder launched -> through, in context."""
    w = World()
    w.bash_bg("toolu_w", "site events --wait --debounce 600", "bw")       # the old waiter, returned
    w.bash_end("toolu_w", "bw")
    assert w.prompt(w.report(A, "result ready")) is None
    assert [e["state"] for e in w.entries()] == ["in context"]


def test_c5_pending_launch_dead_pid_goes_through():
    w = World()
    w.bash_bg("toolu_h", "python3 tools/batch_timer.py", "bh")           # launched, no notice: one fact
    os.makedirs(w.ob.DIR, exist_ok=True)
    open(w.ob.pid_path(S), "w").write("999999 123\n")                    # but the pid is dead: the other fails
    assert w.prompt(w.report(A, "result ready")) is None
    assert w.entries()[0]["state"] == "in context"


def test_c5_live_pid_without_launch_in_transcript_goes_through():
    w = World()
    p = subprocess.Popen([sys.executable, os.path.join(ROOT, "tools", "batch_timer.py"), "--session", S],
                         stdout=subprocess.PIPE, text=True, env=dict(os.environ, **w.env))
    w.procs.append(p)
    for _ in range(100):
        if w.ob.pid_ok(S):
            break
        time.sleep(0.05)
    assert w.ob.pid_ok(S) and w.prompt(w.report(A, "x")) is None
    w.close()


def test_c5_holder_running_holds_then_its_exit_carries_the_batch():
    w = World()
    p = w.holder()
    out = w.prompt(w.report(A, "the per-region figure is ready"))
    assert out and out["decision"] == "block" and w.entries()[0]["state"] == "held"
    assert w.prompt(w.report(B, "second study's result"))["decision"] == "block"     # two reports, one window
    es = w.entries()
    for e in es:
        e["time"] -= w.ob.WINDOW_S + 1                                     # the window has passed
    w.ob.save(S, es)
    stdout, _ = p.communicate(timeout=10)
    assert p.returncode == 0 and "HOLDER: window, 2 report(s) held" in stdout and "outbox.py take" in stdout
    assert not os.path.exists(w.ob.pid_path(S))
    msg = w.ob.take([S], w.tr)
    assert "per-region figure is ready" in msg and "second study's result" in msg and "Open questions" not in msg
    assert "Restart the holder" in msg and all(e["state"] == "sent" for e in w.entries())
    assert "per-region" not in w.ob.take([S], w.tr)                       # once each


def test_c5_turn_end_check_held_and_no_holder_refuses():
    w = World()
    p = w.holder()
    w.prompt(w.report(A, "held one"))
    p.kill(); p.wait()
    rc, _, err = w.hook("outbox_hook.py", "stop", {"hook_event_name": "Stop"})
    assert rc == 2 and "batch_timer.py" in err
    w.bash_end("toolu_hold1", "bhold1", ["HOLDER: DO NOT RESTART: holder pid 1 already runs"])
    assert w.hook("outbox_hook.py", "stop", {"hook_event_name": "Stop"})[0] == 0     # its notice says not to restart


def test_c5_waiting_notice_blocked_worker_starting_its_wait_wakes_nobody():
    w = World()
    note = ("<task-notification>\n<task-id>%s</task-id>\n<status>completed</status>\n<summary>Agent \"x\" is waiting"
            "</summary>\n<result>This agent has not reported yet: it is waiting on its own background work and will "
            "deliver its report through SubagentHandback when that finishes.\n</result>\n</task-notification>") % A
    out = w.prompt(note)
    assert out and out["decision"] == "block"


def test_c5_delivered_notice_blocked_when_the_report_is_in_the_outbox():
    w = World()
    p = w.holder()
    w.prompt(w.report(A, "done"))                                          # held: never in the transcript
    note = ("<task-notification>\n<task-id>%s</task-id>\n<status>completed</status>\n<result>This agent's report was "
            "delivered to you as a message from \"%s\" (its SubagentHandback call). Read it there.\n</result>\n"
            "</task-notification>") % (A, A)
    assert w.prompt(note)["decision"] == "block"
    assert w.prompt(note.replace(A, B)) is None                            # B never reported: it goes through
    assert w.prompt(note.replace("completed", "killed")) is None
    w.close()


def test_c5_crash_loop_breaks_after_three_and_tells_once():
    w = World()
    t = time.time()
    os.makedirs(w.ob.DIR, exist_ok=True)
    for i, pid in enumerate((900001, 900002, 900003)):                    # three holders dead within 60 s of start
        w.bt.record(S, {"pid": pid, "start": t - 300 + i * 30, "ticks": "1"})
        w.bt.record(S, {"pid": pid, "end": t - 300 + i * 30 + 5, "reason": "error"})
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "batch_timer.py"), "--session", S],
                       capture_output=True, text=True, env=dict(os.environ, **w.env), timeout=10)
    assert "DO NOT RESTART" in r.stdout and w.ob.broken(S)
    w.bash_bg("toolu_h", "python3 tools/batch_timer.py", "bh")
    open(w.ob.pid_path(S), "w").write("%d %s\n" % (os.getpid(), w.ob.proc_ticks(os.getpid())))   # even if one looked alive
    out = w.prompt(w.report(A, "result"))
    assert w.entries()[0]["state"] == "in context"                         # unheld
    assert out and "broken" in out["hookSpecificOutput"]["additionalContext"]
    out2 = w.prompt(w.report(B, "another"))
    assert out2 is None                                                    # told once
    es = w.entries(); es[0]["state"] = "held"; w.ob.save(S, es)
    assert w.hook("outbox_hook.py", "stop", {"hook_event_name": "Stop"})[0] == 0      # the check passes


def test_c5_old_quick_exits_do_not_break():
    w = World()
    t = time.time()
    os.makedirs(w.ob.DIR, exist_ok=True)
    for pid in (900001, 900002, 900003):
        w.bt.record(S, {"pid": pid, "start": t - 3600, "ticks": "1"})
        w.bt.record(S, {"pid": pid, "end": t - 3590, "reason": "error"})
    assert w.bt.quick_exits(S, t) == 0


def test_c5_routine_ready_step_nothing_in_flight_is_not_routine():
    w = World()
    open(w.env["OUTBOX_STUDIES"], "w").write("# Studies\n\n## ft_edge: the edge\n- status: running\n- next steps:\n"
                                             "  - [3] read the trajectory (ready)\n- checks: none\n\n"
                                             "## loop_r: R\n- status: running\n- next steps:\n  - [1] waits on runs\n")
    w.agent_launch("toolu_r", A, "ft_edge worker", "brief")
    w.agent_launch("toolu_q", B, "loop_r worker", "brief")
    w.ob.add(S, A, w.report(A, "acked two run events", routine=True)[34:-17], "in context")
    w.ob.add(S, B, w.report(B, "acked one run event", routine=True)[34:-17], "in context")
    msg = w.ob.take([S], w.tr)
    assert "ROUTINE, but ft_edge has a ready step" in msg and "acked two run events" not in msg
    assert "acked one run event" not in msg and "routine" not in msg.split("\n")[0]
    assert all(e["state"] == "sent" for e in w.entries())                 # the routine one too, unprinted


def test_c5_only_routine_reports_held_no_exit_after_10_minutes():
    w = World()
    p = w.holder()
    assert w.prompt(w.report(A, "acked a run event", routine=True))["decision"] == "block"
    es = w.entries()
    es[0]["time"] -= w.ob.WINDOW_S + 60
    w.ob.save(S, es)
    time.sleep(1.0)
    assert p.poll() is None                                               # no exit: nothing would be sent
    assert w.hook("outbox_hook.py", "stop", {"hook_event_name": "Stop"})[0] == 0     # and no refusal for it
    assert w.prompt(w.report(B, "a finding")) ["decision"] == "block"
    es = w.entries()
    es[1]["time"] -= w.ob.WINDOW_S + 1
    w.ob.save(S, es)
    stdout, _ = p.communicate(timeout=10)
    assert "HOLDER: window" in stdout                                     # a real report makes the window
    msg = w.ob.take([S], w.tr)
    assert "a finding" in msg and "acked a run event" not in msg and all(e["state"] == "sent" for e in w.entries())


def test_c5_routine_with_a_pending_wait_stays_routine():
    w = World()
    open(w.env["OUTBOX_STUDIES"], "w").write("## ft_edge: e\n- status: running\n- next steps:\n  - [3] x (ready)\n")
    w.agent_launch("toolu_r", A, "ft_edge worker", "brief")
    sub = w.ob.subagent_transcript(w.tr, A)
    os.makedirs(os.path.dirname(sub), exist_ok=True)
    tr, w.tr = w.tr, sub
    w.bash_bg("toolu_sw", "site wait FA-ccin2p3-12345678", "bsw")
    w.tr = tr
    w.ob.add(S, A, w.report(A, "submitted, waiting", routine=True)[34:-17], "in context")
    assert "submitted, waiting" not in w.ob.take([S], w.tr)


def test_c5_pause_holds_without_holder_and_holder_exits_on_lift():
    w = World()
    open(w.env["OUTBOX_PAUSE"], "w").write("pause until tomorrow\n")
    assert w.prompt(w.report(A, "x"))["decision"] == "block"               # no holder at all
    assert w.hook("outbox_hook.py", "stop", {"hook_event_name": "Stop"})[0] == 0
    p = w.holder()
    time.sleep(0.4)
    assert p.poll() is None                                               # paused: it stays
    os.unlink(w.env["OUTBOX_PAUSE"])
    stdout, _ = p.communicate(timeout=10)
    assert "pause lifted" in stdout


def test_n_holder_wakes_for_a_study_that_needs_a_worker_and_take_lists_it():
    """agent_redesign step 51: with no report held, the holder exits when tools/needs_worker.py --new exits 3, never
    while the pause holds; take prints the needs-worker block for the main session."""
    w = World()
    open(w.env["OUTBOX_PAUSE"], "w").write("pause\n")
    w.env["BATCH_NEEDS_CMD"] = "exit 3"
    p = w.holder()
    time.sleep(0.5)
    assert p.poll() is None                                               # paused: no wake for it
    os.unlink(w.env["OUTBOX_PAUSE"])
    stdout, _ = p.communicate(timeout=10)
    assert "studies need a worker" in stdout
    os.environ["OUTBOX_NEEDS_CMD"] = "echo 'Running studies with no live worker'; echo '  x: no live worker; [1] ready'"
    out = importlib.reload(w.ob).take([S], w.tr)
    assert "For you, not for Joaquin" in out and "x: no live worker" in out
    os.environ["OUTBOX_NEEDS_CMD"] = "echo 'No running study needs a worker.'"
    assert "For you, not for Joaquin" not in importlib.reload(w.ob).take([S], w.tr)
    os.environ["OUTBOX_NEEDS_CMD"] = "true"


def test_c5_queued_report_into_outbox_at_turn_end():
    w = World()
    w.queued(w.report(A, "folded into the running turn"), kind="peer")
    w.hook("outbox_hook.py", "stop", {"hook_event_name": "Stop"})
    es = w.entries()
    assert len(es) == 1 and es[0]["state"] == "in context" and es[0]["agent"] == A
    w.hook("outbox_hook.py", "stop", {"hook_event_name": "Stop"})
    assert len(w.entries()) == 1


def test_c5_hook_errors_fail_open():
    r = subprocess.run([sys.executable, os.path.join(HOOKS, "outbox_hook.py"), "prompt"], input="not json",
                       capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout == ""


def test_c10_dispatcher_notice_reaches_the_next_prompt_once():
    w = World()
    open(w.env["OUTBOX_NOTICES"], "w").write("the check x was switched off for 30 minutes; it is back on.\n")
    out = w.prompt("hello")
    assert "Tell Joaquin in one line" in out["hookSpecificOutput"]["additionalContext"]
    assert w.prompt("hello again") is None


def now_ts(dt_s=0):
    return time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(time.time() + dt_s))


def test_c5_turn_end_no_holder_refused_once_then_passes():
    w = World()
    w.typed("hello")
    rc, _, err = w.hook("outbox_hook.py", "stop", {"hook_event_name": "Stop"})
    assert rc == 2 and "batch_timer.py" in err
    assert w.hook("outbox_hook.py", "stop", {"hook_event_name": "Stop"})[0] == 0     # once per turn
    w.typed("next")
    assert w.hook("outbox_hook.py", "stop", {"hook_event_name": "Stop"})[0] == 2
    p = w.holder()                                                        # the one command clears it
    w.typed("third")
    assert w.hook("outbox_hook.py", "stop", {"hook_event_name": "Stop"})[0] == 0
    w.close()


def test_c5_holder_crashing_at_start_ends_broken_not_in_a_loop():
    w = World()
    os.makedirs(w.ob.pid_path(S))                                         # writing the pid file crashes every holder
    env = dict(os.environ, **w.env)
    rcs = []
    for i in range(4):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "batch_timer.py"), "--session", S],
                           capture_output=True, text=True, env=env, timeout=10)
        rcs.append((r.returncode, "DO NOT RESTART" in r.stdout))
        w.bash_bg("toolu_c%d" % i, "python3 tools/batch_timer.py", "bc%d" % i)
        w.bash_end("toolu_c%d" % i, "bc%d" % i, (r.stdout or r.stderr).splitlines()[-1:])
    assert [x[0] != 0 for x in rcs[:3]] == [True] * 3 and rcs[3] == (0, True), rcs
    assert w.ob.broken(S)
    w.typed("hello")
    assert w.hook("outbox_hook.py", "stop", {"hook_event_name": "Stop"})[0] == 0     # broken: no refusal, no loop
    out = w.prompt(w.report(A, "a finding"))                                         # reports go through,
    assert (out or {}).get("decision") != "block" and w.entries()[-1]["state"] == "in context"
    assert "broken" in out["hookSpecificOutput"]["additionalContext"]                # and Joaquin is told once


def _repo(w, commits):
    """a git repo of `commits` [(path, subject)], returning their short shas"""
    g = os.path.join(w.d, "repo")
    os.makedirs(g)
    run = lambda *a: subprocess.run(["git", "-C", g] + list(a), capture_output=True, text=True, check=True).stdout
    run("init", "-q")
    shas = []
    for i, (p, subj) in enumerate(commits):
        os.makedirs(os.path.dirname(os.path.join(g, p)) or g, exist_ok=True)
        open(os.path.join(g, p), "a").write("%d\n" % i)
        run("add", p)
        run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--no-verify", "-m", subj)
        shas.append(run("rev-parse", "--short", "HEAD").strip())
    w.ob.GIT = g
    return shas


def _runs(w, rows):
    import sqlite3
    c = sqlite3.connect(w.env["OUTBOX_RUNS_DB"])
    c.execute("CREATE TABLE runs (id TEXT, project TEXT, item TEXT, state TEXT, submitted REAL, finished REAL)")
    c.executemany("INSERT INTO runs VALUES (?, 'FA', 'ft_edge', 'COMPLETED', ?, NULL)", rows)
    c.commit()
    c.close()


def _ts(s):
    import datetime as _dt
    return _dt.datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=_dt.timezone.utc).timestamp()


def test_c9_take_lists_missing_review_marks_for_a_finding():
    w = World()
    shas = _repo(w, [("analysis/ft_edge/a.py", "ft_edge: reader"), ("tools/x.py", "ft_edge: tool fix"),
                     ("analysis/loop_r/b.py", "loop_r: other study")])
    _runs(w, [("FA-ccin2p3-0000aaaa", _ts("2026-12-17 10:00")), ("FA-ccin2p3-0000bbbb", _ts("2026-12-15 09:00"))])
    open(w.env["OUTBOX_STUDIES"], "w").write(
        "## ft_edge: e\n- status: running\n- checks: design reviewed 2026-12-16: PASS; code reviewed %s; "
        "words-check 2026-12-17\n" % shas[0])
    w.agent_launch("toolu_f", A, "ft_edge worker", "brief")
    w.ob.add(S, A, w.report(A, "finding: runs FA-ccin2p3-0000aaaa and FA-ccin2p3-0000bbbb, FA-ccin2p3-0000cccc")[34:-17],
             "in context", t=time.time() + 5)
    msg = w.ob.take([S], w.tr)
    line = [l for l in msg.splitlines() if l.startswith("  ft_edge: [")][0]
    assert "code reviewed: MISSING, 1 commit(s) of the study since %s: %s" % (shas[0], shas[1]) in line
    assert shas[2] not in line                                            # another study's commit is not counted
    assert "words-check: MISSING" not in line                             # recorded, no earlier hand-back used it
    assert "finding: runs" not in msg and w.entries()[0]["state"] == "withheld"
    assert "MISSING for FA-ccin2p3-0000bbbb" in line and "0000aaaa," not in line   # submitted before the review
    assert "not in the run registry: FA-ccin2p3-0000cccc" in line


def test_c9_take_all_marks_ok_and_routine_gets_no_checks():
    w = World()
    shas = _repo(w, [("analysis/ft_edge/a.py", "ft_edge: reader"), ("analysis/loop_r/b.py", "loop_r: x")])
    _runs(w, [("FA-ccin2p3-0000aaaa", _ts("2026-12-17 10:00"))])
    open(w.env["OUTBOX_STUDIES"], "w").write(
        "## ft_edge: e\n- status: running\n- checks: design reviewed 2026-12-16: PASS; code reviewed %s; "
        "words-check 2026-12-18T09:30\n" % shas[0])
    w.agent_launch("toolu_f", A, "ft_edge worker", "brief")
    w.agent_launch("toolu_g", B, "ft_edge second worker", "brief")
    w.ob.add(S, A, w.report(A, "finding on FA-ccin2p3-0000aaaa")[34:-17], "in context", t=_ts("2026-12-18 09:00"))
    w.ob.add(S, B, w.report(B, "acked", routine=True)[34:-17], "in context", t=_ts("2026-12-18 09:00"))
    msg = w.ob.take([S], w.tr)
    lines = [l for l in msg.splitlines() if l.startswith("checks for ft_edge")]
    assert len(lines) == 1
    assert "code reviewed: OK" in lines[0] and "words-check: OK" in lines[0] and "design reviewed: OK" in lines[0]


def test_c9_no_marks_at_all():
    w = World()
    _repo(w, [("analysis/ft_edge/a.py", "ft_edge: reader")])
    open(w.env["OUTBOX_STUDIES"], "w").write("## ft_edge: e\n- status: running\n- checks: none recorded\n")
    w.agent_launch("toolu_f", A, "ft_edge worker", "brief")
    w.ob.add(S, A, w.report(A, "a finding with no run")[34:-17], "in context")
    line = [l for l in w.ob.take([S], w.tr).splitlines() if l.startswith("  ft_edge: [")][0]
    assert "code reviewed: MISSING (no `code reviewed <commit>` in the section; 1 commit(s)" in line
    assert "words-check: MISSING" in line


def test_unsent_all_skips_the_holder_log():
    # the holder writes <session>.holder.jsonl in the outbox dir; --all once read it as an outbox (KeyError 'state')
    h = World()
    try:
        d = h.env["OUTBOX_DIR"]
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, S + ".holder.jsonl"), "w").write(J({"time": 1, "event": "start"}) + "\n")
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "outbox.py"), "unsent", "--all"],
                           capture_output=True, text=True, env=dict(os.environ, **h.env))
        assert r.returncode == 0, r.stderr
    finally:
        h.close()


# ------------------------------------------------------------------ H3: the cases of the retired notification_absorb tests
def test_h3_mid_run_message_without_handback_is_held():
    """test_handback_batch leak (1), 2026-11-12: a mid-run SendMessage with no hand-back marker is batched too."""
    w = World()
    w.holder()
    mid = '<agent-message from="%s">\nJoaquin, the disk-usage count has finished.\n\n- tmp: 322\n</agent-message>' % A
    assert w.prompt(mid)["decision"] == "block" and w.entries()[0]["state"] == "held"
    w.close()


def test_h3_old_outbox_entry_does_not_absorb_a_later_runs_notice():
    """test_handback_batch leak (2): an older run's report of the same agent id does not absorb a later notice."""
    w = World()
    w.ob.add(S, A, w.report(A, "old run's report")[34:-17], "held", t=time.time() - w.ob.FRESH_S - 60)
    note = ("<task-notification>\n<task-id>%s</task-id>\n<status>completed</status>\n<result>This agent's report was "
            "delivered to you as a message from \"%s\" (its SubagentHandback call). Read it there.\n</result>\n"
            "</task-notification>") % (A, A)
    assert w.prompt(note) is None


def test_h3_reused_pid_with_other_start_ticks_is_no_holder():
    """test_handback_batch: a pid file whose start ticks differ from the live process (a reused pid) is not alive."""
    w = World()
    w.bash_bg("toolu_h", "python3 tools/batch_timer.py", "bh")
    os.makedirs(w.ob.DIR, exist_ok=True)
    open(w.ob.pid_path(S), "w").write("%d 12345\n" % os.getpid())
    assert not w.ob.pid_ok(S) and w.prompt(w.report(A, "x")) is None


def test_h3_prompt_inside_an_agent_passes():
    w = World()
    w.holder()
    rc, out, _ = w.hook("outbox_hook.py", "prompt", {"hook_event_name": "UserPromptSubmit", "agent_id": B,
                                                     "prompt": w.report(A, "x")})
    assert rc == 0 and out.strip() == "" and w.entries() == []
    w.close()


# ------------------------------------------------------------------ H2: the one turn-end check, the supervisor side
def stop(w, inp=None):
    return w.hook("outbox_hook.py", "stop", dict({"hook_event_name": "Stop"}, **(inp or {})))


def test_h2_no_live_supervisor_refused_once_then_passes():
    w = World()
    w.holder()
    w.supervisor(None)
    w.typed("hello")
    rc, _, err = stop(w)
    assert rc == 2 and "site supervise --project FA" in err and "run_in_background" in err and "OUTBOX" not in err
    assert stop(w)[0] == 0                                                # the second Stop of that turn passes
    w.close()


def test_h2_lockless_supervisor_with_a_fresh_beat_is_not_doubled():
    """a supervisor older than the lock (no lock file) beating within two intervals: no refusal, so no second one"""
    w = World()
    w.holder()
    w.supervisor(None, beat_age=300)
    w.typed("hello")
    assert stop(w)[0] == 0
    w.supervisor(None, beat_age=w.ob.SUP_STALE_S + 60)
    w.typed("next")
    assert stop(w)[0] == 2
    w.close()


def test_h2_dead_pid_in_lock_is_no_supervisor():
    w = World()
    w.holder()
    w.supervisor(999999, start="123")
    w.typed("hello")
    assert stop(w)[0] == 2
    w.close()


def test_h2_live_and_fresh_passes_stale_started_here_refused_with_pid():
    w = World()
    w.holder()
    w.typed("hello")
    assert stop(w)[0] == 0                                                # live, fresh beat
    w.supervisor(os.getpid(), beat_age=w.ob.SUP_STALE_S + 120)
    w.bash_bg("toolu_sup", "site supervise --project FA", "bsup")         # its launch is in this transcript
    sup_out(w, "bsup", os.getpid())                                       # and its output names the lock's process
    w.typed("next")
    rc, _, err = stop(w)
    assert rc == 2 and ("supervisor pid %d" % os.getpid()) in err and "kill pid %d" % os.getpid() in err
    w.close()


def sup_out(w, task, pid, start=None):
    """the launch's output file as `site supervise` writes it: its identity line first"""
    open(os.path.join(w.d, task + ".output"), "w").write("supervise pid %d start %s\n=== 12-18 10:00 supervise\n"
                                                         % (pid, start or w.ob.proc_ticks(pid)))


def test_h2_orphan_beside_an_unended_launch_of_another_process_is_told_not_killed():
    """an unended launch of this session whose process is not the lock's (a second launch that found it running, a
    lost notice): the stale lock holder is an orphan, told once with its marker, never killed from here"""
    w = World()
    w.holder()
    w.supervisor(os.getpid(), beat_age=w.ob.SUP_STALE_S + 120)
    w.bash_bg("toolu_sup2", "site supervise --project FA", "bsup2")
    open(os.path.join(w.d, "bsup2.output"), "w").write("supervise pid 999999 start 42\nalready running (pid %d)\n"
                                                        % os.getpid())
    w.typed("hello")
    rc, _, err = stop(w)
    assert rc == 2 and "tell Joaquin: supervisor pid %d was not started by this session" % os.getpid() in err
    assert "kill pid" not in err
    told = w.ob.read_json(os.path.join(w.ob.DIR, "supervisor.FA.orphan_told"))
    assert told == {"pid": os.getpid(), "start": w.ob.proc_ticks(os.getpid())}
    w.typed("later turn")
    assert stop(w)[0] == 0                                                # told once
    w.close()


def test_h2_unreadable_launch_output_or_a_reused_pid_is_not_started_here():
    """the safe direction: no proof that this session's launch is the lock's process means tell, never kill"""
    for case in ("missing", "unreadable", "reused"):
        w = World()
        w.holder()
        w.supervisor(os.getpid(), beat_age=w.ob.SUP_STALE_S + 120)
        w.bash_bg("toolu_s", "site supervise --project FA", "bs")
        of = os.path.join(w.d, "bs.output")
        if case == "unreadable":
            os.mkdir(of)                                                  # open() fails on it, as on a lost file
        elif case == "reused":
            sup_out(w, "bs", os.getpid(), start="1")                      # same pid, an earlier process's start
        w.typed("hello")
        rc, _, err = stop(w)
        assert rc == 2 and "was not started by this session" in err and "kill pid" not in err, case
        w.close()


def test_h2_launch_output_file_read_from_the_harness_launch_text():
    """the running launch's output path comes from the harness's real result text (a trailing period follows it)"""
    w = World()
    of = "/tmp/claude-1000/-home-x/abc/tasks/bq1.output"
    w.add({"type": "assistant", "uuid": w.uid(), "message": {"content": [{"type": "tool_use", "id": "toolu_q",
           "name": "Bash", "input": {"command": "site supervise --project FA", "run_in_background": True}}]}},
          {"type": "user", "uuid": w.uid(), "message": {"content": [{"type": "tool_result", "tool_use_id": "toolu_q",
           "content": "Command running in background with ID: bq1. Output is being written to: %s. You will be "
                      "notified when it completes.\nSession cwd remains /x" % of}]}})
    (l,) = w.ob.background_launches(w.tr, "site supervise")
    assert l["output_file"] == of and not l["ended"]
    w.close()


def test_h2_orphan_hung_supervisor_told_once():
    w = World()
    w.holder()
    w.supervisor(os.getpid(), beat_age=w.ob.SUP_STALE_S + 120)           # alive, stale, no launch here
    w.typed("hello")
    rc, _, err = stop(w)
    assert rc == 2 and "tell Joaquin: supervisor pid %d was not started by this session" % os.getpid() in err
    w.typed("later turn")
    assert stop(w)[0] == 0                                                # told once; later turns pass
    w.close()


def test_h2_no_holder_no_supervisor_one_refusal_naming_both_and_a_question_is_no_fact():
    """a question without the open list is no fact (Joaquin, 2026-12-21: the list goes only when he asks)"""
    w = World()
    w.supervisor(None)
    w.typed("status?")
    w.say("Joaquin, the runs ended.\nShould I rerun at 8k?")
    rc, _, err = stop(w)
    assert rc == 2 and "2 fact(s)" in err and "batch_timer.py" in err and "site supervise" in err
    assert "QUESTION LIST" not in err and "questions" not in err
    assert stop(w)[0] == 0


def _sup_launches(w, n, quick=True, base=None):
    base = base or time.time() - 600
    for i in range(n):
        t0 = base + i * 90
        w.add({"type": "assistant", "uuid": w.uid(), "timestamp": w.ob.iso(t0), "message": {"content": [
            {"type": "tool_use", "id": "toolu_s%d" % i, "name": "Bash",
             "input": {"command": "site supervise --project FA", "run_in_background": True}}]}},
              {"type": "user", "uuid": w.uid(), "message": {"content": [{"type": "tool_result", "tool_use_id":
               "toolu_s%d" % i, "content": "Command running in background with ID: bs%d. Output is being written to: "
               "/x" % i}]}, "toolUseResult": {"backgroundTaskId": "bs%d" % i}},
              {"type": "queue-operation", "operation": "enqueue", "timestamp": w.ob.iso(t0 + (5 if quick else 300)),
               "content": "<task-notification>\n<task-id>bs%d</task-id>\n<tool-use-id>toolu_s%d</tool-use-id>\n"
               "<output-file>/x</output-file>\n<status>completed</status>\n</task-notification>" % (i, i)})


def test_h2_three_quick_exits_broken_check_passes_told_once():
    w = World()
    w.holder()
    w.supervisor(None)
    _sup_launches(w, 3)
    w.typed("hello")
    assert stop(w)[0] == 0 and os.path.exists(w.ob.sup_broken_path())   # broken: no refusal, no loop
    out = w.prompt("next message")
    assert "supervisor cannot start" in out["hookSpecificOutput"]["additionalContext"]
    assert w.prompt("and another") is None                                # told once
    w.close()


def test_h2_slow_exits_or_old_ones_do_not_break():
    w = World()
    w.holder()
    w.supervisor(None)
    _sup_launches(w, 3, quick=False)
    w.typed("hello")
    assert stop(w)[0] == 2 and not os.path.exists(w.ob.sup_broken_path())
    w2 = World()
    w2.holder()
    w2.supervisor(None)
    _sup_launches(w2, 3, base=time.time() - 3600)
    w2.typed("hello")
    assert stop(w2)[0] == 2
    w.close(); w2.close()


def test_h2_broken_file_goes_once_a_supervisor_lived_10_minutes():
    w = World()
    w.holder()
    os.makedirs(w.ob.DIR, exist_ok=True)
    w.ob.write_json(w.ob.sup_broken_path(), {"time": 1, "why": "x", "told": True})
    w.supervisor(1)                                   # pid 1 started at boot: it has lived far longer than 10 minutes
    w.typed("hello")
    stop(w)
    assert not os.path.exists(w.ob.sup_broken_path())
    w.close()


def test_h2_pause_passes_the_supervisor_check():
    w = World()
    w.supervisor(None)
    open(w.env["OUTBOX_PAUSE"], "w").write("hold everything\n")
    w.typed("hello")
    assert stop(w)[0] == 0


def _log(w, text, age_s=60, key="k1"):
    t = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - age_s))
    open(w.env["WORDS_LOG"], "a").write("==== %s | session %s | typed | key %s\n-- answers (last 1500 characters of the "
                                        "message before it):\nx\n-- Joaquin:\n%s\n\n" % (t, S, key, text))


def test_h2_supervisor_off_honoured_only_with_his_words():
    w = World()
    w.holder()
    w.supervisor(None)
    os.makedirs(w.ob.DIR, exist_ok=True)
    w.ob.write_json(w.env["OUTBOX_SUPERVISOR_OFF"], {"key": "kx", "words": "keep the supervisor off until I say so, I am testing"})
    w.typed("hello")
    assert stop(w)[0] == 2                                                # written by hand: not honoured
    os.unlink(w.env["OUTBOX_SUPERVISOR_OFF"])
    words = "Switch the supervisor off for today, I am testing the sites by hand."
    _log(w, words)
    env = dict(os.environ, **w.env)
    cli = lambda *a: subprocess.run([sys.executable, os.path.join(ROOT, "tools", "outbox.py"), "supervisor-off"] + list(a),
                                    capture_output=True, text=True, env=env)
    assert cli("not his words at all, made up by an agent for its own sake").returncode == 2
    assert cli(words).returncode == 0
    w.typed("next")
    assert stop(w)[0] == 0
    assert "off on" in cli().stdout
    assert cli("--lift").returncode == 0 and not os.path.exists(w.env["OUTBOX_SUPERVISOR_OFF"])


def _events(w, rows):
    import sqlite3
    c = sqlite3.connect(w.env["OUTBOX_RUNS_DB"])
    c.execute("CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, project TEXT, "
              "item TEXT, kind TEXT, key TEXT, msg TEXT, acked INTEGER, ack_note TEXT, mute_until INTEGER)")
    c.executemany("INSERT INTO events (ts, project, kind, key, msg, acked) VALUES (1, ?, ?, ?, ?, ?)", rows)
    c.commit()
    c.close()


def test_h2_take_prints_events_opened_since_the_last_take():
    w = World()
    _events(w, [("FA", "ALERT", "disk:ccin2p3", "ccin2p3 disk at 97%", None),
                ("FA", "RUN", "r:FAILED", "a run event", None), ("other", "ALERT", "x", "another project", None)])
    msg = w.ob.take([S], w.tr)
    assert "disk at 97%" in msg and "a run event" not in msg and "another project" not in msg
    _events(w, [(None, "GUARD", "guard:x", "a guard misfired on a commit", None)])
    msg2 = w.ob.take([S], w.tr)
    assert "a guard misfired" in msg2 and "disk at 97%" not in msg2       # project NULL included; once each


# ------------------------------------------------------------------ H4: at once, iterating
SEC_A = "## ft_edge: the edge\n- status: running\n- next steps:\n  - [1] waits on runs\n"


def _study(w, extra=""):
    open(w.env["OUTBOX_STUDIES"], "w").write(SEC_A + extra)
    w.agent_launch("toolu_fa", A, "ft_edge worker", "brief")


def test_h4_at_once_under_pause_is_held():
    w = World()
    _study(w, '- at once: "as soon as you have it" (2026-12-18)\n')
    open(w.env["OUTBOX_PAUSE"], "w").write("hold everything\n")
    assert w.prompt(w.report(A, "result"))["decision"] == "block"


# ------------------------------------------------------------------ H5: the main session's commitments
def test_h5_unrecorded_commitment_is_a_note_never_a_refusal():
    w = World()
    w.holder()
    open(w.env["OUTBOX_STUDIES"], "w").write(SEC_A)
    w.typed("status?")
    w.say("Joaquin, the fine-tunes ended.\nI'll send you the curves of the three seeds once the last one is read.")
    assert w.hook("words_log.py", "stop", {"hook_event_name": "Stop"})[0] == 0
    assert stop(w)[0] == 0                                                # no refusal
    out = w.prompt("ok")
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert "not in a section" not in ctx and "For you, not for Joaquin" in ctx and "send you the curves" in ctx
    assert w.wl.COMMIT_FORMAT in ctx and "agent_redesign" in ctx                  # the line to write, and where
    assert w.prompt("again") is None                                      # popped once
    w.close()


def test_h5_recorded_commitment_gives_no_note():
    w = World()
    line = "I'll send you the curves of the three seeds once the last one is read."
    open(w.env["OUTBOX_STUDIES"], "w").write(SEC_A + '  - [2] send the curves (ready) told Joaquin 2026-12-18: "%s"\n'
                                             % line)
    w.typed("status?")
    w.say("Joaquin, the fine-tunes ended.\n" + line)
    w.hook("words_log.py", "stop", {"hook_event_name": "Stop"})
    assert not os.path.exists(w.env["OUTBOX_NOTICES"]) or "curves" not in open(w.env["OUTBOX_NOTICES"]).read()


def test_h5_note_survives_a_held_report_and_arrives_with_the_typed_message():
    w = World()
    w.holder()
    open(w.env["OUTBOX_STUDIES"], "w").write(SEC_A)
    w.typed("status?")
    w.say("Joaquin, nothing new.\nI will rerun the 8k arm tonight with the fixed seed.")
    w.hook("words_log.py", "stop", {"hook_event_name": "Stop"})
    assert w.prompt(w.report(A, "held one"))["decision"] == "block"       # a held report's prompt does not take it
    ctx = w.prompt("and?")["hookSpecificOutput"]["additionalContext"]
    assert "rerun the 8k arm" in ctx
    w.close()


def test_h5_take_prints_the_open_line_with_its_studys_report():
    w = World()
    _study(w, '  - [2] send the curves (ready) told Joaquin 2026-12-18: "I\'ll send you the curves"\n')
    w.ob.review_checks = lambda *a: ("checks for ft_edge: all OK", [])
    w.ob.add(S, A, w.report(A, "the curves are drawn")[34:-17], "in context")
    msg = w.ob.take([S], w.tr)
    assert "open commitments of ft_edge" in msg and "told Joaquin 2026-12-18" in msg


def test_h5_commitment_note_is_written_once_per_turn():
    w = World()
    open(w.env["OUTBOX_STUDIES"], "w").write(SEC_A)
    w.typed("status?")
    w.say("Joaquin, I'm going to rebuild the cache first.")
    w.hook("words_log.py", "stop", {"hook_event_name": "Stop"})
    w.hook("words_log.py", "stop", {"hook_event_name": "Stop"})
    assert open(w.env["OUTBOX_NOTICES"]).read().count("rebuild the cache") == 1


# ------------------------------------------------------------------ H3: disables need his recent words or a cap
def _incident(w, hooks, *a):
    return subprocess.run([sys.executable, os.path.join(ROOT, "tools", "hook_incident.py"), "--hooks-dir", hooks]
                          + list(a), capture_output=True, text=True, env=dict(os.environ, **w.env,
                          DISPATCH_STATE=os.path.join(hooks, "st.json"), DISPATCH_PROJECTS=os.path.join(hooks, "x.toml")))


def test_h3_disable_needs_minutes_at_most_30_or_his_recent_words():
    import shutil
    w = World()
    hooks = tempfile.mkdtemp(prefix="hooks_")
    shutil.copy(os.path.join(HOOKS, "dispatch.py"), hooks)
    open(os.path.join(hooks, "g.py"), "w").close()
    assert _incident(w, hooks, "g.py", "--why", "x").returncode != 0                 # neither flag
    assert _incident(w, hooks, "g.py", "--why", "x", "--minutes", "120").returncode != 0
    _log(w, "Yes", age_s=3 * 86400, key="kold")
    assert _incident(w, hooks, "g.py", "--why", "x", "--words", "Yes").returncode != 0   # an old "Yes"
    words = "Switch the g guard off, it keeps refusing my figure commits for no reason."
    _log(w, words, age_s=120, key="knew")
    r = _incident(w, hooks, "g.py", "--why", "his request", "--words", words)
    d = json.load(open(os.path.join(hooks, "disabled.json")))
    assert r.returncode == 0 and d["g.py"]["words_key"] == "knew" and d["g.py"]["words"] == words
    assert not d["g.py"].get("expires")
    r = _incident(w, hooks, "--list")
    assert 'his words "Switch the g guard off' in r.stdout
    _incident(w, hooks, "--resolve", "g.py")
    r = _incident(w, hooks, "g.py", "--why", "loop", "--minutes", "20")
    d = json.load(open(os.path.join(hooks, "disabled.json")))
    assert r.returncode == 0 and d["g.py@main"]["expires"]
    _log(w, "Yes", age_s=60, key="kyes")                                  # the newest entry, a minute old
    _incident(w, hooks, "--resolve", "g.py")
    assert _incident(w, hooks, "g.py", "--why", "x", "--words", "Yes").returncode == 0


def test_h2_take_skips_events_written_acked_by_work_events_off():
    """repo-reviewer 2026-12-18: H1 writes non-allow-listed events already acked; take must not print them"""
    w = World()
    _events(w, [("FA", "ALERT", "a", "first", None)])
    w.ob.take([S], w.tr)
    import sqlite3
    c = sqlite3.connect(w.env["OUTBOX_RUNS_DB"])
    c.execute("INSERT INTO events (ts, project, kind, key, msg, acked, ack_note) VALUES (1, 'FA', 'ALERT', 'r', "
              "'a per-run alert', 1, 'work_events off (design H1): routine')")
    c.commit(); c.close()
    _events(w, [("FA", "ALERT", "site-down:ccin2p3", "ccin2p3 down", None)])
    msg = w.ob.take([S], w.tr)
    assert "ccin2p3 down" in msg and "a per-run alert" not in msg


def test_h2_second_stop_of_a_turn_spends_no_told_once_marker():
    """repo-reviewer 2026-12-18: the marker is read before the facts are judged"""
    w = World()
    w.supervisor(None)
    w.typed("hello")
    assert stop(w)[0] == 2                                    # no holder, no supervisor: refused once
    w.supervisor(os.getpid(), beat_age=w.ob.SUP_STALE_S + 120)  # an orphan goes stale before the second Stop
    assert stop(w)[0] == 0 and not os.path.exists(os.path.join(w.ob.DIR, "supervisor.FA.orphan_told"))
    w.typed("next turn")
    rc, _, err = stop(w)
    assert rc == 2 and "tell Joaquin: supervisor pid" in err


def test_h5_commit_format_is_the_rules_text():
    """the format the note asks for is the one CLAUDE.md's rule states (one text, two places: checked here)"""
    sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
    import words_log
    assert words_log.COMMIT_FORMAT in " ".join(open(os.path.join(ROOT, "CLAUDE.md")).read().split())


S21 = {"f09b9ff9": (1797922964, 1797927415), "e96fc1bc": (1797922968, 1797927444), "7e96e80d": (1797922972, 1797927454),
       "707be480": (1797922977, 1797925826), "972641b7": (1797922979, 1797927468), "f2e8449b": (1797922983, 1797927477),
       "3eacff7c": (1797922987, 1797927484), "eba63590": (1797922992, 1797927489), "d4597293": (1797922996, 1797929000),
       "2b3c90b0": (1797923000, 1797929027), "5a2fed83": (1797923004, 1797929038), "3490a629": (1797923007, 1797929049),
       "f298a73f": (1797923011, 1797929058), "d38a7a0d": (1797923015, 1797929066), "860e6b4c": (1797923019, 1797929072)}
LIVE21 = "PASS (launch path;"
SHA21 = "PASS at 81bbccafc (analysis/ft_edge/step21_design.txt) (launch path;"


def _s21(w, lines):
    """the real step-21 registry rows (submitted/finished copied from the registry) and a section of `lines`"""
    import sqlite3
    c = sqlite3.connect(w.env["OUTBOX_RUNS_DB"])
    c.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT, submitted REAL, finished REAL)")
    c.executemany("INSERT OR IGNORE INTO runs VALUES (?, ?, ?)", [("FA-ccin2p3-" + k, a, b) for k, (a, b) in S21.items()])
    c.commit()
    c.close()
    w.ob.GIT = ROOT
    return "## ft_edge: e\n- folder: analysis/ft_edge/\n- checks: " + "\n".join(lines) + "\n", ["FA-ccin2p3-" + k for k in S21]


def _fixture_lines():
    return open(os.path.join(ROOT, "tests", "fixtures", "ft_edge_design_lines.txt")).read().splitlines()


def test_prereg_marks_replay_ft_edge_step21():
    w = World()
    live = _fixture_lines()
    assert sum(LIVE21 in l for l in live) == 1
    sha_lines = [l.replace(LIVE21, SHA21) for l in live]
    assert not {"8d9c03616", "e796d643e", "aa16e17e6", "f02313458", "207e5408a", "482e63b77", "87a6727f2"} & {
        sh for _, sh, _ in w.ob._design_records("\n".join(sha_lines)) if sh}      # no reviewer's sha is a review's
    # a step-22-style line with a sha authored after step 21's submission (07:02:44Z) is not chosen
    sec, runs = _s21(w, sha_lines + ["design reviewed 2026-12-22: PASS at 56e81b6b0 (analysis/ft_edge/step22_design.txt)"])
    m1, m2 = w.ob.design_marks(sec, "ft_edge", runs)
    assert "review at 81bbccafc" in m1 and "56e81b6b0" not in m1
    sec, runs = _s21(w, sha_lines)
    m1, m2 = w.ob.design_marks(sec, "ft_edge", runs)
    assert "design reviewed: OK" in m1 and "8652c55ad" in m1 and "review at 81bbccafc" in m1   # step 21's review, not 22's
    assert "date only" not in m1
    assert "81bbccafc" not in m1.split("design changed after its review:")[1].replace("(review at 81bbccafc)", "").replace("re-review FIX at 81bbccafc", "")
    assert "c3121d2c5" not in m1.split("design changed after its review:")[1]
    assert "41578addd" in m2 and "80dc94696" in m2 and "s21_read.py" in m2
    # an old-form line without a sha reads date only, never MISSING; mark 2 still lists the reader's commit
    sec, runs = _s21(w, live)
    m1, m2 = w.ob.design_marks(sec, "ft_edge", runs)
    assert "date only (no sha)" in m1 and "design changed after" not in m1          # not step 20's sha
    assert "analysis/ft_edge/step21_design.txt" in m2 and "step16_design" not in m2 and "step22_design" not in m2
    sec, runs = _s21(w, [re.sub(r"PASS \(?at ", "PASS (", l) for l in live])
    m1, m2 = w.ob.design_marks(sec, "ft_edge", runs)
    assert "MISSING for" not in m1 and "date only (no sha)" in m1
    assert "80dc94696" in m2
    # a sha git cannot resolve is said so
    sec, runs = _s21(w, ["design reviewed 2026-12-22: PASS at deadbee1 (analysis/ft_edge/step21_design.txt)"])
    assert "sha deadbee1 not found" in w.ob.design_marks(sec, "ft_edge", runs)[0]
    # an acknowledgement drops a sha from mark 2, and a range by author date drops its span
    sec, runs = _s21(w, sha_lines + ["outcome rule after the read: 41578addd (design file note)"])
    m1, m2 = w.ob.design_marks(sec, "ft_edge", runs)
    assert "41578addd" not in m2 and "80dc94696" in m2
    sec, runs = _s21(w, sha_lines + ["not an outcome rule: 80dc94696..41578addd"])
    assert "80dc94696" not in w.ob.design_marks(sec, "ft_edge", runs)[1]
    # unreadable registry or git: a note, not a failure
    w.ob.RUNS_DB = os.path.join(w.d, "nope.db")
    assert "unreadable" in w.ob.design_marks(sec, "ft_edge", runs)[0]
    w.ob.RUNS_DB = w.env["OUTBOX_RUNS_DB"]
    w.ob.GIT = os.path.join(w.d, "not_a_repo")
    assert "unreadable" in w.ob.design_marks(sec, "ft_edge", runs)[0]


def test_prereg_marks_rebased_copy_is_placed_by_author_date():
    w = World()
    g = os.path.join(w.d, "repo")
    os.makedirs(g + "/analysis/x")
    env = lambda a, c: dict(os.environ, GIT_AUTHOR_DATE=a, GIT_COMMITTER_DATE=c, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t",
                            GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    git = lambda *a, e=None: subprocess.run(["git", "-C", g] + list(a), capture_output=True, text=True, check=True, env=e).stdout.strip()
    git("init", "-q")

    def commit(n, a, c):
        open(g + "/analysis/x/step1_design.txt", "a").write("#\n")
        git("add", "-A")
        git("commit", "-q", "--no-verify", "-m", n, e=env(a, c))
        return git("rev-parse", "--short", "HEAD")
    rev = commit("review", "2026-12-20T10:00:00+00:00", "2026-12-20T10:00:00+00:00")
    # rebased later (committer date after submission) but authored before the review: not after it
    commit("old_rebased", "2026-12-20T09:00:00+00:00", "2026-12-22T10:00:00+00:00")
    # authored between review and submission, committed after it: listed by author date
    commit("between_rebased", "2026-12-20T12:00:00+00:00", "2026-12-23T10:00:00+00:00")
    commit("after_submission", "2026-12-21T12:00:00+00:00", "2026-12-21T12:00:00+00:00")
    import sqlite3
    c = sqlite3.connect(w.env["OUTBOX_RUNS_DB"])
    c.execute("CREATE TABLE runs (id TEXT, submitted REAL, finished REAL)")
    c.execute("INSERT INTO runs VALUES ('FA-ccin2p3-0000aaaa', ?, ?)", (_ts("2026-12-21 06:00"), _ts("2026-12-21 08:00")))
    c.commit()
    c.close()
    w.ob.GIT = g
    sec = "## x: e\n- folder: analysis/x\n- checks: design reviewed 2026-12-20: PASS at %s (analysis/x/step1_design.txt)\n" % rev
    m1, m2 = w.ob.design_marks(sec, "x", ["FA-ccin2p3-0000aaaa"])
    assert "between_rebased" in m1 and "old_rebased" not in m1 and "after_submission" not in m1
    assert "after_submission" in m2 and "between_rebased" not in m2


def test_code_reviewed_counts_only_reviewed_paths():
    w = World()
    w.ob.GIT = ROOT
    assert w.ob.study_commits("ft_edge", "9f48e2783") is not None
    assert not {"fac2f526c", "2b38c56c6"} & {c[:9] for c in w.ob.study_commits("ft_edge", "9f48e2783")}   # STUDIES.md only
    assert w.ob._reviewed_code("fac2f526c") is False and w.ob._reviewed_code("2b38c56c6") is False
    assert w.ob._reviewed_code("80dc94696") is True                                     # adds s21_read.py


# ------------------------------------------------------------------ step 60: every report batched, a finding once checked
def _sec(w, checks="", extra="", study="ft_edge"):
    """the study's section, committed in the repo the checks are read from (the words-check's time is its commit's)"""
    p = os.path.join(w.ob.GIT, "STUDIES.md")
    text = "## %s: e\n- status: running\n%s- checks: %s\n" % (study, extra, checks)
    open(p, "w").write(text)
    open(w.env["OUTBOX_STUDIES"], "w").write(text)
    return p


def _commit(w, path, t, subj="ft_edge: x"):
    """commit `path` at epoch t"""
    full = os.path.join(w.ob.GIT, path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    if path != "STUDIES.md":
        open(full, "a").write("%r\n" % t)
    env = dict(os.environ, GIT_AUTHOR_DATE="@%d +0000" % t, GIT_COMMITTER_DATE="@%d +0000" % t)
    run = lambda *a: subprocess.run(["git", "-C", w.ob.GIT, "-c", "user.name=t", "-c", "user.email=t@t"] + list(a),
                                    capture_output=True, text=True, check=True, env=env).stdout
    run("add", path)
    run("commit", "-q", "--no-verify", "-m", subj)
    return run("rev-parse", "--short", "HEAD").strip()


def _checked(w, now):
    """a repo with the study's code reviewed; returns (the reviewed sha, a report function)"""
    w.ob.GIT = os.path.join(w.d, "repo")
    os.environ["OUTBOX_GIT"] = w.env["OUTBOX_GIT"] = w.ob.GIT
    subprocess.run(["git", "init", "-q", w.ob.GIT], check=True)
    c = _commit(w, "analysis/ft_edge/a.py", now - 7200)
    _sec(w, "code reviewed %s" % c)
    _commit(w, "STUDIES.md", now - 7000)
    w.agent_launch("toolu_fa", A, "ft_edge: worker", "brief")

    def rep(text, t, agent=A, hb=True, state="held", study="ft_edge"):
        return w.ob.add(S, agent, w.report(agent, text)[34:-17] if hb else text, state, t=t, study=study)
    return c, rep


def _states(w):
    return {e["id"]: e["state"] for e in w.entries()}


def test_60_brief_and_section_quoting_him_do_not_skip_the_batch():
    """2026-12-23 21:26: three briefs and sections quoted the message he had just typed; every report went through"""
    w = World()
    his = "Fig 9. It's not clear at all what's going on here, and fig 10, what are you talking about?"
    w.typed(his, ts=now_ts())
    open(w.env["OUTBOX_STUDIES"], "w").write(SEC_A + '- his words:\n  - "%s"\n' % his)
    assert w.hook("outbox_hook.py", "live", {"tool_name": "Agent", "tool_input": {"prompt": his}})[:2] == (0, "")
    w.agent_launch("toolu_fa", A, "ft_edge: redraw fig 9", his)
    w.holder()
    assert w.prompt(w.report(A, "redrawn"))["decision"] == "block"
    settings = open(os.path.join(ROOT, ".claude", "settings.json")).read()
    assert "outbox_hook.py\\\" live" not in settings and "outbox_hook.py live" not in settings
    w.close()


def _once(w, now, words, marks="words-check 2026-12-23 (a5a9f5bec7f5cb5b4) on step [5]"):
    _sec(w, "code reviewed %s; %s" % (w.sha, marks), '- at once: "%s" (2026-12-23)\n' % words)
    _commit(w, "STUDIES.md", now)


def _ctx(out):
    return (out or {}).get("hookSpecificOutput", {}).get("additionalContext", "")


def test_60_an_at_once_line_lets_one_checked_report_through():
    w = World()
    now = int(time.time())
    w.sha, rep = _checked(w, now)
    w.holder()
    _once(w, now - 60, "I need the figure quickly", "none")
    assert w.prompt(w.report(A, "submitted 12 runs"))["decision"] == "block"    # not the result: held, line kept (H4)
    _once(w, int(time.time()) + 1, "I need the figure quickly")                              # its words-check is in
    ctx = _ctx(w.prompt(w.report(A, "the figure")))
    assert "used up" in ctx and "MISSING" not in ctx and "Earlier reports of ft_edge are held" in ctx
    assert w.prompt(w.report(A, "a correction"))["decision"] == "block"         # the line still stands: used up
    _once(w, int(time.time()) + 1, "Now with a log axis, quickly", "words-check 2026-12-23 (a5a9f5bec7f5cb5b4) on step [5]; "
          "words-check 2026-12-23 (b5a9f5bec7f5cb5b4) on version 2")            # he iterates: his next words
    assert "used up" in _ctx(w.prompt("<agent-message from=\"%s\">\nversion 2\n</agent-message>" % A))
    w.close()


def test_60_pause_holds_an_at_once_report_and_keeps_its_line():
    w = World()
    now = int(time.time())
    w.sha, rep = _checked(w, now)
    _once(w, now - 60, "I need the figure quickly")
    open(w.env["OUTBOX_PAUSE"], "w").write("hold everything\n")
    assert w.prompt(w.report(A, "the figure"))["decision"] == "block"
    assert w.ob.at_once(S, "ft_edge")


def test_60_report_without_a_holder_goes_through_with_what_it_misses():
    w = World()
    _study(w)
    ctx = w.prompt(w.report(A, "MSE is 0.31"))["hookSpecificOutput"]["additionalContext"]
    assert "not for Joaquin yet" in ctx and "used up" not in ctx and w.entries()[0]["state"] == "in context"
    assert w.prompt(w.report(A, "acked", routine=True)) is None


def test_60_his_message_leaves_held_reports_to_take():
    w = World()
    w.holder()
    w.prompt(w.report(A, "MSE is 0.31"))
    ctx = w.prompt("What is the status of ft_edge?")["hookSpecificOutput"]["additionalContext"]
    assert "1 agent report(s) are held" in ctx and "outbox.py take" in ctx and "0.31" not in ctx
    assert w.entries()[0]["state"] == "held"
    assert "Restart the holder" not in w.ob.take([S], w.tr)                    # it still runs
    w.close()


def test_60_open_review_withholds_until_it_closes_and_no_number_is_printed():
    w = World()
    now = int(time.time()) - 3000
    c, rep = _checked(w, now)
    op = "- checks open:\n  - open review: words-check a5a9f5bec7f5cb5b4 on the figure (list not back yet)\n"
    _sec(w, "code reviewed %s; words-check 2026-12-23 on step [5]" % c, op)
    _commit(w, "STUDIES.md", now - 60)
    a = rep("the level MSE is 0.31", now)
    msg = w.ob.take([S], w.tr)
    assert "nothing for Joaquin" in msg.splitlines()[0] and "0.31" not in msg and "level MSE" not in msg
    assert "[%s]; handed back at" % a in msg and "open review: words-check a5a9" in msg and "code reviewed" not in msg
    assert _states(w)[a] == "withheld"
    assert a not in w.ob.take([S], w.tr)                                       # nothing new of the study: not repeated
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "outbox.py"), "show", a, "--transcript", w.tr],
                       capture_output=True, text=True, env=dict(os.environ, **w.env))
    assert "NOT CHECKED: open review: words-check" in r.stdout and "0.31" in r.stdout      # he asks for it directly
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "outbox.py"), "unsent", "--session", S],
                       capture_output=True, text=True, env=dict(os.environ, **w.env))
    assert "0.31" not in r.stdout
    _sec(w, "code reviewed %s; words-check 2026-12-23 on step [5]" % c)         # the review closes
    b = rep("every review is closed", now + 300, hb=False)
    msg = w.ob.take([S], w.tr)
    assert msg.startswith("OUTBOX: 1 report(s) for Joaquin") and "every review is closed" in msg     # goes with its hand-back
    assert "not checked when they came" in msg and a in msg and set(_states(w).values()) == {"sent"} and b in _states(w)


def test_60_design_review_of_later_runs_does_not_withhold():
    w = World()
    now = int(time.time()) - 3000
    c, rep = _checked(w, now)
    _sec(w, "code reviewed %s; words-check 2026-12-23 on step [5]" % c,
         "- next:\n    - open review: design-reviewer adcd65c0e3d0b37a1 step32_design.txt FIX\n")
    _commit(w, "STUDIES.md", now - 60)
    rep("finished", now)
    assert w.ob.take([S], w.tr).startswith("OUTBOX: 1 report(s)")


def test_60_code_counts_up_to_the_report_and_a_fix_verdict_withholds():
    w = World()
    now = int(time.time()) - 3000
    c, rep = _checked(w, now)
    _sec(w, "code reviewed %s; words-check 2026-12-23 on step [5]" % c)
    _commit(w, "STUDIES.md", now - 60)
    rep("finished", now)
    later = _commit(w, "analysis/ft_edge/next_step.py", now + 60)
    assert w.ob.take([S], w.tr).startswith("OUTBOX: 1 report(s)")               # the next step's code does not count
    rep("a second result, 0.31", now + 120, hb=False)
    msg = w.ob.take([S], w.tr)                                                 # named, for the main session to judge
    assert "nothing for Joaquin" in msg and "0.31" not in msg and "Only its code review is behind" in msg
    assert '1 commit(s) of the study since %s: %s "ft_edge: x"' % (c, later) in msg


def test_60_a_words_check_covers_one_hand_back():
    """2026-12-23 22:12: an unreviewed first look came 4 minutes after a checked report and shared its words-check"""
    w = World()
    now = int(time.time()) - 3000
    c, rep = _checked(w, now)
    one = "code reviewed %s; words-check 2026-12-23 on step [9]" % c
    _sec(w, one)
    _commit(w, "STUDIES.md", now - 60)
    rep("step 9 is done", now)
    b = rep("a first look at ZZZ, 4.77", now + 240)
    msg = w.ob.take([S], w.tr)
    assert msg.startswith("OUTBOX: 1 report(s)") and "step 9 is done" in msg and "4.77" not in msg
    assert "later report [%s] is not checked and may correct the above" % b in msg and "words-check: MISSING" in msg
    _sec(w, one + "; words-check 2026-12-23 on step [11]")                      # its own check
    _commit(w, "STUDIES.md", now + 600)
    rep("step 11 is done", now + 700)
    msg = w.ob.take([S], w.tr)
    assert msg.startswith("OUTBOX: 1 report(s)") and "not checked when they came" in msg and b in msg


def test_60_two_studies_are_judged_apart_and_a_helper_is_one_line():
    w = World()
    now = int(time.time()) - 3000
    c, rep = _checked(w, now)
    p = _sec(w, "code reviewed %s; words-check 2026-12-23 on step [5]" % c)
    more = "\n## loop_r: R\n- status: running\n- checks: none\n"
    open(p, "a").write(more)
    open(w.env["OUTBOX_STUDIES"], "a").write(more)
    _commit(w, "STUDIES.md", now - 60)
    rep("ft_edge finished", now)
    rep("loop_r reads 7.7", now + 5, agent=B, study="loop_r")
    rep("PASS at abc1234\nsecond line", now + 6, agent="a1111111111111111", study=None)
    msg = w.ob.take([S], w.tr)
    assert msg.startswith("OUTBOX: 1 report(s)") and "ft_edge finished" in msg and "7.7" not in msg
    assert "  loop_r: [" in msg and "PASS at abc1234" in msg and "second line" not in msg and "launched for no study" in msg


def test_60_unreadable_checks_withhold():
    w = World()
    now = int(time.time()) - 3000
    c, rep = _checked(w, now)
    _sec(w, "code reviewed %s; words-check 2026-12-23 on step [5]" % c)
    _commit(w, "STUDIES.md", now - 60)
    w.ob.GIT = os.path.join(w.d, "gone")
    rep("the MSE is 0.31", now)
    msg = w.ob.take([S], w.tr)
    assert "nothing for Joaquin" in msg and "0.31" not in msg and _states(w).popitem()[1] == "withheld"


def test_60_take_all_after_a_restart_judges_by_the_stored_study():
    w = World()
    now = int(time.time()) - 3000
    c, rep = _checked(w, now)
    rep("the MSE is 0.31", now)
    new = os.path.join(w.d, "new.jsonl")                                       # the new session's transcript: no launch in it
    open(new, "w").close()
    msg = w.ob.take(["sess-new", S], new)
    assert "0.31" not in msg and "  ft_edge: [" in msg


def test_60_replay_2026_12_23_evening():
    """the evening's 12 reports (study, time, hand-back or message, what the sections and commits held then): ten went
    straight through and became 12 messages. Now none goes through; four takes, two with something for him."""
    w = World()
    t0 = int(time.time()) - 7200
    at = lambda hms: t0 + sum(int(x) * k for x, k in zip(hms.split(":"), (3600, 60, 1))) - 21 * 3600 - 33 * 60
    w.ob.GIT = os.path.join(w.d, "repo")
    subprocess.run(["git", "init", "-q", w.ob.GIT], check=True)
    code = {s: _commit(w, "analysis/%s/a.py" % s, t0 - 9000, s + ": reader") for s in
            ("fg_preproc", "loop_transfer_uudd", "kit_twoloop_data")}
    state = {s: ["code reviewed %s; words-check 2026-12-23 earlier step" % code[s], ""] for s in code}

    def section(t, s=None, checks=None, op=""):
        if s:
            state[s] = [checks or state[s][0], op]
        text = "\n".join("## %s: x\n- status: running\n%s- checks: %s\n" % (k, v[1], v[0]) for k, v in state.items())
        for p in (os.path.join(w.ob.GIT, "STUDIES.md"), w.env["OUTBOX_STUDIES"]):
            open(p, "w").write(text)
        _commit(w, "STUDIES.md", t, "x: section")
    section(t0 - 100000)
    op = "  - open review: %s\n"
    fg, lt, kt = "fg_preproc", "loop_transfer_uudd", "kit_twoloop_data"
    ag = {k: c * 17 for k, c in zip("abcd", "1234")}
    ag = {k: "a" + v[1:] for k, v in ag.items()}

    def rep(name, hms, agent, study, hb=True):
        body = w.report(ag[agent], name)[34:-17] if hb else name
        w.ob.add(S, ag[agent], body, "held", t=at(hms), study=study)
    first = lambda: w.ob.take([S], w.tr)
    section(at("21:33:20"), fg, op=op % "words-check a5a9 (list not back yet)" + op % "notes-editor ad5a")
    rep("R2133", "21:33:27", "a", fg); rep("R2135", "21:35:57", "a", fg, False); rep("R2136", "21:36:47", "a", fg, False)
    section(at("21:36:40"), fg, state[fg][0] + "; words-check 2026-12-23 on step [5]")
    m = first()                                                                # 21:43
    assert m.startswith("OUTBOX: 3 report(s)") and all(x in m for x in ("R2133", "R2135", "R2136"))
    c8 = _commit(w, "analysis/fg_preproc/b.py", at("21:50:00"), "fg_preproc: rows")
    section(at("21:50:30"), fg, op=op % "repo-reviewer, not started")
    _commit(w, "analysis/loop_transfer_uudd/why.py", at("21:54:00"), "loop_transfer_uudd: why")
    rep("R2151", "21:51:10", "a", fg, False); rep("R2152", "21:51:56", "a", fg); rep("R2155", "21:55:30", "b", lt)
    rep("R2156", "21:56:41", "c", kt); rep("R2159", "21:59:34", "b", lt, False)
    m = first()                                                                # 22:01
    assert "nothing for Joaquin" in m and not any(x in m for x in ("R2151", "R2152", "R2155", "R2156", "R2159"))
    assert all("  %s: [" % s in m for s in (fg, lt, kt)) and m.count("handed back at") == 3
    section(at("22:07:00"), fg, state[fg][0].replace(code[fg], c8) + "; words-check 2026-12-23 on step [9]")
    rep("R2208", "22:08:17", "d", fg); rep("R2212", "22:12:01", "d", fg)
    m = first()                                                                # 22:18
    assert "R2208" in m and "R2212" not in m and "is not checked and may correct the above" in m
    rep("R2218", "22:18:37", "b", lt)
    m = first()                                                                # 22:28
    assert "nothing for Joaquin" in m and "R2218" not in m
    assert sorted(_states(w).values()).count("sent") == 6


def test_60_a_step_quoting_a_words_check_is_no_words_check():
    w = World()
    now = int(time.time()) - 3000
    c, rep = _checked(w, now)
    _sec(w, "code reviewed %s" % c, "- next:\n  - [7] From step [5]'s words-check 2026-12-23: two more figures (ready)\n")
    _commit(w, "STUDIES.md", now - 60)
    rep("finished", now)
    assert "words-check: MISSING" in w.ob.take([S], w.tr)


def test_60_a_reviewer_whose_worker_ended_does_not_wake_the_session():
    w = World()
    p = w.holder()
    meta = w.ob.subagent_transcript(w.tr, B)[:-6] + ".meta.json"
    os.makedirs(os.path.dirname(meta), exist_ok=True)
    open(meta, "w").write('{"agentType":"repo-reviewer","spawnDepth":2}')
    assert w.prompt(w.report(B, "PASS at abc1234"))["decision"] == "block"
    es = w.entries()
    es[0]["time"] -= w.ob.WINDOW_S + 5
    w.ob.save(S, es)
    time.sleep(0.8)
    assert p.poll() is None
    open(meta, "w").write('{"agentType":"mechanical-worker","spawnDepth":1}')     # the main session's own: it wakes
    assert "HOLDER: window" in p.communicate(timeout=10)[0]


def test_60_a_typed_message_runs_no_check():
    w = World()
    w.ob.GIT = os.path.join(w.d, "gone")
    _study(w)
    w.holder()
    for i in range(12):
        w.prompt(w.report(A, "result %d" % i))
    t = time.time()
    assert "12 agent report(s) are held" in _ctx(w.prompt("and fig 10?"))
    assert time.time() - t < 3 and {e["state"] for e in w.entries()} == {"held"}
    w.close()


def _reviewer(w, agent, parent, desc, kind="repo-reviewer", **meta):
    f = w.ob.subagent_transcript(w.tr, agent)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    open(f, "w").write("{}\n")
    json.dump(dict({"agentType": kind, "description": desc, "parentAgentId": parent, "spawnDepth": 2}, **meta),
              open(f[:-6] + ".meta.json", "w"))
    return f


def test_60_a_running_reviewer_withholds_without_the_open_review_line():
    w = World()
    now = int(time.time())
    c, rep = _checked(w, now)
    _sec(w, "code reviewed %s; words-check 2026-12-23 (a5a9f5bec7f5cb5b4) on step [5]" % c)
    _commit(w, "STUDIES.md", now - 60)
    i = rep("MSE is 0.31", now)
    e = w.entries()[0]
    miss = lambda: w.ob.review_checks(S, e, "ft_edge", w.tr)[1]
    f = _reviewer(w, B, A, "the figure's code")
    assert w.ob.blocking(miss()) and "still running: repo-reviewer %s" % B in miss()[0]
    _reviewer(w, B, A, "ft_edge cold read of fig 9", "general-purpose")
    assert miss()
    _reviewer(w, B, A, "ft_edge: design of step 9", "design-reviewer")     # of runs not made yet
    assert not miss()
    _reviewer(w, B, "a" + "1" * 16, "ft_edge: code review")                # another worker's, which is at work itself
    assert not miss()
    _reviewer(w, "a" + "1" * 16, None, "ft_edge: worker", "study-worker", finished=True)     # ... and has ended
    assert miss()
    _reviewer(w, B, A, "the figure's code")
    os.utime(f, (now - 3600, now - 3600))                                  # dead
    assert not miss()
    _reviewer(w, B, A, "the figure's code")
    out = w.ob.take([S], w.tr)
    assert "still running" in out and "0.31" not in out and _states(w)[i] == "withheld"


def test_60_a_report_in_mid_turn_is_judged_at_the_next_tool_call():
    w = World()
    _study(w)
    post = lambda **k: w.hook("context_note.py", "", dict({"tool_name": "Bash"}, **k))
    assert post()[:2] == (0, "")
    w.queued(w.report(A, "MSE is 0.31"), kind="peer", ts=now_ts())
    assert post(agent_id=B)[:2] == (0, "") and not w.entries()             # a worker's own tool call
    ctx = _ctx(json.loads(post()[1]))
    assert "not for Joaquin yet" in ctx and w.entries()[0]["state"] == "in context"
    assert post()[:2] == (0, "")                                            # said once


def test_63_an_open_item_of_a_words_check_has_a_step():
    """loop_r 2026-12-20: the list said that U was incomplete, and no step followed. The real list, cut to its first lines."""
    w = World()
    now = int(time.time()) - 3000
    c, rep = _checked(w, now)
    wc = "a6dce5215d355a3a2"
    text = open(os.path.join(ROOT, "tests", "fixtures", "words_check_2026-12-20.txt")).read()
    f = w.ob.subagent_transcript(w.tr, wc)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    says = lambda t: json.dumps({"type": "assistant", "message": {"content": [t]}}) + "\n"
    open(f, "w").write(says({"type": "tool_use", "name": "SubagentHandback", "input": {"message": text}})
                       + says({"type": "text", "text": "Sent."}))
    assert list(w.ob.open_items(w.tr, wc)) == ["1", "4", "7", "9", "10", "11", "13"]
    steps = "- next:\n  - [28] older work (done abc1234)\n  - [31] two loops, thresholds (ready)\n  - [32] on or off (waits on Joaquin: add it?)\n"

    def missing(end, agent=wc, extra=steps):
        _sec(w, "code reviewed %s; words-check 2026-12-20 on [27] (%s)%s" % (c, agent, end), extra)
        w.n = getattr(w, "n", 0) + 1
        rep("finding %d" % w.n, now + 10 * w.n)
        line, miss = w.ob.review_checks(S, w.entries()[-1], "ft_edge", w.tr)
        return line, [x for x in miss if "words-check" in x]
    assert "1, 4, 7, 9, 10, 11, 13" in missing(", open [28]")[1][0] == missing(", nothing open")[1][0]
    line, miss = missing(", open [31] (1 7 9 10 11 13) [32] (4)")
    assert miss == [] and 'item 4 is a question to him, step [32]: "Why wouldn' in line
    assert "item(s) 4" in missing(", open [31] (1 7 9 10 11 13) [77] (4)")[1][0]            # no such step
    line, miss = missing(", open [31] (1 7 9 10 11 13) [28] (4)")
    assert miss == [] and "item 4 is closed, step [28]" in line
    assert missing("")[1] == []                                                              # the older form
    line, miss = missing(", nothing open", "a" + "0" * 16)
    assert miss == [] and "its list was not found" in line
    whole = ", open [31] (1 4 7 9 10 11 13)"
    missing(whole)
    _commit(w, "STUDIES.md", now - 60)
    _sec(w, "words-check 2026-12-20 on [27] (%s)%s" % (wc, whole))              # [31] was sent and removed since
    sec = w.ob.section("ft_edge")
    nothing = sec.replace(whole, ", nothing open")                              # judged at an earlier hand-back
    assert w.ob.unplaced("ft_edge", sec, "", w.tr) == ([], []) == w.ob.unplaced("ft_edge", nothing, nothing, w.tr)
    # a step of another study is none of this one's
    p = os.path.join(w.ob.GIT, "STUDIES.md")
    open(p, "a").write("\n## other: o\n- next:\n  - [9] x (ready)\n")
    nine = sec.replace("[31] (", "[9] (")
    open(p, "a").write(nine.split("- checks: ")[1])
    _commit(w, "STUDIES.md", now)
    assert "MISSING" in w.ob.unplaced("ft_edge", nine, "", w.tr)[0][0]
    # two records on one line: the older form does not take the next one's ending; a comma between the steps
    two = "words-check 2026-12-23 on x (%s) list sent, words-check 2026-12-23 on y (%s), nothing open" % (wc, "a" + "0" * 16)
    held, read = w.ob.unplaced("ft_edge", two, "", w.tr)
    assert held == [] and len(read) == 1 and "a" + "0" * 16 in read[0]
    assert w.ob.RECORD.search("words-check 2026-12-23 on x (%s), open [31] (1, 4), [32] (7)" % wc).group(2) == " [31] (1, 4), [32] (7)"
    # his own capitals never hold; an odd record is a list not found
    open(f, "w").write(says({"type": "text", "text": '1. "WHY IS THE FIGURE MISSING"\n   PARTLY: x\n'}))
    line, miss = missing(", open [28] (1)")
    assert miss == [] and "FIGURE MISSING" in line
    for odd in ("[1]", '{"type": "assistant", "message": "x"}', '{"type": "assistant", "message": {"content": ["x"]}}',
                '{"type": "assistant", "message": {"content": [{"name": "SubagentHandback", "input": {"message": 3}}]}}'):
        open(f, "w").write(odd + "\n")
        assert w.ob.open_items(w.tr, wc) is None
    w.close()


def test_60_a_routine_report_that_closes_the_checks_brings_the_withheld_finding_back():
    """2026-12-23 ff691d843e: "ROUTINE: ... the review I listed as open has passed"; the finding stayed withheld for good"""
    w = World()
    now = int(time.time()) - 3000
    c, rep = _checked(w, now)
    marks = "code reviewed %s; words-check 2026-12-23 on step [5]" % c
    op = "- checks open:\n  - open review: words-check a5a9f5bec7f5cb5b4 on the figure\n"
    _sec(w, marks, op)
    _commit(w, "STUDIES.md", now - 60)
    a = rep("the level MSE is 0.31", now)
    w.ob.take([S], w.tr)
    rep("ROUTINE: still waiting", now + 100, hb=False)
    r = [e for e in w.entries() if e["routine"]][0]
    assert not w.ob.closes_withheld(S, r, "ft_edge", w.tr) and w.bt.oldest_held(S, w.tr) is None
    assert "nothing for Joaquin" in w.ob.take([S], w.tr) and _states(w)[a] == "withheld"
    _sec(w, marks)
    rep("ROUTINE: the review I listed as open has passed", now + 200, hb=False)
    assert w.bt.oldest_held(S, w.tr) == now + 200                               # the holder wakes for it
    msg = w.ob.take([S], w.tr)
    assert msg.startswith("OUTBOX: 1 report(s)") and a in msg and set(_states(w).values()) == {"sent"}


def test_60_a_routine_close_with_its_code_line_behind_names_the_withheld_finding():
    for restarted in (False, True):
        w = World()
        now = int(time.time()) - 3000
        c, rep = _checked(w, now)
        marks = "code reviewed %s; words-check 2026-12-23 on step [5]" % c
        _sec(w, marks, "- checks open:\n  - open review: words-check a5a9f5bec7f5cb5b4 on the figure\n")
        _commit(w, "STUDIES.md", now - 60)
        a = rep("the level MSE is 0.31", now)
        w.ob.take([S], w.tr)
        _sec(w, marks)
        _commit(w, "analysis/ft_edge/next_step.py", now + 100)
        new = "sess-new" if restarted else S
        b = w.ob.add(new, A, "ROUTINE: the open review has passed", "held", t=now + 200, study="ft_edge")
        assert restarted or w.bt.oldest_held(S, w.tr) == now + 200
        msg = w.ob.take(sorted({S, new}), w.tr)
        assert "Only its code review is behind" in msg and "ready with it: [%s]" % a in msg and "[%s]" % b in msg


def test_60_a_new_at_once_line_below_a_used_one_counts():
    w = World()
    line = '- at once: "%s" (2026-12-23)\n'
    open(w.env["OUTBOX_STUDIES"], "w").write("## ft_edge: e\n" + line % "one" + line % "two")
    one, two = (line % "one").strip(), (line % "two").strip()
    assert w.ob.at_once(S, "ft_edge") == one
    w.ob.add(S, A, "x", "sent", study="ft_edge", at_once=w.ob.sha(one))
    assert w.ob.at_once(S, "ft_edge") == two
    w.ob.add(S, A, "y", "sent", study="ft_edge", at_once=w.ob.sha(two))
    assert w.ob.at_once(S, "ft_edge") is None


def test_60_a_withheld_hand_back_uses_no_words_check_up():
    """2026-12-22 bab5f19de3: a fresh worker closed its predecessor's last check 8 minutes after that one's hand-back"""
    for one_take in (False, True):
        w = World()
        now = int(time.time()) - 3000
        c, rep = _checked(w, now)
        marks = "code reviewed %s; words-check 2026-12-23 on step [24]" % c
        _sec(w, marks, "- checks open:\n  - open review: repo-reviewer a5a9f5bec7f5cb5b4 step 24\n")
        _commit(w, "STUDIES.md", now - 60)
        a = rep("step 24, 0.31, checks open", now)
        if not one_take:
            w.ob.take([S], w.tr)
        _sec(w, marks)
        if one_take:                                                            # found unchecked in this very take
            e = dict(w.entries()[0], id="x", agent=B, time=now + 480)
            assert w.ob.review_checks(S, e, "ft_edge", w.tr)[1] and not w.ob.review_checks(S, e, "ft_edge", w.tr, [a])[1]
            continue
        rep("step 24 passed", now + 480, agent=B)
        msg = w.ob.take([S], w.tr)
        assert msg.startswith("OUTBOX: 1 report(s)") and "step 24 passed" in msg and a in msg


def test_60_a_hand_back_with_only_its_code_line_behind_uses_its_words_check_up():
    """the main session may have sent it, so the next finding needs its own"""
    w = World()
    now = int(time.time()) - 3000
    c, rep = _checked(w, now)
    _sec(w, "code reviewed %s; words-check 2026-12-23 on step [9]" % c)
    _commit(w, "STUDIES.md", now - 60)
    _commit(w, "analysis/ft_edge/claims.py", now - 30)
    rep("step 9 is done", now)
    assert "Only its code review is behind" in w.ob.take([S], w.tr)
    rep("a first look at ZZZ, 4.77", now + 240)
    assert "words-check: MISSING" in w.ob.take([S], w.tr)


def test_60_a_finished_reviewer_resumed_counts_again():
    w = World()
    now = int(time.time())
    c, rep = _checked(w, now)
    _reviewer(w, B, A, "code", finished=True)
    assert not w.ob.running_reviews(w.tr, A, "ft_edge")
    _reviewer(w, B, A, "code")                                                 # the harness clears the flag on a resume
    assert w.ob.running_reviews(w.tr, A, "ft_edge")


def test_60_context_note_survives_a_broken_outbox():
    w = World()
    w.env["OUTBOX_DIR"] = os.path.join(w.d, "log.txt", "x")                     # a file where the directory should be
    open(os.path.join(w.d, "log.txt"), "w").close()
    w.queued(w.report(A, "MSE is 0.31"), kind="peer", ts=now_ts())
    rc, out, err = w.hook("context_note.py", "", {"tool_name": "Bash"})
    assert rc == 0 and out == "" and "context_note.py" in err


# the ways a report was lost or stayed withheld for good, found by the code review of step 60
OPEN5 = "- checks open:\n  - open review: words-check a5a9f5bec7f5cb5b4 on the figure\n"


def _withheld(w, text="the level MSE is 0.31"):
    """a finding withheld on an open review; returns (time, report function, section text with the review closed, id)"""
    now = int(time.time()) - 3000
    c, rep = _checked(w, now)
    marks = "code reviewed %s; words-check 2026-12-23 on step [5]" % c
    _sec(w, marks, OPEN5)
    _commit(w, "STUDIES.md", now - 60)
    a = rep(text, now)
    w.ob.take([S], w.tr)
    assert _states(w)[a] == "withheld"
    return now, rep, marks, a


def test_60_the_same_text_reported_again_is_a_new_report():
    w = World()
    now, rep, marks, a = _withheld(w)
    assert rep("the level MSE is 0.31", now + 5) == a and _states(w)[a] == "withheld"      # an old transcript record
    _sec(w, marks)
    w.holder()
    assert w.prompt(w.report(A, "the level MSE is 0.31"))["decision"] == "block" and _states(w)[a] == "held"
    assert "0.31" in w.ob.take([S], w.tr) and _states(w)[a] == "sent"
    w.close()


def test_60_routine_hand_backs_use_no_words_check_up():
    w = World()
    now = int(time.time()) - 3000
    c, rep = _checked(w, now)
    marks = "code reviewed %s; words-check 2026-12-23 on step [5]" % c
    _sec(w, "code reviewed %s" % c, OPEN5)
    _commit(w, "STUDIES.md", now - 55)
    a = rep("the finding 0.31", now)
    w.ob.take([S], w.tr)
    _sec(w, marks, OPEN5)
    _commit(w, "STUDIES.md", now + 50)
    rep("ROUTINE: words-check in, repo-reviewer still out", now + 100)
    w.ob.take([S], w.tr)
    _sec(w, marks)
    _commit(w, "STUDIES.md", now + 150)
    r = rep("ROUTINE: the last review passed", now + 200)
    assert a in w.ob.take([S], w.tr)
    assert [e for e in w.entries() if e["id"] == r][0]["released"]
    rep("another finding, 7.7", now + 300)                                      # that close did use it up
    assert "7.7" not in w.ob.take([S], w.tr)


def test_60_a_close_a_day_after_the_words_check():
    w = World()
    now, rep, marks, a = _withheld(w)                                           # its words-check came before it
    _sec(w, marks)
    _commit(w, "STUDIES.md", now + 90000)
    e = dict(w.entries()[0], id="x", routine=True, handback=False, time=now + 90000)
    assert w.ob.closes_withheld(S, e, "ft_edge", w.tr) == [a]


def test_60_a_close_with_its_code_line_behind_wakes_once():
    w = World()
    now, rep, marks, a = _withheld(w)
    c = _sec(w, marks) and _commit(w, "analysis/ft_edge/n.py", now + 50)
    rep("ROUTINE: the review has passed", now + 200, hb=False)
    assert a in w.ob.take([S], w.tr)
    rep("ROUTINE: still waiting", now + 300, hb=False)
    assert w.bt.oldest_held(S, w.tr) is None and a not in w.ob.take([S], w.tr)
    _sec(w, marks.replace("code reviewed", "code reviewed %s; code reviewed" % c))
    rep("ROUTINE: the code review has passed too", now + 400, hb=False)          # nothing missing now: brought back
    assert w.bt.oldest_held(S, w.tr) and a in w.ob.take([S], w.tr) and _states(w)[a] == "sent"


def test_60_the_same_text_again_during_a_take_is_judged_at_the_next():
    w = World()
    now = int(time.time()) - 3000
    c, rep = _checked(w, now)
    _sec(w, "code reviewed %s" % c, OPEN5)
    _commit(w, "STUDIES.md", now - 60)
    a = rep("the level MSE is 0.31", now)
    w.ob.take([S], w.tr, lambda text: rep("the level MSE is 0.31", time.time() + 1))
    assert _states(w)[a] == "held"


def test_60_take_marks_after_it_has_printed():
    for how in ("killed", "events", "surrogate"):
        w = World()
        now = int(time.time()) - 3000
        c, rep = _checked(w, now)
        _sec(w, "code reviewed %s; words-check 2026-12-23 on step [5]" % c)
        _commit(w, "STUDIES.md", now - 60)
        rep("the level MSE is 0.31" + (" \ud83d" if how == "surrogate" else ""), now)
        if how == "events":
            w.ob.EVENTS_SEEN = "/proc/nope/x.json"
            _events(w, [])
            assert "0.31" in w.ob.take([S], w.tr)
            continue
        cmd = [sys.executable, os.path.join(ROOT, "tools", "outbox.py"), "take", "--session", S, "--transcript", w.tr]
        env = dict(os.environ, **w.env)
        if how == "killed":
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, env=dict(env, OUTBOX_NEEDS_CMD="exec sleep 5"))
            time.sleep(3)
            p.kill()
            assert p.communicate()[0] == "" and set(_states(w).values()) == {"held"}
        else:
            r = subprocess.run(cmd, capture_output=True, text=True, env=env)
            assert "0.31" in r.stdout and set(_states(w).values()) == {"sent"}, r.stderr


def test_60_two_words_checks_of_one_day_with_the_same_text_are_two():
    w = World()
    now = int(time.time()) - 3000
    c, rep = _checked(w, now)
    one = "code reviewed %s; words-check 2026-12-23 (final, list in the hand-back)" % c
    _sec(w, one)
    _commit(w, "STUDIES.md", now - 50)
    rep("first", now)
    w.ob.take([S], w.tr)
    _sec(w, one + "; words-check 2026-12-23 (final, list in the hand-back)")
    rep("second 0.44", now + 900)
    assert "second 0.44" in w.ob.take([S], w.tr)


def test_60_a_report_that_went_at_once_is_not_judged_again():
    w = World()
    now = int(time.time()) - 3000
    c, rep = _checked(w, now)
    _sec(w, "code reviewed %s; words-check 2026-12-23 on step [5]" % c)
    _commit(w, "STUDIES.md", now - 60)
    _commit(w, "analysis/ft_edge/n.py", now - 30)
    w.ob.add(S, A, "the figure", "in context", t=now, study="ft_edge", at_once="h")
    assert "Checks missing" not in w.ob.take([S], w.tr) and set(_states(w).values()) == {"sent"}


def test_60_the_holder_check_does_not_grow_with_past_launches():
    """2026-12-23: 202 launches in a transcript of 173 MB took 21 s of the prompt hook's 30 s, past which nothing is held"""
    w = World()
    for i in range(300):
        w.bash_bg("toolu_h%d" % i, "python3 tools/batch_timer.py", "b%d" % i)
        if i < 299:
            w.bash_end("toolu_h%d" % i, "b%d" % i)
    with open(w.tr, "a") as f:
        f.write((J({"type": "assistant", "x": "y" * 1000}) + "\n") * 60000)
    t = time.time()
    ls = w.ob.background_launches(w.tr, "batch_timer.py")
    assert time.time() - t < 3 and [l["ended"] for l in ls] == [True] * 299 + [False]


def test_60_an_urgent_report_goes_when_its_check_closes_not_at_the_window():
    w = World()
    now = int(time.time())
    w.sha, rep = _checked(w, now)
    p = w.holder()
    _once(w, now - 60, "I need the figure quickly", "none")
    assert w.prompt(w.report(A, "the figure, 0.31"))["decision"] == "block"
    time.sleep(0.8)
    assert p.poll() is None                                                     # not checked yet
    _once(w, int(time.time()), "I need the figure quickly")                      # its words-check is in
    assert "he asked for it at once" in p.communicate(timeout=10)[0]
    assert "0.31" in w.ob.take([S], w.tr) and w.ob.at_once(S, "ft_edge") is None     # and the line is used up
