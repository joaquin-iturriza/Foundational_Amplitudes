"""The words log (C1), the outbox and its batch holder (C5) and the question-list check (C6) of
plan/design_2026-12.txt, each replayed on transcript fixtures shaped like the harness's records (2.1.347).

    .venv-cpu/bin/python -m pytest tests/test_words_outbox.py -q
"""
import _tmpdir  # noqa: F401
import importlib, json, os, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOOKS = os.path.join(ROOT, ".claude", "hooks")
A = "a0123456789abcdef"            # a worker
B = "afedcba9876543210"
S = "sess-test"
HIS = "Make the loss curves for the fine-tuned and the scratch arms side by side, quickly please, I am iterating."


def J(x):
    return json.dumps(x, separators=(",", ":"))          # the harness writes compact JSON


class World:
    def __init__(self):
        self.d = tempfile.mkdtemp(prefix="outbox_")
        self.tr = os.path.join(self.d, S + ".jsonl")
        open(self.tr, "w").close()
        self.env = {"OUTBOX_DIR": os.path.join(self.d, "outbox"), "OUTBOX_PAUSE": os.path.join(self.d, "pause"),
                    "OUTBOX_RUNS_DB": os.path.join(self.d, "runs.db"), "OUTBOX_STUDIES": os.path.join(self.d, "S.md"),
                    "OUTBOX_QUESTIONS_CMD": "printf 'Open questions: none\\n[questions 0 abc123]\\n'",
                    "OUTBOX_NOTICES": os.path.join(self.d, "notices.pending"), "WORDS_LOG": os.path.join(self.d, "log.txt"),
                    "BATCH_POLL": "0.1", "CLAUDE_PROJECT_DIR": ROOT}
        os.environ.update(self.env)
        sys.path[:0] = [HOOKS, os.path.join(ROOT, "tools")]
        import words_log, outbox, batch_timer
        self.wl = importlib.reload(words_log)
        self.ob = importlib.reload(outbox)
        self.bt = importlib.reload(batch_timer)
        self.n = 0
        self.procs = []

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
        p = subprocess.Popen([sys.executable, os.path.join(ROOT, "tools", "batch_timer.py"), "--session", S],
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
    assert "per-region figure is ready" in msg and "second study's result" in msg and "[questions 0 abc123]" in msg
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


def test_c5_resume_without_his_words_is_not_live_and_is_held():
    w = World()
    w.typed(HIS)
    w.agent_launch("toolu_a", A, "ft_edge worker", "Your brief: " + HIS)  # an earlier, live launch is not needed here
    p = w.holder()
    w.notification_start("<task-notification><task-id>bx</task-id><status>completed</status></task-notification>")
    w.hook("outbox_hook.py", "live", {"hook_event_name": "PreToolUse", "tool_name": "SendMessage",
                                      "tool_input": {"to": B, "message": "your runs ended, carry on"}})
    assert w.ob.read_json(w.ob.path(S, "live.json"), []) == []
    assert w.prompt(w.report(B, "carried on"))["decision"] == "block"
    w.close()


def test_c5_live_worker_goes_through_and_live_ends_after_30_min():
    w = World()
    w.typed(HIS, ts=time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime()))
    brief = os.path.join(w.d, "brief.txt")
    open(brief, "w").write("Study ft_edge.\nHis words (2026-12-18): \"%s\"\n" % HIS)
    rc, out, err = w.hook("outbox_hook.py", "live", {"hook_event_name": "PreToolUse", "tool_name": "Agent",
                                                     "tool_use_id": "toolu_live",
                                                     "tool_input": {"description": "ft_edge worker",
                                                                    "prompt": "Your brief is the file " + brief}})
    assert rc == 0 and out == "" and len(w.ob.read_json(w.ob.path(S, "live.json"), [])) == 1
    w.agent_launch("toolu_live", A, "ft_edge worker", "Your brief is the file " + brief)
    w.holder()
    assert w.prompt(w.report(A, "first figure")) is None                  # live: through although a holder runs
    assert w.entries()[0]["state"] == "in context"
    assert w.ob.is_live(S, A, w.tr)                                       # within 30 minutes of his message
    assert not w.ob.is_live(S, A, w.tr, t=time.time() + w.ob.LIVE_S + 60)  # 30 min later, a report gone through: ended
    assert w.prompt(w.report(A, "second figure"))["decision"] == "block"
    w.close()


def test_c5_short_span_is_not_live():
    w = World()
    w.typed(HIS)
    assert not w.ob.has_span([HIS], "side by side, quickly please")      # 28 characters: not enough
    assert w.ob.has_span([HIS], "x " + HIS[10:52] + " y")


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
    assert "ROUTINE, but ft_edge has a ready step" in msg and "acked two run events" in msg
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


def test_c5_his_message_releases_the_held_outbox_into_its_turn():
    w = World()
    p = w.holder()
    w.prompt(w.report(A, "the per-class errors are drawn"))
    out = w.prompt("What is the status of ft_edge?")
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert "the per-class errors are drawn" in ctx and w.entries()[0]["state"] == "in context"
    assert w.prompt("and now?") is None                                   # released once
    w.close()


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


# ------------------------------------------------------------------ C6 the question list
def q(w, reply, cmd="printf 'list\\n[questions 2 deadbeef]\\n'"):
    w.say(reply)
    env = dict(os.environ, QUESTION_CHECK_CMD=cmd, QUESTION_CHECK_STATE=w.env["OUTBOX_DIR"])
    r = subprocess.run([sys.executable, os.path.join(HOOKS, "question_check.py")],
                       input=J({"session_id": S, "transcript_path": w.tr, "hook_event_name": "Stop"}),
                       capture_output=True, text=True, env=env)
    return r.returncode, r.stderr


def test_c6_question_without_list_refused_once():
    w = World()
    w.typed("status?")
    rc, err = q(w, "Joaquin, the runs ended.\nShould I rerun at 8k?")
    assert rc == 2 and "studies_index.py --questions" in err
    assert q(w, "still no list")[0] == 0                                 # once per turn


def test_c6_with_current_marker_passes_old_marker_fails():
    w = World()
    w.typed("status?")
    assert q(w, "Should I rerun?\n\nlist\n[questions 2 deadbeef]")[0] == 0
    w.typed("next")
    assert q(w, "Should I rerun?\n\nlist\n[questions 1 0ldmark]")[0] == 2


def test_c6_no_question_or_broken_tool_passes():
    w = World()
    w.typed("status?")
    assert q(w, "Joaquin, the runs ended. Nothing waits on you.")[0] == 0
    w.typed("again")
    assert q(w, "## Questions\n1. which?", cmd="exit 3")[0] == 0


def now_ts(dt_s=0):
    return time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(time.time() + dt_s))


def live_marked(w, prompt):
    w.hook("outbox_hook.py", "live", {"hook_event_name": "PreToolUse", "tool_name": "SendMessage",
                                      "tool_input": {"to": A, "message": prompt}})
    return len(w.ob.read_json(w.ob.path(S, "live.json"), []))


def test_c5_short_message_passed_on_whole_is_live():
    w = World()
    w.typed("do it quickly", ts=now_ts())
    assert live_marked(w, "Joaquin's words: do it quickly. Redraw figure 3.") == 1


def test_c5_off_live_only_whole_and_in_the_turn_it_started():
    w = World()
    w.typed("Off", ts=now_ts(-60))
    assert live_marked(w, "Joaquin answered: Off. Leave reply_check off.") == 1      # its own turn: live
    w2 = World()
    w2.typed("Off", ts=now_ts(-120))
    w2.notification_start("<task-notification><task-id>bz</task-id></task-notification>")   # a later turn
    assert live_marked(w2, "Joaquin answered: Off. Leave reply_check off.") == 0
    w3 = World()
    w3.typed("Off", ts=now_ts())
    assert live_marked(w3, "Turn the plotting flag on, then send it.") == 0          # "Off" not in it as a word run
    assert not w3.ob.has_span(["Off"], "Offset the axis", short=["Off"])            # inside a word: not his message
    assert w3.ob.has_span(["Off"], "he said: Off.", short=["Off"])


def test_c5_long_message_older_than_30_min_is_not_live():
    w = World()
    w.typed(HIS, ts=now_ts(-3600))
    w.notification_start("<task-notification><task-id>bz</task-id></task-notification>")
    assert live_marked(w, "Your brief: " + HIS) == 0
    w.typed(HIS, ts=now_ts(-600))
    assert live_marked(w, "Your brief: " + HIS) == 1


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
    c.execute("CREATE TABLE runs (id TEXT, project TEXT, item TEXT, state TEXT, submitted REAL)")
    c.executemany("INSERT INTO runs VALUES (?, 'FA', 'ft_edge', 'COMPLETED', ?)", rows)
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
             "in context", t=_ts("2026-12-18 09:00"))
    msg = w.ob.take([S], w.tr)
    line = [l for l in msg.splitlines() if l.startswith("checks for ft_edge")][0]
    assert "code reviewed: MISSING, 1 commit(s) of the study since %s: %s" % (shas[0], shas[1]) in line
    assert shas[2] not in line                                            # another study's commit is not counted
    assert "words-check: MISSING" in line                                 # dated before the report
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
    line = [l for l in w.ob.take([S], w.tr).splitlines() if l.startswith("checks for ft_edge")][0]
    assert "code reviewed: MISSING (no `code reviewed <commit>` in the section; 1 commit(s)" in line
    assert "words-check: MISSING" in line and "design reviewed: no run named" in line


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
