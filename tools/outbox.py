#!/usr/bin/env python3
"""How agents' reports reach Joaquin: the outbox and its batching (design C5, plan/design_2026-12.txt).

Every agent report that reaches the main session is appended to .claude/outbox/<session>.jsonl with a state:
  held         blocked at UserPromptSubmit (no turn) until the batch window;
  in context   it went straight through (the main session read it), not yet judged by `take`;
  withheld     `take` found a check of its finding missing: named without its text, listed again under its study's
               next checked report;
  sent         handed over by `take`.
A report is held only when both facts agree: this session's transcript shows tools/batch_timer.py launched in the
background with no notice of its end since, and its pid file names a live process with the same start time. Otherwise
it goes through (fail open). Joaquin's pause (.claude/pause) holds every report with no holder required. A broken holder
(.claude/outbox/<session>.broken) holds nothing. One `- at once: "<his words>" (<date>)` line in a study's section lets
that study's next checked report through, once (agent_redesign step 60: nothing else skips the batch).

    python3 tools/outbox.py take [--all]       the window message: every checked report once, one line per study for the
                                               new ones whose checks are missing (--all: every session's, after a restart)
    python3 tools/outbox.py show <id>...       entries in full
    python3 tools/outbox.py unsent [--all]     one line per unsent report (for the session-start index)
    python3 tools/outbox.py pause "<his words>" | --lift | (nothing: show)
    python3 tools/outbox.py supervisor-off "<his words>" | --lift | (nothing: show)
                                               his words of the last 30 minutes switch the turn-end supervisor check
                                               off (design H2); honoured only while they are still in his words log

take also prints the GUARD, MAINTAIN and ALERT events opened since the last take and each reporting study's open
`told Joaquin` lines (design H2, H5). stop() is the main session's one turn-end check: the holder, the supervisor (its
lock's process and heartbeat, read never taken), refused together once per turn (the question-list fact was removed
on Joaquin's 2026-12-21 words, agent_redesign step 55).

The hook (.claude/hooks/outbox_hook.py) calls prompt() and stop() from here. OUTBOX_DIR, OUTBOX_PAUSE,
OUTBOX_RUNS_DB, OUTBOX_STUDIES, OUTBOX_NOTICES, OUTBOX_SUPERVISOR_LOCK, OUTBOX_SUPERVISOR_HEARTBEAT,
OUTBOX_SUPERVISOR_OFF and OUTBOX_EVENTS_SEEN override paths (tests). The session is
$CLAUDE_CODE_SESSION_ID unless --session is given."""
import argparse, collections, datetime as dt, fcntl, fnmatch, glob, hashlib, json, os, re, shlex, sqlite3, subprocess, sys, time

ROOT = os.environ.get("CLAUDE_PROJECT_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
import words_log  # noqa: E402

DIR = os.environ.get("OUTBOX_DIR") or os.path.join(ROOT, ".claude", "outbox")
PAUSE = os.environ.get("OUTBOX_PAUSE") or os.path.join(ROOT, ".claude", "pause")
RUNS_DB = os.environ.get("OUTBOX_RUNS_DB") or os.path.expanduser("~/.local/share/ccorch/runs.db")
STUDIES = os.environ.get("OUTBOX_STUDIES") or os.path.join(ROOT, "STUDIES.md")
# the dispatcher's lines for Joaquin (a check switched off and back on): the project's and the user-level copy's
NOTICES = (os.environ.get("OUTBOX_NOTICES") or "%s:%s" % (os.path.join(ROOT, ".claude", "hooks", "notices.pending"),
           os.path.expanduser("~/.claude/hooks/notices.pending"))).split(":")
SUP_LOCK = os.environ.get("OUTBOX_SUPERVISOR_LOCK") or os.path.expanduser("~/.local/share/ccorch/supervisor.FA.lock")
SUP_BEAT = os.environ.get("OUTBOX_SUPERVISOR_HEARTBEAT") or os.path.expanduser(
    "~/.local/share/ccorch/supervisor.FA.heartbeat")
SUP_OFF = os.environ.get("OUTBOX_SUPERVISOR_OFF") or os.path.join(ROOT, ".claude", "supervisor_off")
SUP_STALE_S = 3 * 1200 + 2400   # three supervisor intervals plus PASS_LIMIT (site SUPERVISE_INTERVAL, PASS_LIMIT)
SUP_LIVED_S = 600         # a supervisor that lived this long clears its broken file
QUICK_S, BROKEN_WINDOW_S = 60, 900   # 3 launches that ended within 60 s, inside 15 minutes: broken (as the holder)
WINDOW_S = 600            # the batch window: the holder exits when the oldest held report is this old
FRESH_S = 900             # a notice that a report was delivered: the report came within this (notification_absorb)
ENDED = ("COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL",
         "DEADLINE", "REMOVED", "REVOKED")


def now():
    return time.time()


def iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(s):
    return hashlib.sha1(s.encode("utf-8", "replace")).hexdigest()[:10]


def path(session, ext="jsonl"):
    return os.path.join(DIR, "%s.%s" % (session, ext))


def pid_path(session):
    return os.path.join(DIR, "batch_timer.FA.%s.pid" % session)


class Lock:
    def __init__(self, session):
        os.makedirs(DIR, exist_ok=True)
        self.f = open(path(session, "lock"), "a")

    def __enter__(self):
        fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *a):
        self.f.close()


def load(session):
    return read_jsonl(path(session))


def read_jsonl(p):
    out = []
    try:
        for line in open(p):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    except OSError:
        pass
    return out


def save(session, entries):
    tmp = path(session) + ".tmp%d" % os.getpid()
    with open(tmp, "w") as f:
        for e in entries:
            f.write(json.dumps(e, sort_keys=True) + "\n")
    os.replace(tmp, path(session))


def read_json(p, default=None):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return default


def write_json(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp%d" % os.getpid()
    json.dump(obj, open(tmp, "w"))
    os.replace(tmp, p)


# ------------------------------------------------------------------ reports in a prompt
MSG = re.compile(r'<agent-message from="(a[0-9a-f]{16})">(.*?)</agent-message>', re.S)
TRAILER = 'That "other Claude session" is an agent working inside this same session'


def agent_messages(prompt):
    """[(agent, body)] when the prompt is agent messages and nothing else (the harness's preamble and trailer
    allowed), else None."""
    s = (prompt or "").strip()
    found = MSG.findall(s)
    if not found:
        return None
    rest = MSG.sub("", s).replace("Another Claude session sent a message:", "")
    rest = rest.split(TRAILER)[0].strip()
    return None if rest else [(a, b.strip()) for a, b in found]


def body_text(body):
    """the report itself: after the hand-back frame's 'The report follows:' line, de-indented."""
    b = body.split("The report follows:", 1)[-1]
    lines = b.strip("\n").splitlines()
    return "\n".join(l[2:] if l.startswith("  ") else l for l in lines).strip()


def is_routine(body):
    return body_text(body).lstrip().startswith("ROUTINE:")


def first_line(body):
    t = body_text(body).splitlines()
    return " ".join((t[0] if t else "").split())[:200]


def key_of(agent, body):
    return sha(agent + "\0" + body_text(body))


def as_entry(agent, body, t=None):
    return {"agent": agent, "time": t or now(), "body": body, "routine": is_routine(body),
            "handback": "[Subagent hand-back]" in body[:300]}


def add(session, agent, body, state, t=None, **more):
    """append one report unless the same one is there already; returns its id. A withheld one that arrives again (its
    checks have closed) is taken as new; a transcript record from before it was withheld is not an arrival."""
    k = key_of(agent, body)
    with Lock(session):
        es = load(session)
        old = next((e for e in es if e["id"] == k), None)
        if old and (old["state"] != "withheld" or (t or now()) <= max(old["time"], old.get("withheld_at") or 0)):
            if old and old["state"] == "held":
                old["again_at"] = t or now()          # a take under way may be about to withhold it
                save(session, es)
            return k
        es = [e for e in es if e is not old] + [dict(as_entry(agent, body, t), id=k, state=state, **more)]
        save(session, es)
    return k


# ------------------------------------------------------------------ the holder: two facts
def _lines_with(data, needle):
    for m in re.finditer(re.escape(needle), data):
        a = data.rfind(b"\n", 0, m.start()) + 1
        b = data.find(b"\n", m.end())
        yield a, data[a:b if b >= 0 else len(data)]


def background_launches(transcript, needle):
    """[{tool_use_id, task, pos, ended, output_file, launched_at, ended_at}] for each Bash run_in_background whose
    command holds `needle` (every one when it is ""), read from the transcript: launched = its result says "Command running in background with
    ID"; ended = a task-notification naming its tool-use id came after (the times: the records' timestamps, or None)."""
    try:
        data = open(transcript, "rb").read()
    except (OSError, TypeError):
        return []
    # one pass each for the launch results and the end notices: a transcript of 173 MB with 200 launches took 21 s when each
    # launch searched it again, and the prompt hook, which then lets a report through unheld, stops at 30 s
    started, notices = {}, {}
    for p2, l2 in _lines_with(data, b"Command running in background with ID: "):
        for t2 in set(re.findall(rb'toolu_\w+', l2)) if b'"tool_result"' in l2 else ():
            started.setdefault(t2, []).append((p2, l2))
    for m in re.finditer(rb"<tool-use-id>([^<]+)</tool-use-id>", data):
        notices.setdefault(m.group(1), []).append(m.start())
    out, seen = [], set()
    for pos, line in _lines_with(data, needle.encode() or b'"run_in_background"'):
        if pos in seen or b'"tool_use"' not in line:
            continue
        seen.add(pos)
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("type") != "assistant":
            continue
        for b in (r.get("message") or {}).get("content") or []:
            if not (isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") == "Bash"):
                continue
            ti = b.get("input") or {}
            if needle not in str(ti.get("command", "")) or str(ti.get("run_in_background")).lower() != "true":
                continue
            tu = b.get("id", "")
            rec = {"tool_use_id": tu, "task": None, "pos": pos, "ended": False, "output_file": None,
                   "launched_at": words_log._epoch(r.get("timestamp")), "ended_at": None}
            for p2, l2 in started.get(tu.encode(), ()):
                m = re.search(rb"Command running in background with ID: (\w+)", l2)
                if m and p2 >= pos:
                    rec["task"] = m.group(1).decode()
                    o = re.search(rb"Output is being written to: (\S+?)\.?(?=\s|\\n|\"|$)", l2)
                    rec["output_file"] = o.group(1).decode() if o else None   # running ones too; the notice's wins
                    break
            if not rec["task"]:
                continue                      # refused or failed: never launched
            for p3 in (x for x in notices.get(tu.encode(), ()) if x >= pos):
                e3 = data.find(b"\n", p3)
                l3 = data[data.rfind(b"\n", 0, p3) + 1:e3 if e3 >= 0 else len(data)]
                rec["ended"] = True
                m = re.search(rb"<tool-use-id>" + re.escape(tu.encode()) + rb"</tool-use-id>\s*<output-file>([^<]+)"
                              rb"</output-file>", l3.replace(b"\\n", b"\n"))
                rec["output_file"] = m.group(1).decode() if m else rec["output_file"]
                if rec["ended_at"] is None:
                    ts = re.search(rb'"timestamp":"([^"]+)"', l3)
                    rec["ended_at"] = words_log._epoch(ts.group(1).decode()) if ts else None
            out.append(rec)
    return out


def proc_ticks(pid):
    try:
        return open("/proc/%d/stat" % pid).read().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError, ValueError):
        return None


def pid_ok(session):
    """the pid file names a live batch_timer.py process with the start time it recorded."""
    try:
        pid, ticks = open(pid_path(session)).read().split()[:2]
        pid = int(pid)
        cmd = open("/proc/%d/cmdline" % pid, "rb").read().replace(b"\0", b" ").decode(errors="replace")
    except (OSError, ValueError):
        return False
    return "batch_timer.py" in cmd and proc_ticks(pid) == ticks


def holder_alive(session, transcript):
    return pid_ok(session) and any(not l["ended"] for l in background_launches(transcript, "batch_timer.py"))


def last_holder_notice(transcript):
    """the last line the most recently ended holder printed (its notice), or ''."""
    ended = [l for l in background_launches(transcript, "batch_timer.py") if l["ended"] and l["output_file"]]
    if not ended:
        return ""
    try:
        lines = [l for l in open(ended[-1]["output_file"], errors="replace").read().splitlines() if l.strip()]
    except OSError:
        return ""
    return lines[-1] if lines else ""


def broken(session):
    return read_json(path(session, "broken"))


def paused():
    try:
        return open(PAUSE).read().strip() or "(paused)"
    except OSError:
        return None


# ------------------------------------------------------------------ at once
AT_ONCE = re.compile(r"^- at once: .*$", re.M)


def at_once(session, study):
    """design H4 (b), "I ask for something to be done quickly": the study's first `- at once: "<his words>" (<date>)` line
    that has let no report through yet, or None (his next words make a new line)."""
    used = {e.get("at_once") for e in load(session)}
    lines = AT_ONCE.findall(section(study) or "") if study else []
    return next((l for l in lines if sha(l) not in used), None)


def due_at_once(session, transcript):
    """the held report whose study has an unused at-once line and whose checks have closed since it came, or None: the
    holder wakes for it instead of waiting for the window."""
    for e in load(session):
        if e["state"] == "held" and not e["routine"] and at_once(session, e.get("study")) and not blocking(
                review_checks(session, e, e["study"], transcript)[1]):
            return e["id"]
    return None


# ------------------------------------------------------------------ the two empty notices (from notification_absorb)
NOTE_AGENT = re.compile(r"<task-id>(a[0-9a-f]{16})</task-id>")
WAITING = re.compile(r"<result>This agent has not reported yet: it is waiting on its own background work")
DELIVERED = re.compile(r"report was delivered to you as a message from \"?(a[0-9a-f]{16})\"? \(its SubagentHandback call\)")


def handed_back(transcript, agent, session):
    """the agent's hand-back is in this session's outbox (fresh) or in the transcript."""
    if any(e["agent"] == agent and e.get("handback") and now() - e["time"] < FRESH_S for e in load(session)):
        return True
    tags = ('agent-message from=\\"%s\\"' % agent, 'agent-message from="%s"' % agent)
    try:
        with open(transcript, errors="replace") as f:
            for line in f:
                if any(t in line for t in tags) and "Subagent hand-back" in line:
                    return True
    except (OSError, TypeError):
        return False
    return False


def empty_notice(prompt, transcript, session):
    """(block, why) for an agent's completion notification that carries nothing new (notification_absorb.verdict)."""
    s = prompt or ""
    i = s.find("<task-notification>")
    if i < 0 or i > 1500:
        return False, "not a task-notification"
    s = s[i:]
    end = s.find("</task-notification>")
    if end < 0 or s.count("<task-notification>") != 1 or s[end + len("</task-notification>"):].strip():
        return False, "more than one notification, or text after it"
    s = s[:end]
    m = NOTE_AGENT.search(s[:300])
    if not m:
        return False, "not an agent's notification"
    agent = m.group(1)
    if "<status>completed</status>" not in s:
        return False, "status is not completed"
    if WAITING.search(s):
        return True, "agent %s is waiting on its own work; its report comes later" % agent
    d = DELIVERED.search(s)
    if not d or d.group(1) != agent:
        return False, "the result is not a SubagentHandback delivery"
    if not handed_back(transcript, agent, session):
        return False, "no hand-back from %s in the outbox or the transcript" % agent
    return True, "agent %s finished; its report was already delivered by its hand-back" % agent


# ------------------------------------------------------------------ notices for Joaquin's next message
def pop_notices(session):
    lines = []
    for p in NOTICES:
        try:
            with open(p + ".lock", "a") as lk:
                fcntl.flock(lk, fcntl.LOCK_EX)
                if os.path.exists(p):
                    lines += [l.strip() for l in open(p) if l.strip()]
                    os.unlink(p)
        except OSError:
            pass
    b = broken(session)
    if b and not b.get("told"):
        lines.append("the batch holder is broken (%s); reports go through unheld until a holder lives 10 minutes"
                     % b.get("why", "3 exits within 60 s of their start inside 15 minutes"))
        b["told"] = True
        write_json(path(session, "broken"), b)
    sb = read_json(sup_broken_path())
    if sb and not sb.get("told"):
        lines.append("the supervisor cannot start (%s); its turn-end check is off until one lives 10 minutes: read "
                     "its last output" % sb.get("why"))
        sb["told"] = True
        write_json(sup_broken_path(), sb)
    out = []
    for l in lines:
        if l.startswith(words_log.NOTE_HEAD):       # design H5: a note for the main session, not a line for him
            out.append("For you, not for Joaquin (design H5): you wrote what you will do, and STUDIES.md does not "
                       "hold it; write each real commitment as a next step `%s` in its study's section (one about the "
                       "work system in agent_redesign; a new study gets its section now), ignore the rest: "
                       % words_log.COMMIT_FORMAT + l[len(words_log.NOTE_HEAD):])
        else:
            out.append("Tell Joaquin in one line in your next message: " + l)
    return out


# ------------------------------------------------------------------ UserPromptSubmit
def _context(text):
    return {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": text}}


def through_note(session, i, line, transcript):
    """what the main session is told beside a report that was not held (a prompt hook cannot cut its text)."""
    e = next(x for x in load(session) if x["id"] == i)
    out = []
    if line:
        out.append("Report %s went through at once on %s's line `%s`, which is now used up: later reports are batched "
                   "until his next words make a new line." % (i, e["study"], line))
        if any(x["state"] == "held" and x.get("study") == e["study"] for x in load(session)):
            out.append("Earlier reports of %s are held: `python3 tools/outbox.py take` before you answer." % e["study"])
    missing = [] if e["routine"] or not e.get("study") else review_checks(session, e, e["study"], transcript)[1]
    if missing:
        out.append("Report %s: %s. %s" % (i, " | ".join(missing), NOT_YET if blocking(missing) else CODE_BEHIND))
    return "\n".join(out)


def prompt(inp):
    """the hook's JSON output for one prompt, or None to let it through untouched."""
    if inp.get("agent_id"):
        return None
    p = str(inp.get("prompt") or "")
    session, transcript = inp.get("session_id") or "?", inp.get("transcript_path")
    block, why = empty_notice(p, transcript, session)
    if block:
        return {"decision": "block", "reason": why}
    reports = agent_messages(p)
    if reports:
        studies = [study_of(a, transcript) for a, _ in reports]
        lines = [l if l and not is_routine(b) and not blocking(review_checks(session, as_entry(a, b), s, transcript)[1]) else None
                 for (a, b), s, l in zip(reports, studies, [at_once(session, s) for s in studies])]
        hold = bool(paused()) or (not broken(session) and not any(lines) and holder_alive(session, transcript))
        ids = [add(session, a, b, "held" if hold else "in context", study=s, at_once=sha(l) if l and not hold else None)
               for (a, b), s, l in zip(reports, studies, lines)]
        if hold:
            return {"decision": "block", "reason": "report(s) %s held for the batch window (python3 tools/outbox.py "
                    "show <id>)" % ", ".join(ids)}
        notes = [through_note(session, i, l, transcript) for i, l in zip(ids, lines)] + pop_notices(session)
        notes = [n for n in notes if n]
        return _context("\n".join(notes)) if notes else None
    notes = pop_notices(session)
    if words_log.typed(p):
        n = len([e for e in load(session) if e["state"] == "held"])
        if n:
            notes.append("OUTBOX: %d agent report(s) are held for the batch: run `python3 tools/outbox.py take` before you "
                         "answer Joaquin, and put what it hands over into this reply. An `- at once:` line for this message is "
                         "written after that take, or an older report uses it up." % n)
    return _context("\n".join(notes)) if notes else None


# ------------------------------------------------------------------ Stop: queued reports, the holder check
def scan_queued(session, transcript):
    """reports that reached the running turn as queued commands (no UserPromptSubmit): into the outbox, in context."""
    st = read_json(path(session, "scan.json"), {})
    off = st.get("offset")
    if off is None:
        off = max(0, (os.path.getsize(transcript) if transcript and os.path.exists(transcript) else 0) - words_log.TAIL)
    end, recs = words_log.records(transcript, off)
    for r in recs:
        if r.get("type") == "attachment" and (r.get("attachment") or {}).get("type") == "queued_command":
            pr = r["attachment"].get("prompt")
        elif r.get("type") == "user" and ((r.get("origin") or {}).get("kind") == "peer"):
            pr = (r.get("message") or {}).get("content")
        else:
            continue
        pr = pr if isinstance(pr, str) else words_log.text_of(pr)
        for a, b in MSG.findall(pr or ""):
            add(session, a, b.strip(), "in context", words_log._epoch(r.get("timestamp")),
                study=study_of(a, transcript))
    st["offset"] = end
    write_json(path(session, "scan.json"), st)


def mid_turn(inp):
    """what the reports that reached the running turn with no prompt hook miss, judged at the main session's next tool
    call (context_note.py), or None. shortcut: with no tool call after it, such a report is judged only at the next take."""
    session, transcript = inp.get("session_id") or "?", inp.get("transcript_path")
    seen = {e["id"] for e in load(session)}
    scan_queued(session, transcript)
    notes = [through_note(session, e["id"], None, transcript) for e in load(session)
             if e["id"] not in seen and now() - e["time"] < 3600]      # a first scan reads old ones too
    return "\n".join(n for n in notes if n) or None


def closes_withheld(session, e, study, transcript, sessions=()):
    """the ids of the study's withheld reports (in `sessions` too, after a restart) when the ROUTINE report `e` finds no
    check that holds a finding missing ("the review I listed as open has passed"), else []: nothing else would bring
    them back."""
    old = [x for s in {session, *sessions} for x in load(s)
           if x["state"] == "withheld" and study and x.get("study") == study]
    missing = review_checks(session, e, study, transcript)[1] if old else []
    if missing:       # only the code line is behind: once, for those the main session was not yet told are ready
        old = [x for x in old if x.get("unchecked") and not x.get("named_ready")] if not blocking(missing) else []
    return [x["id"] for x in old]


def wakes(session, e, transcript):
    """why a held ROUTINE report ends the batch window all the same, or None."""
    if closes_withheld(session, e, e.get("study"), transcript):
        return "it closes the checks of a withheld report"
    return not_routine(e, transcript)


def holder_fact(session, transcript):
    """the holder's turn-end fact (design C5), or None."""
    if paused() or broken(session) or holder_alive(session, transcript):
        return None
    if "DO NOT RESTART" in last_holder_notice(transcript):
        return None
    # held ROUTINE reports need no wake: the holder never exits for them and take marks them sent unprinted
    held = [e for e in load(session) if e["state"] == "held" and (not e["routine"] or wakes(session, e, transcript))]
    if not held:
        return ("no batch holder runs in this session, so the next reports would each start a turn of their own. "
                "Start it: Bash with run_in_background, `python3 tools/batch_timer.py`.")
    return ("%d report(s) are held for the batch and no batch holder is running, so nothing would wake this session to "
            "send them. Start it now: Bash with run_in_background, `python3 tools/batch_timer.py`; or send them now: "
            "`python3 tools/outbox.py take`." % len(held))


# ------------------------------------------------------------------ the supervisor, read never taken (design H2)
def proc_start_epoch(pid):
    try:
        ticks = int(proc_ticks(pid))
        btime = next(int(l.split()[1]) for l in open("/proc/stat") if l.startswith("btime "))
        return btime + ticks / os.sysconf("SC_CLK_TCK")
    except (TypeError, ValueError, OSError, StopIteration):
        return None


def supervisor_proc():
    """(pid, start, alive) of the process the supervisor's lock file names; the lock is read, never taken, so this
    cannot race a starting supervisor. The file holds the pid and the process start time (start ticks as in
    /proc/<pid>/stat, or epoch seconds), as JSON {"pid", "start"} or as "<pid> <start>"."""
    try:
        raw = open(SUP_LOCK).read().strip()
    except OSError:
        return None, None, False
    try:
        j = json.loads(raw)
        pid, start = int(j["pid"]), str(j.get("start", j.get("ticks", "")))
    except (ValueError, TypeError, KeyError):
        parts = raw.split()
        try:
            pid, start = int(parts[0]), (parts[1] if len(parts) > 1 else "")
        except (IndexError, ValueError):
            return None, None, False
    ticks = proc_ticks(pid)
    if ticks is None:
        return pid, start, False
    if not start or start == ticks:
        return pid, start, True
    try:
        began = proc_start_epoch(pid)
        return pid, start, began is not None and abs(float(start) - began) < 2
    except ValueError:
        return pid, start, False


def supervisor_off():
    """his words that switch the supervisor check off, honoured only while that span is still found in his words log
    (`tools/outbox.py supervisor-off` records it); (text, honoured) or None."""
    rec = read_json(SUP_OFF)
    if rec is None:
        return ("(no words: written by hand)", False) if os.path.exists(SUP_OFF) else None
    words = str(rec.get("words") or "")
    return words, bool(words) and words_log.span_in_log(words, rec.get("key"))


def sup_broken_path():
    return os.path.join(DIR, "supervisor.FA.broken")


def supervisor_broken_check(transcript, t=None):
    """a supervisor that dies at start (a syntax error in `site`, a bad projects.toml) writes nothing of its own: 3
    launches of `site supervise` in this transcript whose end came within 60 s, inside 15 minutes, write the broken
    file (design C5's rule for the holder). Returns the broken record or None."""
    t = t or now()
    b = read_json(sup_broken_path())
    if b:
        return b
    quick = [l for l in background_launches(transcript, "site supervise")
             if l["ended"] and l["launched_at"] and l["ended_at"] and l["ended_at"] - l["launched_at"] <= QUICK_S
             and t - l["launched_at"] <= BROKEN_WINDOW_S]
    if len(quick) < 3:
        return None
    b = {"time": t, "why": "%d launches of `site supervise` ended within 60 s of their start inside 15 minutes"
         % len(quick), "told": False}
    write_json(sup_broken_path(), b)
    return b


def launch_is(launch, pid, start):
    """the launch's process is the lock's: its output (`site supervise`'s first line, reprinted on each reload) names
    the same pid and start ticks. An unreadable or missing output is not, so an unproven one is told, never killed."""
    try:
        lines = open(launch["output_file"], errors="replace").read().splitlines()
        return ("supervise pid %d start %s" % (pid, start)) in (l.strip() for l in lines)
    except (OSError, TypeError):
        return False


def supervisor_fact(session, transcript, t=None):
    """the supervisor's turn-end fact, or None. It passes during his pause, under his supervisor_off words, and while
    the broken file exists; the broken file goes once a supervisor has lived 10 minutes."""
    t = t or now()
    pid, start, alive = supervisor_proc()
    if alive and os.path.exists(sup_broken_path()):
        began = proc_start_epoch(pid)
        if began is not None and t - began >= SUP_LIVED_S:
            os.unlink(sup_broken_path())
    off = supervisor_off()
    if paused() or (off and off[1]) or supervisor_broken_check(transcript, t):
        return None
    try:
        age = t - int(open(SUP_BEAT).read().strip())
    except (OSError, ValueError):
        age = None
    if not alive:
        # no lock file at all but a beat within 3 intervals plus PASS_LIMIT: a supervisor older than the lock runs, and
        # starting a second would feed CC and prune twice. shortcut: a dead lockless one goes unflagged that long
        if not os.path.exists(SUP_LOCK) and age is not None and age <= SUP_STALE_S:
            return None
        return ("no live supervisor holds %s: start `site supervise --project FA` with run_in_background (Bash)."
                % SUP_LOCK)
    if age is not None and age <= SUP_STALE_S:
        return None
    ago = "no heartbeat" if age is None else "last pass %.0f min ago" % (age / 60)
    if any(not l["ended"] and launch_is(l, pid, start) for l in background_launches(transcript, "site supervise")):
        return "supervisor pid %d, %s: read its output, kill pid %d, restart it." % (pid, ago, pid)
    told = os.path.join(DIR, "supervisor.FA.orphan_told")
    if read_json(told) == {"pid": pid, "start": start}:
        return None
    write_json(told, {"pid": pid, "start": start})
    return ("tell Joaquin: supervisor pid %d was not started by this session, %s (it is not killed from here)."
            % (pid, ago))


def stop(inp):
    """(exit code, message) for the main session's turn end: the holder and the supervisor are judged together on the turn's first Stop and refused in one message naming each, once per turn (Claude Code
    runs separate Stop hooks in parallel, so two hooks could not share the marker)."""
    if inp.get("agent_id"):
        return 0, ""
    session, transcript = inp.get("session_id") or "?", inp.get("transcript_path")
    if transcript:
        scan_queued(session, transcript)
    turn = str(words_log.turn_start_uuid(transcript))
    sp = path(session, "stopcheck")
    try:
        if open(sp).read().strip() == turn:
            return 0, ""        # refused once this turn already; judged no further, so no told-once marker is spent
    except OSError:
        pass
    facts = [("OUTBOX", holder_fact(session, transcript)), ("SUPERVISOR", supervisor_fact(session, transcript))]
    facts = [(k, f) for k, f in facts if f]
    if not facts:
        return 0, ""
    os.makedirs(DIR, exist_ok=True)
    open(sp, "w").write(turn)
    return 2, "TURN END, %d fact(s) to act on:\n%s" % (len(facts), "\n".join(
        "%d. %s: %s" % (i, k, f) for i, (k, f) in enumerate(facts, 1)))


# ------------------------------------------------------------------ take: the window message
def section(study, text=None):
    try:
        text = open(STUDIES).read() if text is None else text
    except OSError:
        return None
    for sec in (x for x in re.split(r"(?m)^(?=## )", text) if x.startswith("## ")):   # a file may start with a section
        if sec.splitlines()[0][3:].split(":")[0].strip() == study:
            return sec
    return None


def study_of(agent, transcript):
    """the study whose name starts the Agent call's description that launched `agent` (design C3)."""
    try:
        data = open(transcript, "rb").read()
    except (OSError, TypeError):
        return None
    tu = None
    for pos, line in _lines_with(data, ("agentId: %s" % agent).encode()):
        m = re.search(rb'"tool_use_id":\s*"(toolu_\w+)"', line)
        if m:
            tu = m.group(1).decode()
            break
    if not tu:
        return None
    for pos, line in _lines_with(data, tu.encode()):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        for b in (r.get("message") or {}).get("content") or []:
            if isinstance(b, dict) and b.get("id") == tu:
                d = str((b.get("input") or {}).get("description") or "")
                name = re.split(r"[\s:]", d.strip(), 1)[0] if d.strip() else ""
                return name if name and section(name) else None
    return None


def live_runs(study):
    try:
        c = sqlite3.connect("file:%s?mode=ro" % RUNS_DB, uri=True, timeout=10)
        rows = c.execute("SELECT id FROM runs WHERE item=? AND COALESCE(state,'') NOT IN (%s) AND submitted > ?"
                         % ",".join("?" * len(ENDED)), [study] + list(ENDED) + [now() - 7 * 86400]).fetchall()
        c.close()
        return [r for r, in rows]
    except Exception:
        return []


def subagent_transcript(transcript, agent):
    if not transcript or not transcript.endswith(".jsonl"):
        return None
    return os.path.join(transcript[:-6], "subagents", "agent-%s.jsonl" % agent)


def launched_by_agent(transcript, agent):
    """another agent launched `agent` (its meta's spawnDepth), so its report is for that agent's study, not for Joaquin."""
    f = subagent_transcript(transcript, agent)
    return ((read_json(f[:-6] + ".meta.json") if f else None) or {}).get("spawnDepth", 1) > 1


REVIEWERS = ("repo-reviewer", "notes-editor", "words-check", "claudemd-keeper")


def running_reviews(transcript, agent, study):
    """the study's reviewers and cold reads still at work, whatever its section says: launched by `agent`, or by an earlier
    worker that has ended; not `finished` in the harness's meta (cleared when a message resumes one); their transcript
    written to in the last 30 minutes, so a dead one stops counting."""
    d = os.path.dirname(subagent_transcript(transcript, "") or "")
    out = []
    for p in glob.glob(os.path.join(d, "agent-*.meta.json")) if d else []:
        m = read_json(p) or {}
        desc = str(m.get("description") or "")
        parent = m.get("parentAgentId")
        if m.get("finished") or not parent or not (m.get("agentType") in REVIEWERS or re.search(r"cold.?read", desc, re.I)):
            continue
        pm = read_json(os.path.join(d, "agent-%s.meta.json" % parent)) or {}
        try:
            fresh = now() - os.path.getmtime(p[:-len(".meta.json")] + ".jsonl") < 1800
        except OSError:
            continue
        if fresh and (parent == agent or (pm.get("finished") and re.split(r"[\s:]", str(pm.get("description")), maxsplit=1)[0] == study)):
            out.append("still running: %s %s (%s)" % (m.get("agentType"), os.path.basename(p)[6:-len(".meta.json")], desc[:60]))
    return out


def not_routine(e, transcript):
    """why a ROUTINE report is not routine, or None: its study has runs not ended or a ready step, and its worker has
    no `site wait` pending, so nothing would carry the work on."""
    study = study_of(e["agent"], transcript)
    if not study:
        return None
    if any(not l["ended"] for l in background_launches(subagent_transcript(transcript, e["agent"]), "site wait")):
        return None
    runs = live_runs(study)
    nxt = re.search(r"^- next[^\n]*\n((?:[ \t]+[^\n]*\n?)*)", section(study) or "", re.M)
    ready = bool(nxt and re.search(r"\bready\b", nxt.group(1)))
    if runs:
        return "%s has %d run(s) not ended (%s) and its worker has no site wait pending" % (
            study, len(runs), ", ".join(runs[:4]))
    if ready:
        return "%s has a ready step, nothing in flight, and its worker has no site wait pending" % study
    return None


GIT = os.environ.get("OUTBOX_GIT") or ROOT
RUN_ID = re.compile(r"\bFA-[a-z0-9]+-[0-9a-f]{8}\b")
_DAY = r"(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2})(?::\d{2})?Z?)?"


def _git(*args):
    try:
        r = subprocess.run(["git", "-C", GIT] + list(args), capture_output=True, text=True, timeout=60)
    except Exception:
        return None
    return r.stdout if r.returncode == 0 else None


def study_commits(study, base, until=None):
    """the study's commits after `base` (all of the last 30 days when there is none): those touching analysis/<study>/
    or whose subject starts with its name, up to the time `until`. None when git cannot read the range (base not a commit here)."""
    rng = ["%s..HEAD" % base] if base else ["--since=30.days"]
    if until:
        rng.append("--until=%s" % iso(until))
    by_path = _git("log", "--format=%h", *rng, "--", "analysis/%s/" % study)
    subjects = _git("log", "--format=%h\x1f%s\x1f%(trailers:key=Studies,valueonly,separator=%x2C)", *rng)
    if by_path is None or subjects is None:
        return None
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from commit_own import subject_study          # one subject parser for the guard, commit_own and this
    named = []
    for l in subjects.splitlines():
        h, subj, tr = (l.split("\x1f") + ["", ""])[:3]
        if subject_study(subj, {study}) == study or study in [x.strip() for x in tr.split(",")]:
            named.append(h)
    extra = [c for c in extra_commits(study) if not base or _git("merge-base", "--is-ancestor", c, base) is None]
    return [c for c in dict.fromkeys(by_path.split() + named + extra) if _reviewed_code(c)]


def _reviewed_code(c):
    """whether commit c touches a path repo-reviewer reviews (fa-review.txt: *.py, *.sh, config, models, sweep, tools, tests,
    scripts, .claude/hooks, .claude/settings.json); a STUDIES.md, docs/results.tex or analysis data/figs commit does not
    count. Counts on a git error (fail toward showing it)."""
    files = _git("show", "--name-only", "--format=", c)
    if files is None:
        return True
    return any(f.endswith((".py", ".sh")) or f.split("/")[0] in ("config", "models", "sweep", "tools", "tests", "scripts")
               or f.startswith(".claude/hooks/") or f == ".claude/settings.json" for f in files.split("\n") if f)


def extra_commits(study):
    """commits that carry the study's lines under another subject, from before tools/commit_own.py
    (plan/commit_studies.txt: `<sha> <study> <what>`)"""
    try:
        rows = [l.split(None, 2) for l in open(os.path.join(GIT, "plan", "commit_studies.txt")) if l.strip()
                and not l.startswith("#")]
    except OSError:
        return []
    return [r[0] for r in rows if len(r) > 1 and r[1] == study]


def _stamp(m):
    """a mark's date/time as epoch seconds and whether it carried a time of day"""
    d, hm = m
    t = dt.datetime.strptime(d + (" " + hm if hm else ""), "%Y-%m-%d %H:%M" if hm else "%Y-%m-%d")
    return t.replace(tzinfo=dt.timezone.utc).timestamp(), bool(hm)


def run_submitted(ids):
    try:
        c = sqlite3.connect("file:%s?mode=ro" % RUNS_DB, uri=True, timeout=10)
        rows = dict(c.execute("SELECT id, submitted FROM runs WHERE id IN (%s)" % ",".join("?" * len(ids)), ids))
        c.close()
        return rows
    except Exception:
        return {}


def run_times(ids):
    """{id: (submitted, finished)} from the registry, read-only; None when it cannot be read"""
    try:
        c = sqlite3.connect("file:%s?mode=ro" % RUNS_DB, uri=True, timeout=10)
        rows = {r[0]: (r[1], r[2]) for r in c.execute(
            "SELECT id, submitted, finished FROM runs WHERE id IN (%s)" % ",".join("?" * len(ids)), ids)}
        c.close()
        return rows
    except Exception:
        return None


_CACHE = {}
_FOLDER_NAMES = []


def _memo(f):
    """one git call per distinct argument within a design_marks call (it clears the cache first)"""
    def g(*a):
        k = (f.__name__,) + a
        if k not in _CACHE:
            _CACHE[k] = f(*a)
        return _CACHE[k]
    g.__name__ = f.__name__
    return g


_FOLDER = {}      # folder -> [(sha, author epoch, subject, files)], one `git log` for all of its paths


def _folder_log(folder):
    if folder not in _FOLDER:
        r = _git("log", "--format=@@C@@%H %aI %s", "--name-only", "--", folder)
        if r is None:
            raise OSError("git log")
        rows = []
        for blk in r.split("@@C@@")[1:]:
            head, *files = blk.split("\n")
            h, d, sj = head.split(" ", 2)
            rows.append((h, dt.datetime.fromisoformat(d).timestamp(), sj, {f for f in files if f}))
        _FOLDER[folder] = rows
    return _FOLDER[folder]


def _in_folder(paths):
    return next((f for f in _FOLDER_NAMES if all(p.startswith(f + "/") for p in paths)), None)


@_memo
def _log(*paths):
    """[(sha, author epoch, subject)] of the commits to paths, by author date (%aI), never --since; raises when git fails"""
    f = _in_folder(paths)
    if f:
        return [(h, t, sj) for h, t, sj, fs in _folder_log(f) if fs & set(paths)]
    r = _git("log", "--format=%H %aI %s", "--", *paths)
    if r is None:
        raise OSError("git log")
    return [(h, dt.datetime.fromisoformat(d).timestamp(), s) for h, d, s in (l.split(" ", 2) for l in r.splitlines())]


@_memo
def _first_commit(path):
    f = _in_folder([path])
    if f:
        ts = [t for h, t, sj in _log(path)]
        return min(ts) if ts else None
    r = _git("log", "--diff-filter=A", "--format=%aI", "--", path) or _git("log", "--format=%aI", "--", path)
    ts = [dt.datetime.fromisoformat(l).timestamp() for l in (r or "").split()]
    return min(ts) if ts else None


def _ack(sec):
    """the section's acknowledged shas and author-date ranges (`outcome rule after the read: <sha>`, `not an outcome rule: <sha>[..<sha>]`)"""
    one = [m for m in re.findall(r"outcome rule after the read: ([0-9a-f]{7,40})\b", sec)]
    rng = re.findall(r"not an outcome rule: ([0-9a-f]{7,40})(?:\.\.([0-9a-f]{7,40}))?", sec)
    spans = []
    for x, y in rng:
        t = [_first_commit_of(z) for z in (x, y or x)]
        if None not in t:
            spans.append((min(t), max(t)))
    return one, spans


@_memo
def _first_commit_of(sha):
    r = _git("log", "-1", "--format=%aI", sha)
    return dt.datetime.fromisoformat(r.strip()).timestamp() if r and r.strip() else None


def _listed(commits, ack):
    one, spans = ack
    return [c for c in commits if not any(c[0].startswith(a) for a in one)
            and not any(lo <= c[1] <= hi for lo, hi in spans)]


def _fmt(c):
    return "%s %s %s" % (c[0][:9], dt.datetime.fromtimestamp(c[1]).astimezone().isoformat(), c[2][:70])


def _design_records(sec):
    """the PASS records of the section's `design reviewed <date>` lines: (date, sha or None, design file or None)"""
    recs = []
    for m in re.finditer(r"design reviewed " + _DAY + r"(.*?)(?=design reviewed \d{4}-|\n|$)", sec):
        txt = m.group(3)
        if "PASS" not in txt:
            continue
        sh = re.match(r"\s*:?\s*PASS \(?at ([0-9a-f]{7,40})\b", txt)        # the record's own verdict, not a later reviewer's
        clause = re.split(r";|\.\s", txt[txt.index("PASS"):])[0]
        f = re.search(r"([\w./-]*design[\w.-]*\.txt)", clause) or re.search(r"([\w./-]*design[\w.-]*\.txt)", txt)
        recs.append((m.group(1), sh and sh.group(1), f and f.group(1)))
    return recs


def design_marks(sec, study, runs):
    """C9 marks 1 and 2 of design prereg_design_2026-12-22 [57] for the named runs: (mark 1 text, mark 2 text);
    notes only, and 'unreadable' when git or the registry cannot be read"""
    _CACHE.clear()
    _FOLDER.clear()
    _FOLDER_NAMES.clear()
    times = run_times(runs)
    if times is None:
        return "design reviewed: unreadable (run registry)", "after the data: unreadable (run registry)"
    unknown = [r for r in runs if not (times.get(r) or (None,))[0]]
    sub = {r: times[r][0] for r in runs if r not in unknown}
    note = "; not in the run registry: %s" % ", ".join(unknown) if unknown else ""
    try:
        if _git("rev-parse", "--git-dir") is None:
            raise OSError("git")
        ack = _ack(sec)
        tracked = set((_git("ls-files") or "").split())
        folder = (re.search(r"^- folder:\s*`?([^\s`]+)", sec, re.M) or [0, "analysis/%s" % study])[1].rstrip("/")
        _FOLDER_NAMES.append(folder)
        designs = [f for f in (_git("ls-files", folder) or "").split() if "design" in os.path.basename(f) and f.endswith(".txt")]
        recs = []
        for d, sh, f in _design_records(sec):
            ts = _first_commit_of(sh) if sh else None
            f = next((x for x in ([f] if f and "/" in f else [f, folder + "/" + f] if f else []) if x in tracked), None)
            recs.append((d, sh if ts else None, ts, [f] if f else designs, sh if sh and not ts else None, bool(f)))
        bad, dateonly, bases, changed = [], [], [], {}
        for r in sub:
            # the latest review at or before this run's submission: by its date, then by how recently its named design
            # file was committed before the submission, then one with a sha; a sha-less latest record is date only
            cand = [x for x in recs if (x[2] <= sub[r] if x[2] else iso(_stamp((x[0], None))[0])[:10] <= iso(sub[r])[:10])]
            if not cand:
                bad.append(r)
                continue
            act = lambda x: max([c[1] for c in _log(*x[3]) if c[1] <= sub[r]] or [0]) if x[5] else 0   # _log is memoized
            b = max(cand, key=lambda x: (x[0], act(x), bool(x[2]), x[2] or 0))
            bases.append(b)
            if not b[2]:
                dateonly.append(r)
                continue
            for c in _listed(_log(*b[3]), ack):
                if b[2] < c[1] <= sub[r] and not c[0].startswith(b[1]):
                    changed.setdefault(c[0], (c, b[1]))
        m1 = "design reviewed: " + ("OK for its %d run(s)" % len(runs) if not bad else
                                    "MISSING for %s (no design reviewed on or before submission)" % ", ".join(bad))
        if dateonly:
            nf = {b[4] for b in bases if b[4]}
            m1 += " (date only (no sha%s) for %d run(s))" % ("; " + ", ".join("sha %s not found" % x for x in sorted(nf)) if nf else "", len(dateonly))
        if changed:
            m1 += "; design changed after its review: " + "; ".join("%s (review at %s)" % (_fmt(c), b[:9]) for c, b in changed.values())
        m1 += note
        fin = [times[r][1] for r in sub if times[r][1]]
        if not sub or not fin:
            return m1, "after the data: no finished run in the registry" + note
        B = min(fin)
        dfiles = list(dict.fromkeys(f for b in bases for f in b[3]))
        names = set()
        for f in dfiles:
            t0 = _first_commit(f)
            try:
                txt = open(os.path.join(GIT, f)).read()
            except OSError:
                continue
            for n in re.findall(r"[\w./-]+\.py\b", txt):
                for cand_path in (n, folder + "/" + n):
                    if cand_path in tracked:
                        t1 = _first_commit(cand_path)
                        if t0 is not None and t1 is not None and t1 > t0:
                            names.add(cand_path)
        thr = min([b[2] for b in bases if b[2]] or [min(sub.values())])
        readers = [f for f in tracked if f.startswith(folder + "/") and fnmatch.fnmatch(os.path.basename(f), "*read*.py")
                   and (_first_commit(f) or 0) > thr]
        files = dfiles + sorted(names | set(readers))
        after = _listed([c for c in _log(*files) if c[1] > B], ack) if files else []
        parts = []
        for c in after:
            hunks = [l[:80] for l in (_git("show", "--format=", "-U0", c[0], "--", *files) or "").splitlines() if l.startswith("@@")]
            parts.append("%s [%s]" % (_fmt(c), " | ".join(hunks[:4])))
        st = (_git("status", "--porcelain", "--", *files) or "").strip()
        m2 = "after the data (first finished %s; design %s, readers %s): %s" % (
            iso(B), ", ".join(dfiles) or "none", ", ".join(sorted(names | set(readers))) or "none",
            ("commits after it: " + "; ".join(parts)) if parts else "none")
        if st:
            m2 += "; uncommitted: " + " ".join(st.split("\n"))
        return m1, m2
    except Exception:
        return "design reviewed: unreadable (git)", "after the data: unreadable (git)"


WORDS_MARK = re.compile(r"words-check \d{4}-\d{2}-\d{2}(?!:)[^\n;]{0,80}")      # with a colon it is quoted by a step
OPEN_REVIEW = re.compile(r"^\s*- (open review: (?!design).{0,90})", re.M)     # a design's is for runs not made yet


NOT_YET = ("Its finding is not for Joaquin yet: at most \"being checked\", with no numbers, unless his own words ask for the "
           "draft. A submission in it (with its GPU cost) or a question to him does go to him.")
CODE_BEHIND = "Only its code review is behind: if none of these commits made its finding, it is ready; if one did, it waits."


def blocking(missing):
    """the missing checks that hold a finding back for certain. The study's commits since its last code review do not:
    of 12-21 to 12-23's finished findings 7 had only a claims line or the next step's script there, so they are named
    and the main session judges."""
    return [m for m in missing if not m.startswith("code reviewed: MISSING, ")]


# "words-check <date> on <what> (<agent id>), open [31] (1 4) [32] (7)" or "..., nothing open": the step that does each item
RECORD = re.compile(r"words-check \d{4}-\d{2}-\d{2}(?!:)GAP\((a[0-9a-f]{16})\)GAP, (?:nothing open|open((?:,? \[\w+\](?: \([\d ,]+\))?)+))"
                    .replace("GAP", r"(?:(?!words-check \d)[^\n;])*?"))      # never into the next record of the line


def open_items(transcript, agent):
    """{number: Joaquin's sentence} of the items a words-check's list labels PARTLY, NOT DONE or CONTRADICTED
    (.claude/agents/words-check.md fixes the form; an item with no label never counts); None when the list is not found. A continued check's last list counts."""
    text = ""
    try:
        with open(subagent_transcript(transcript, agent) or "", errors="replace") as fh:
            for line in fh:
                d = json.loads(line)
                for b in (d.get("message") or {}).get("content") or [] if d.get("type") == "assistant" else []:
                    said = b.get("text") if b.get("type") == "text" else (b.get("input") or {}).get("message") \
                        if b.get("name") == "SubagentHandback" else None
                    text = said if re.search(r"^\d+\. ", said or "", re.M) else text
    except (OSError, ValueError, AttributeError, TypeError):
        return None
    out = {}
    for item in re.split(r"^(?=\d+\. )", text.split("\nNot asked for:")[0], flags=re.M):
        if re.search(r"^\W*(PARTLY|NOT DONE|CONTRADICTED)\b", item, re.M) and re.match(r"\d+\. ", item):
            n, said = item.split("\n")[0].split(". ", 1)
            out[n] = said.strip()
    return out if text else None


def unplaced(study, sec, old, transcript):
    """([line that holds], [line to read]) on the words-checks recorded in `sec` and not in `old`: it holds when an open item of the list has no step, or its step is none of
    the study; a line to read when the step was left out or asks Joaquin (agent_redesign [63]: five lists said that U was
    incomplete and no step followed). A record in the older form, without its ending, says nothing."""
    held, out = [], []
    for m in RECORD.finditer(sec):
        if m.group(0) in old:
            continue
        agent, items = m.group(1), open_items(transcript, m.group(1))
        if items is None:
            out.append("words-check %s: its list was not found, the record is taken as it is" % agent)
            continue
        steps, had = {}, None
        for n, nums in re.findall(r"\[(\w+)\](?: \(([\d ,]+)\))?", m.group(2) or ""):
            line = lambda text: re.search(r"^\s*- \[%s\] .*" % n, text or "", re.M)
            if not line(sec) and had is None:       # a step goes once its report is sent: read when the check was recorded
                c = _git("log", "-1", "--format=%H", "-S", m.group(0), "--", "STUDIES.md")
                had = section(study, (_git("show", "%s:STUDIES.md" % c.strip()) if c and c.strip() else None) or "") or ""
            at = line(sec) or line(had)
            for k in re.findall(r"\d+", nums) if at else ():
                steps[k] = (n, at.group(0))
        lost = [k for k in items if k not in steps]
        if lost:
            held.append("words-check %s: MISSING a step of the section for its open item(s) %s (its record ends \", open "
                        "[<step>] (<items>) [<step>] (<items>)\")" % (agent, ", ".join(lost)))
        for k in items:
            n, line = steps.get(k, ("", ""))
            why = "was left out" if "(done: left out" in line else "is a question to him" if "(waits on Joaquin" in line \
                else "is closed" if re.search(r"\(done\b", line) else None
            if why:
                out.append("item %s %s, step [%s]: %s" % (k, why, n, items[k][:90]))
    return held, out


def review_checks(session, e, study, transcript=None, open_ids=()):
    """design C9 and agent_redesign step 60: (the line of the marks a study's section must carry before the report's
    finding goes to Joaquin, the missing ones). Judged on the section now and on the study's commits up to the report: the
    worker's next step does not un-review a finished finding. A words-check counts for the reports up to the study's next
    hand-back: one recorded for an earlier finding says nothing of this one. A hand-back that take found unchecked (in an earlier
    take, or in this one: `open_ids`) has used none up; one whose code line alone was behind may have been sent, so it has; a ROUTINE one has
    not, unless it brought a withheld finding back (`released`). A check that cannot be read is missing."""
    sec = section(study) or ""
    out = [" ".join(m.split()) for m in OPEN_REVIEW.findall(sec)] + running_reviews(transcript, e["agent"], study)
    missing = list(out)
    shas = set(re.findall(r"code reviewed ([0-9a-f]{7,40})\b", sec))
    behind = {s: _git("rev-list", "--count", "%s..HEAD" % s) for s in shas}
    known = [s for s in shas if behind[s] is not None]
    if shas and not known:
        out.append("code reviewed: MISSING (%s is not a commit of this checkout)" % ", ".join(sorted(shas)))
    else:
        s = min(known, key=lambda x: int(behind[x])) if known else None        # the newest on trunk, which is linear
        n = study_commits(study, s, e["time"])
        if s and n == []:
            out.append("code reviewed: OK (%s covers its commits)" % s)
        elif s and n:
            names = (_git("show", "-s", "--format=%h \"%s\"", *n[:4]) or " ".join(n[:4])).split("\n")
            out.append("code reviewed: MISSING, %d commit(s) of the study since %s: %s" % (
                len(n), s, ", ".join(x[:90] for x in names if x) + (" ..." if len(n) > 4 else "")))
        else:
            out.append("code reviewed: MISSING (no `code reviewed <commit>` in the section; %s commit(s) of the study in "
                       "the last 30 days)" % ("?" if n is None else len(n)))
    prev = [x for x in load(session) if x.get("study") == study and x["handback"] and x["time"] < e["time"]
            and not x.get("unchecked") and x["id"] not in open_ids and (not x["routine"] or x.get("released"))]
    if prev and not e["handback"] and prev[-1]["agent"] == e["agent"]:
        prev.pop()                    # a worker's message after its hand-back ("the last check is in") goes with it
    waiting = [x["time"] for x in load(session) if x.get("study") == study and x["state"] == "withheld"]
    since = max([x["time"] for x in prev] + [min(waiting + [e["time"]]) - 86400])    # a day before the oldest it may close
    rev = _git("rev-list", "-1", "--before=%s" % iso(since), "HEAD", "--", "STUDIES.md")
    then = _git("show", "%s:STUDIES.md" % rev.strip()) if rev and rev.strip() else rev
    marks = lambda text: collections.Counter(WORDS_MARK.findall(text or ""))      # two of one day can read the same
    new = then is not None and marks(sec) - marks(section(study, then))
    out.append("words-check: OK" if new else "words-check: MISSING (%s)" % (
        "git could not be read" if then is None else "none recorded since %s, the study's previous hand-back or a day before "
        "this report" % iso(since)))
    held, read = unplaced(study, sec, section(study, then) or "" if then else "", transcript)
    out += held
    runs = list(dict.fromkeys(RUN_ID.findall(body_text(e["body"]))))
    if runs:
        out.extend(design_marks(sec, study, runs))
    else:
        out.append("design reviewed: no run named in the report")
        out.append("after the data: no run named in the report")
    missing += [x for x in out if "MISSING" in x and x not in missing]
    out += read                   # with his own words in them: never searched for MISSING
    return "checks for %s: %s" % (study, " | ".join(out)), missing


TOLD = re.compile(r"told Joaquin (\d{4}-\d{2}-\d{2})")
EVENT_KINDS = ("GUARD", "MAINTAIN", "ALERT")
EVENTS_SEEN = os.environ.get("OUTBOX_EVENTS_SEEN") or os.path.join(DIR, "events_seen.FA.json")


def told_lines(sec):
    """the section's open commitments of the main session (design H5): its lines with `told Joaquin <date>`."""
    return [" ".join(l.split()) for l in (sec or "").splitlines() if TOLD.search(l)]


def new_events():
    """[line] per GUARD, MAINTAIN or ALERT event opened since the last take (project FA, or none: GUARD events carry
    no project), and moves the mark; the first take ever lists the open ones (design H2)."""
    seen = (read_json(EVENTS_SEEN) or {}).get("last_id")
    try:
        c = sqlite3.connect("file:%s?mode=ro" % RUNS_DB, uri=True, timeout=10)
        q = ("SELECT id, kind, COALESCE(key,''), COALESCE(msg,''), acked, COALESCE(ack_note,'') FROM events WHERE "
             "kind IN (%s) AND (project='FA' OR project IS NULL) AND " % ",".join("?" * len(EVENT_KINDS)))
        top = c.execute("SELECT MAX(id) FROM events").fetchone()[0] or 0     # first: an insert after it waits
        q += "id <= ? AND COALESCE(ack_note,'') NOT LIKE 'work_events off%' AND "  # H1 writes those already acked
        rows = c.execute(q + ("id > ? ORDER BY id" if seen is not None else "acked IS NULL ORDER BY id"),
                         EVENT_KINDS + (top,) + ((seen,) if seen is not None else ())).fetchall()
        c.close()
    except sqlite3.Error as e:
        return ["(the run registry's events could not be read: %s)" % e]
    try:
        write_json(EVENTS_SEEN, {"last_id": max(top, seen or 0), "time": now()})
    except OSError:
        pass                    # they are listed again at the next take
    out = ["E%d %s %s: %s%s" % (i, k, key[:60], " ".join(m.split())[:240],
                                " (since acked: %s)" % note[:80] if acked else "") for i, k, key, m, acked, note in rows]
    return out[:30] + (["... and %d more: `site events --project FA`" % (len(out) - 30)] if len(out) > 30 else [])


def short_form(e):
    return "--- [%s] from %s at %s: %s (full: python3 tools/outbox.py show %s)" % (
        e["id"], e["agent"], iso(e["time"]), first_line(e["body"]), e["id"])


def take(sessions, transcript, emit=lambda text: None):
    """the batch: checked reports, then one line per study for the reports whose checks are missing. The entries are
    marked after `emit` has put the text out, so a crash hands them over again rather than never."""
    routine, helpers, own, groups, done, out, withheld, n = [], [], [], {}, [], [], [], 0
    all_unchecked, released, named, used, t0 = set(), set(), set(), {}, now()
    for s in sessions:
        for e in load(s):
            if e["state"] == "sent":
                continue
            study = e.get("study") or study_of(e["agent"], transcript)
            if study and (not e["routine"] or closes_withheld(s, e, study, transcript, sessions)):
                groups.setdefault(study, []).append((s, e))
                released |= {e["id"]} if e["routine"] else set()
                continue
            done.append((s, e["id"], "sent"))
            why = not_routine(e, transcript) if e["routine"] else None
            if why:
                routine.append("--- [%s] from %s at %s: ROUTINE, but %s: start a worker for it (design C3; its text: python3 "
                               "tools/outbox.py show %s)" % (e["id"], e["agent"], iso(e["time"]), why, e["id"]))
            elif not e["routine"]:
                (helpers if launched_by_agent(transcript, e["agent"]) else own).append(short_form(e))
    for study, es in groups.items():
        old = [(s, e["id"]) for s, e in es if e["state"] == "withheld"]
        es = sorted((x for x in es if x[1]["state"] != "withheld"), key=lambda x: x[1]["time"])
        ready, open_, unchecked = [], [], []
        line_ = at_once(es[-1][0], study) if es else None
        for s, e in es:
            line, missing = review_checks(s, e, study, transcript, unchecked)
            if e.get("at_once") and not blocking(missing):
                missing = []      # it went through at once with its code line named: not judged a second time
            (open_ if missing else ready).append(e)
            if line_ and not e["routine"] and not e.get("at_once") and not blocking(missing):
                used[e["id"]] = sha(line_)       # his line has its result: it lets no later one through
            done.append((s, e["id"], "withheld" if missing else "sent"))
            if missing:
                last = missing
                unchecked += [e["id"]] if blocking(missing) else []
                continue
            if old:                   # his next checked report of the study: the withheld ones have been waiting for it
                out.append("earlier reports of %s, not checked when they came; read them (python3 tools/outbox.py show <id>), what the "
                           "report below does not replace goes to him with it, unless you sent it already: %s" % (
                    study, " ".join(i for _, i in old)))
                done, old = done + [(s2, i, "sent") for s2, i in old], []
            out.append(short_form(e) if e["state"] != "held" else "--- [%s] from %s at %s\n%s" % (
                e["id"], e["agent"], iso(e["time"]), body_text(e["body"])))
            out.append(line)
        if len(ready) > 1:
            out.append("%s has %d reports here: one message, the later one holds where they differ." % (study, len(ready)))
        if ready and open_ and open_[-1]["time"] > ready[-1]["time"]:
            out.append("%s's later report [%s] is not checked and may correct the above: read it (`show`) before you send."
                       % (study, open_[-1]["id"]))
        told = told_lines(section(study)) if ready else []
        if told:
            out.append("open commitments of %s to Joaquin (design H5; one this report makes due is done or told): %s" % (
                study, " | ".join(told)))
        if open_:
            hb = [e for e in open_ if e["handback"]]
            withheld.append("  %s: %s%s: %s%s" % (study, " ".join("[%s]" % e["id"] for e in open_), "; handed back at %s"
                            % iso(hb[-1]["time"]) if hb else "", " | ".join(last), "" if blocking(last) else ". " + CODE_BEHIND + (
                               " Withheld before it, and ready with it: %s" % " ".join("[%s]" % i for _, i in old) if old else "")))
        n += len(ready)
        all_unchecked |= set(unchecked)
        if open_ and not blocking(last):
            named |= {i for _, i in old}
    head = ("OUTBOX: %d report(s) for Joaquin in one message." % n if n else "OUTBOX: nothing for Joaquin in this batch: do "
            "what is below for you and end the turn with one short line.")
    if withheld:
        out += ["", "Checks missing. %s A worker that handed back with work left is replaced in this turn. The text: python3 "
                "tools/outbox.py show <id>" % NOT_YET] + withheld
    if helpers:
        out += ["", "From reviewers whose worker has ended: for the study's worker, not for "
                "Joaquin:"] + helpers
    if own:
        out += ["", "From agents you launched for no study (read each: `show`; what he asked for goes to him):"] + own
    out += routine
    ev = new_events()
    if ev:
        out += ["", "Raised by the supervisor or the guards since the last take (fix each by a mechanical-worker, or "
                "ack it with what was done):"] + ["  " + l for l in ev]
    nw = needs_worker_block()
    if nw:
        out += ["", "For you, not for Joaquin (agent_redesign step 51; start or resume these workers in this turn):"] + nw
    notes = pop_notices(sessions[0] if sessions else "?")
    if notes:
        out += [""] + notes
    tail = [] if paused() or any(pid_ok(s) for s in sessions) else ["Restart the holder now: Bash with run_in_background, `python3 tools/batch_timer.py`."]
    text = "\n".join([head] + out + [""] + tail)
    emit(text)
    for s in {x[0] for x in done}:
        with Lock(s):
            es, now_ = load(s), {i: st for s2, i, st in done if s2 == s}
            for e in es:
                e.update({"named_ready": True} if e["id"] in named else {})
                if now_.get(e["id"]) == "withheld" and (e.get("again_at") or 0) > t0:
                    continue                          # it arrived again meanwhile: judged at the next take
                if e["id"] in now_:
                    e.update({"at_once": used[e["id"]]} if e["id"] in used else {})
                    e["state"] = now_[e["id"]]
                    e[e["state"] + "_at"] = now()
                    e.update({"unchecked": True} if e["id"] in all_unchecked else {})
                    e.update({"released": True} if e["id"] in released else {})
            save(s, es)
    return text


NEEDS_CMD = os.environ.get("OUTBOX_NEEDS_CMD") or "python3 %s --told" % shlex.quote(
    os.path.join(ROOT, "tools", "needs_worker.py"))


def needs_worker_block():
    """the running studies with no live worker and work it can do, the main session's own calls, holds with no words
    of his (tools/needs_worker.py --told records the keys shown, so the holder does not wake for them again)."""
    try:
        r = subprocess.run(NEEDS_CMD, shell=True, capture_output=True, text=True, timeout=120, cwd=ROOT)
    except Exception as e:      # noqa: BLE001
        return ["(tools/needs_worker.py could not run: %r)" % (e,)]
    if r.returncode:
        return ["(tools/needs_worker.py failed: %s)" % (r.stderr or r.stdout).strip()[-200:]]
    ls = [l for l in r.stdout.splitlines() if l.strip()]
    return [] if ls == ["No running study needs a worker."] else ls


def transcript_of(session):
    return next(iter(glob.glob(os.path.expanduser("~/.claude/projects/*/%s.jsonl" % session))), None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["take", "show", "unsent", "pause", "supervisor-off"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--session", default=os.environ.get("CLAUDE_CODE_SESSION_ID") or "?")
    ap.add_argument("--transcript", help="the session's transcript (default: found from the session id)")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--lift", action="store_true")
    a = ap.parse_args(argv)
    tr = a.transcript or transcript_of(a.session)
    allsess = sorted(b for b in (os.path.basename(p)[:-6] for p in glob.glob(os.path.join(DIR, "*.jsonl")))
                     if "." not in b)  # <session>.holder.jsonl is the holder's log, not an outbox
    if a.cmd == "take":
        sys.stdout.reconfigure(errors="backslashreplace")       # one bad character must not stop every later take
        take(allsess if a.all else [a.session], tr, lambda text: print(text, flush=True))
    elif a.cmd == "show":
        for s in allsess:
            for e in load(s):
                if e["id"] in a.args:
                    study = None if e["routine"] or e["state"] == "sent" else e.get("study") or study_of(e["agent"], tr)
                    missing = review_checks(s, e, study, tr)[1] if study else []
                    print("--- [%s] from %s at %s, %s%s\n%s" % (e["id"], e["agent"], iso(e["time"]), e["state"],
                          ", NOT CHECKED: " + " | ".join(missing) if missing else "", body_text(e["body"])))
    elif a.cmd == "unsent":
        for s in (allsess if a.all else [a.session]):
            for e in load(s):
                if e["state"] != "sent" and not (e["state"] == "withheld" and now() - e["time"] > 7 * 86400):
                    print("%s [%s] %s from %s at %s: %s" % (s[:8], e["id"], e["state"], e["agent"], iso(e["time"]),
                          "a report of %s" % e["study"] if e.get("study") else first_line(e["body"])))
    elif a.cmd == "pause":
        if a.lift:
            if os.path.exists(PAUSE):
                os.unlink(PAUSE)
            print("pause lifted")
        elif a.args:
            open(PAUSE, "w").write(" ".join(a.args).strip() + "\n")
            print("paused: every report is held and nothing wakes the session until the pause is lifted")
        else:
            print(paused() or "not paused")
    elif a.cmd == "supervisor-off":
        if a.lift:
            if os.path.exists(SUP_OFF):
                os.unlink(SUP_OFF)
            print("supervisor check on again")
        elif a.args:
            hit = words_log.recent_words_of_log(" ".join(a.args))
            if not hit:
                print("supervisor-off: not his words of the last 30 minutes in %s (40 characters or more of one entry, "
                      "or the whole newest entry); nothing written" % words_log.LOG, file=sys.stderr)
                return 2
            write_json(SUP_OFF, {"key": hit[0], "words": hit[1], "time": now()})
            print("supervisor check off on his words; the session-start index says so at every start")
        else:
            off = supervisor_off()
            print("supervisor check on" if not off else 'off on "%s"%s' % (off[0], "" if off[1] else
                                                                           " (not honoured: not his words in the log)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
