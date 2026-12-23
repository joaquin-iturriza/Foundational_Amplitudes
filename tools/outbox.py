#!/usr/bin/env python3
"""How agents' reports reach Joaquin: the outbox and its batching (design C5, plan/design_2026-12.txt).

Every agent report that reaches the main session is appended to .claude/outbox/<session>.jsonl with a state:
  held         blocked at UserPromptSubmit (no turn) until the batch window;
  in context   it went through (the main session read it), not yet sent to Joaquin;
  sent         printed by `take` (or by its release into one of his turns).
A report is held only when both facts agree: this session's transcript shows tools/batch_timer.py launched in the
background with no notice of its end since, and its pid file names a live process with the same start time. Otherwise
it goes through (fail open). Joaquin's pause (.claude/pause) holds every report with no holder required. A live
worker's reports are never held. A broken holder (.claude/outbox/<session>.broken) holds nothing.

    python3 tools/outbox.py take [--all]       the window message: every unsent report once;
                                               marks them sent (--all: every session's, after a restart)
    python3 tools/outbox.py show <id>...       entries in full
    python3 tools/outbox.py unsent [--all]     one line per unsent report (for the session-start index)
    python3 tools/outbox.py live               the live workers of this session and why
    python3 tools/outbox.py pause "<his words>" | --lift | (nothing: show)
    python3 tools/outbox.py supervisor-off "<his words>" | --lift | (nothing: show)
                                               his words of the last 30 minutes switch the turn-end supervisor check
                                               off (design H2); honoured only while they are still in his words log

A report also goes through at once while its study's section holds `- at once: "<his words>" (<date>)` (design H4).
take also prints the GUARD, MAINTAIN and ALERT events opened since the last take and each reporting study's open
`told Joaquin` lines (design H2, H5). stop() is the main session's one turn-end check: the holder, the supervisor (its
lock's process and heartbeat, read never taken), refused together once per turn (the question-list fact was removed
on Joaquin's 2026-12-21 words, agent_redesign step 55).

The hook (.claude/hooks/outbox_hook.py) calls prompt(), live_pre() and stop() from here. OUTBOX_DIR, OUTBOX_PAUSE,
OUTBOX_RUNS_DB, OUTBOX_STUDIES, OUTBOX_NOTICES, OUTBOX_SUPERVISOR_LOCK, OUTBOX_SUPERVISOR_HEARTBEAT,
OUTBOX_SUPERVISOR_OFF and OUTBOX_EVENTS_SEEN override paths (tests). The session is
$CLAUDE_CODE_SESSION_ID unless --session is given."""
import argparse, datetime as dt, fcntl, fnmatch, glob, hashlib, json, os, re, shlex, sqlite3, subprocess, sys, time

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
LIVE_S = 1800             # live ends 30 minutes after his newest words to the worker, once a report went through
SPAN = 40                 # a verbatim span of his words this long marks a worker live
FRESH_S = 900             # a notice that a report was delivered: the report came within this (notification_absorb)
CONTEXT_CHARS = 9000      # the harness turns an additionalContext over 10,000 chars into a preview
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


def add(session, agent, body, state, t=None):
    """append one report unless the same one is there already; returns its id."""
    k = key_of(agent, body)
    with Lock(session):
        es = load(session)
        if any(e["id"] == k for e in es):
            return k
        es.append({"id": k, "agent": agent, "time": t or now(), "state": state, "body": body,
                   "routine": is_routine(body), "handback": "[Subagent hand-back]" in body[:300]})
        save(session, es)
    return k


def set_state(session, ids, state):
    with Lock(session):
        es = load(session)
        for e in es:
            if e["id"] in ids:
                e["state"] = state
                e[state.replace(" ", "_") + "_at"] = now()
        save(session, es)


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
            for p2, l2 in _lines_with(data[pos:], tu.encode()):
                m = re.search(rb"Command running in background with ID: (\w+)", l2)
                if m and b'"tool_result"' in l2:
                    rec["task"] = m.group(1).decode()
                    o = re.search(rb"Output is being written to: (\S+?)\.?(?=\s|\\n|\"|$)", l2)
                    rec["output_file"] = o.group(1).decode() if o else None   # running ones too; the notice's wins
                    break
            if not rec["task"]:
                continue                      # refused or failed: never launched
            for p3, l3 in _lines_with(data[pos:], ("<tool-use-id>%s</tool-use-id>" % tu).encode()):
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


# ------------------------------------------------------------------ live workers
def _norm(s):
    return " ".join((s or "").split())


def has_span(words, text, n=SPAN, short=()):
    """a verbatim span of min(n, its length) characters of any of `words` is in `text` (whitespace runs count as one
    space). A message shorter than n counts only whole and only when it is in `short` (the messages that started
    this turn): "Off" quoted in a longer brief is chance, "do it quickly" passed on in its own turn is not."""
    t = _norm(text)
    short = {_norm(x) for x in short}
    for w in words:
        w = _norm(w)
        if not w:
            continue
        if len(w) < n:
            if w in short and re.search(r"(?<!\w)%s(?!\w)" % re.escape(w), t):
                return True
            continue
        for i in range(0, len(w) - n + 1):
            if w[i:i + n] in t:
                return True
    return False


def named_files(text, limit=1 << 20):
    """the text of every existing file an absolute path in the prompt names (a brief passed as a file)."""
    out = []
    for p in set(re.findall(r"(/[\w.~+-]+(?:/[\w.~+-]+)+)", text or "")):
        try:
            if os.path.isfile(p) and os.path.getsize(p) <= limit:
                out.append(open(p, errors="replace").read())
        except OSError:
            pass
    return out


def live_pre(inp):
    """PreToolUse Agent|SendMessage in the main session: the call is marked live when its prompt (or a brief file it
    names) holds a verbatim span of a message he typed in the last 30 minutes (has_span). Never refuses."""
    if inp.get("agent_id") or inp.get("tool_name") not in ("Agent", "SendMessage"):
        return
    ti = inp.get("tool_input") or {}
    prompt = str(ti.get("prompt") or ti.get("message") or "")
    words = words_log.recent_words(inp.get("transcript_path"), LIVE_S)
    if not words or not has_span(words, "\n".join([prompt] + named_files(prompt)),
                                 short=words_log.turn_start_words(inp.get("transcript_path"))):
        return
    session = inp.get("session_id") or "?"
    with Lock(session):
        marks = read_json(path(session, "live.json"), [])
        marks.append({"tool_use_id": inp.get("tool_use_id"), "prompt_sha": sha(prompt), "time": now(),
                      "agent": ti.get("to") if inp.get("tool_name") == "SendMessage" else None,
                      "tool": inp.get("tool_name")})
        write_json(path(session, "live.json"), marks)


def _resolve(marks, transcript):
    """fill the agent id of Agent marks from the transcript (the launch's result names it)."""
    todo = [m for m in marks if not m.get("agent")]
    if not todo:
        return False
    try:
        data = open(transcript, "rb").read()
    except (OSError, TypeError):
        return False
    changed = False
    for m in todo:
        tu = m.get("tool_use_id")
        if not tu:                                 # no id in the hook input: the Agent call whose prompt matches
            for pos, line in _lines_with(data, b'"Agent"'):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                for b in (r.get("message") or {}).get("content") or []:
                    if isinstance(b, dict) and b.get("name") == "Agent" and \
                            sha(str((b.get("input") or {}).get("prompt") or "")) == m.get("prompt_sha"):
                        tu = b.get("id")
            if not tu:
                continue
        for pos, line in _lines_with(data, tu.encode()):
            a = re.search(rb"agentId: (a[0-9a-f]{16})", line) if b'"tool_result"' in line else None
            if a:
                m["agent"], changed = a.group(1).decode(), True
                break
    return changed


def is_live(session, agent, transcript, t=None):
    """design H4 (a), "actively iterating on it": the worker is live
    - from his newest words passed to it (its newest mark) while no report since has gone through, then 30 minutes;
      words about another study do not keep it live;
    - or while its study's section holds a 40-character span of a message he typed in the last 30 minutes (he
      iterates with the main session, which copies his words into the section), ending 30 minutes after it."""
    t = t or now()
    with Lock(session):
        marks = read_json(path(session, "live.json"), [])
        if _resolve(marks, transcript):
            write_json(path(session, "live.json"), marks)
    mine = [m for m in marks if m.get("agent") == agent]
    if mine:
        last = max(m["time"] for m in mine)
        through = any(e["agent"] == agent and e["time"] > last and e["state"] != "held" for e in load(session))
        if not through or t - last <= LIVE_S:
            return True
        with Lock(session):
            write_json(path(session, "live.json"),
                       [m for m in read_json(path(session, "live.json"), []) if m.get("agent") != agent])
    study = study_of(agent, transcript)
    sec = section(study) if study else None
    words = words_log.recent_words(transcript, LIVE_S, t) if sec else []
    return bool(words and has_span(words, sec, short=()))


AT_ONCE = re.compile(r"^- at once: .*$", re.M)


def at_once(agent, transcript):
    """design H4 (b), "I ask for something to be done quickly": the `- at once: "<his words>" (<date>)` line the main
    session wrote into the report's study's section, or None."""
    study = study_of(agent, transcript)
    m = AT_ONCE.search(section(study) or "") if study else None
    return m.group(0) if m else None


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


def release_text(entries):
    head = ("OUTBOX: %d agent report(s) held for the batch are released into this turn; relay what is new to Joaquin "
            "in this reply, then mark them sent with `python3 tools/outbox.py take`." % len(entries))
    parts, used = [head], len(head)
    for e in entries:
        full = "--- [%s] from %s at %s%s\n%s" % (e["id"], e["agent"], iso(e["time"]), " (ROUTINE)" if e["routine"] else "",
                                                  body_text(e["body"]))
        short = "--- [%s] from %s: %s (full: python3 tools/outbox.py show %s)" % (e["id"], e["agent"],
                                                                                  first_line(e["body"]), e["id"])
        pick = full if used + len(full) < CONTEXT_CHARS and not e["routine"] else short
        parts.append(pick)
        used += len(pick)
    return "\n".join(parts)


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
        hold = bool(paused()) or (not broken(session) and not any(is_live(session, a, transcript) or
                                                                  at_once(a, transcript) for a, _ in reports)
                                  and holder_alive(session, transcript))
        ids = [add(session, a, b, "held" if hold else "in context") for a, b in reports]
        if hold:
            return {"decision": "block", "reason": "report(s) %s held for the batch window (python3 tools/outbox.py "
                    "show <id>)" % ", ".join(ids)}
        notes = pop_notices(session)
        return _context("\n".join(notes)) if notes else None
    notes = pop_notices(session)
    if words_log.typed(p):
        with Lock(session):
            es = load(session)
            held = [e for e in es if e["state"] == "held"]
            for e in held:
                e["state"], e["in_context_at"] = "in context", now()
            save(session, es)
        if held:
            notes.append(release_text(held))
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
            add(session, a, b.strip(), "in context", words_log._epoch(r.get("timestamp")))
    st["offset"] = end
    write_json(path(session, "scan.json"), st)


def holder_fact(session, transcript):
    """the holder's turn-end fact (design C5), or None."""
    # held ROUTINE reports need no wake: the holder never exits for them and take marks them sent unprinted
    held = [e for e in load(session) if e["state"] == "held" and (not e["routine"] or not_routine(e, transcript))]
    if paused() or broken(session) or holder_alive(session, transcript):
        return None
    if "DO NOT RESTART" in last_holder_notice(transcript):
        return None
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
def section(study):
    try:
        text = open(STUDIES).read()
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


def study_commits(study, base):
    """the study's commits after `base` (all of the last 30 days when there is none): those touching analysis/<study>/
    or whose subject starts with its name. None when git cannot read the range (base not a commit here)."""
    rng = ["%s..HEAD" % base] if base else ["--since=30.days"]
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


def review_checks(e, study):
    """design C9: the three marks a study's section must carry before its finding goes to Joaquin, each OK or MISSING."""
    sec = section(study) or ""
    out = []
    shas = re.findall(r"code reviewed ([0-9a-f]{7,40})\b", sec)
    if not shas:
        n = study_commits(study, None)
        out.append("code reviewed: MISSING (no `code reviewed <commit>` in the section; %s commit(s) of the study in "
                   "the last 30 days)" % ("?" if n is None else len(n)))
    else:
        best = None
        for s in shas:
            n = study_commits(study, s)
            if n is not None and (best is None or len(n) < len(best[1])):
                best = (s, n)
        if best is None:
            out.append("code reviewed: MISSING (%s is not a commit of this checkout)" % ", ".join(shas))
        elif best[1]:
            out.append("code reviewed: MISSING, %d commit(s) of the study since %s: %s" % (
                len(best[1]), best[0], " ".join(best[1][:8]) + (" ..." if len(best[1]) > 8 else "")))
        else:
            out.append("code reviewed: OK (%s covers its commits)" % best[0])
    words = [_stamp(m) for m in re.findall(r"words-check " + _DAY, sec)]
    day = dt.datetime.fromtimestamp(e["time"], dt.timezone.utc).strftime("%Y-%m-%d")
    after = [t for t, timed in words if (t >= e["time"] if timed else iso(t)[:10] >= day)]
    out.append("words-check: OK" if after else "words-check: MISSING (none dated at or after the report, %s)"
               % iso(e["time"]))
    runs = list(dict.fromkeys(RUN_ID.findall(body_text(e["body"]))))
    if runs:
        out.extend(design_marks(sec, study, runs))
    else:
        out.append("design reviewed: no run named in the report")
        out.append("after the data: no run named in the report")
    return "checks for %s (design C9; a MISSING one is done before this finding goes to Joaquin): %s" % (
        study, " | ".join(out))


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
    write_json(EVENTS_SEEN, {"last_id": max(top, seen or 0), "time": now()})
    out = ["E%d %s %s: %s%s" % (i, k, key[:60], " ".join(m.split())[:240],
                                " (since acked: %s)" % note[:80] if acked else "") for i, k, key, m, acked, note in rows]
    return out[:30] + (["... and %d more: `site events --project FA`" % (len(out) - 30)] if len(out) > 30 else [])


def take(sessions, transcript):
    out, ids, n, studies = [], {}, 0, []
    for s in sessions:
        for e in load(s):
            if e["state"] == "sent":
                continue
            ids.setdefault(s, []).append(e["id"])
            if e["routine"]:
                why = not_routine(e, transcript)
                if not why:
                    continue                      # marked sent below, never printed
                out.append("--- [%s] from %s at %s: ROUTINE, but %s: start a worker for it (design C3)\n%s" % (
                    e["id"], e["agent"], iso(e["time"]), why, body_text(e["body"])))
            elif e["state"] == "in context":
                out.append("--- [%s] from %s at %s, already in your context: %s (full: python3 tools/outbox.py show "
                           "%s)" % (e["id"], e["agent"], iso(e["time"]), first_line(e["body"]), e["id"]))
            else:
                out.append("--- [%s] from %s at %s\n%s" % (e["id"], e["agent"], iso(e["time"]), body_text(e["body"])))
            n += 1
            study = study_of(e["agent"], transcript)
            if study and not e["routine"]:
                out.append(review_checks(e, study))
            if study and study not in studies:
                studies.append(study)
                told = told_lines(section(study))
                if told:
                    out.append("open commitments of %s to Joaquin (design H5; one this report makes due is done or "
                               "told): %s" % (study, " | ".join(told)))
    for s, i in ids.items():
        set_state(s, set(i), "sent")
    head = "OUTBOX: %d report(s) for Joaquin in one message." % n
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
    tail = [] if paused() else ["Restart the holder now: Bash with run_in_background, `python3 tools/batch_timer.py`."]
    return "\n".join([head] + out + [""] + tail)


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
    ap.add_argument("cmd", choices=["take", "show", "unsent", "live", "pause", "supervisor-off"])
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
        print(take(allsess if a.all else [a.session], tr))
    elif a.cmd == "show":
        for s in allsess:
            for e in load(s):
                if e["id"] in a.args:
                    print("--- [%s] from %s at %s, %s\n%s" % (e["id"], e["agent"], iso(e["time"]), e["state"],
                                                            body_text(e["body"])))
    elif a.cmd == "unsent":
        for s in (allsess if a.all else [a.session]):
            for e in load(s):
                if e["state"] != "sent":
                    print("%s [%s] %s from %s at %s: %s" % (s[:8], e["id"], e["state"], e["agent"], iso(e["time"]),
                                                            first_line(e["body"])))
    elif a.cmd == "live":
        marks = read_json(path(a.session, "live.json"), [])
        _resolve(marks, tr)
        for m in marks:
            print("%s via %s at %s: %s" % (m.get("agent") or "?", m.get("tool"), iso(m["time"]),
                                         "live" if m.get("agent") and is_live(a.session, m["agent"], tr) else "ended"))
        if not marks:
            print("no live worker in session %s" % a.session)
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
