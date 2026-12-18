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

    python3 tools/outbox.py take [--all]       the window message: every unsent report once, then the open questions;
                                               marks them sent (--all: every session's, after a restart)
    python3 tools/outbox.py show <id>...       entries in full
    python3 tools/outbox.py unsent [--all]     one line per unsent report (for the session-start index)
    python3 tools/outbox.py live               the live workers of this session and why
    python3 tools/outbox.py pause "<his words>" | --lift | (nothing: show)

The hook (.claude/hooks/outbox_hook.py) calls prompt(), live_pre() and stop() from here. OUTBOX_DIR, OUTBOX_PAUSE,
OUTBOX_RUNS_DB, OUTBOX_STUDIES, OUTBOX_QUESTIONS_CMD and OUTBOX_NOTICES override paths (tests). The session is
$CLAUDE_CODE_SESSION_ID unless --session is given."""
import argparse, datetime as dt, fcntl, glob, hashlib, json, os, re, shlex, sqlite3, subprocess, sys, time

ROOT = os.environ.get("CLAUDE_PROJECT_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
import words_log  # noqa: E402

DIR = os.environ.get("OUTBOX_DIR") or os.path.join(ROOT, ".claude", "outbox")
PAUSE = os.environ.get("OUTBOX_PAUSE") or os.path.join(ROOT, ".claude", "pause")
RUNS_DB = os.environ.get("OUTBOX_RUNS_DB") or os.path.expanduser("~/.local/share/ccorch/runs.db")
STUDIES = os.environ.get("OUTBOX_STUDIES") or os.path.join(ROOT, "STUDIES.md")
QUESTIONS_CMD = os.environ.get("OUTBOX_QUESTIONS_CMD") or "python3 %s --questions" % shlex.quote(
    os.path.join(ROOT, "tools", "studies_index.py"))
# the dispatcher's lines for Joaquin (a check switched off and back on): the project's and the user-level copy's
NOTICES = (os.environ.get("OUTBOX_NOTICES") or "%s:%s" % (os.path.join(ROOT, ".claude", "hooks", "notices.pending"),
           os.path.expanduser("~/.claude/hooks/notices.pending"))).split(":")
WINDOW_S = 600            # the batch window: the holder exits when the oldest held report is this old
LIVE_S = 1800             # live ends 30 minutes after his last message, once its next report went through
SPAN = 40                 # a verbatim span of his words this long marks a worker live
FRESH_S = 900             # a notice that a report was delivered: the report came within this (notification_absorb)
CONTEXT_CHARS = 9000      # the harness turns an additionalContext over 10,000 chars into a preview
ENDED = ("COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL",
         "DEADLINE", "REMOVED")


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
    """[{tool_use_id, task, pos, ended, output_file}] for each Bash run_in_background whose command holds `needle`,
    read from the transcript: launched = its result says "Command running in background with ID"; ended = a
    task-notification naming its tool-use id came after."""
    try:
        data = open(transcript, "rb").read()
    except (OSError, TypeError):
        return []
    out, seen = [], set()
    for pos, line in _lines_with(data, needle.encode()):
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
            rec = {"tool_use_id": tu, "task": None, "pos": pos, "ended": False, "output_file": None}
            for p2, l2 in _lines_with(data[pos:], tu.encode()):
                m = re.search(rb"Command running in background with ID: (\w+)", l2)
                if m and b'"tool_result"' in l2:
                    rec["task"] = m.group(1).decode()
                    break
            if not rec["task"]:
                continue                      # refused or failed: never launched
            for p3, l3 in _lines_with(data[pos:], ("<tool-use-id>%s</tool-use-id>" % tu).encode()):
                rec["ended"] = True
                m = re.search(rb"<tool-use-id>" + re.escape(tu.encode()) + rb"</tool-use-id>\s*<output-file>([^<]+)"
                              rb"</output-file>", l3.replace(b"\\n", b"\n"))
                rec["output_file"] = m.group(1).decode() if m else rec["output_file"]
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
    t = t or now()
    with Lock(session):
        marks = read_json(path(session, "live.json"), [])
        if _resolve(marks, transcript):
            write_json(path(session, "live.json"), marks)
    mine = [m for m in marks if m.get("agent") == agent]
    if not mine:
        return False
    last = words_log.last_human_time(transcript) or max(m["time"] for m in mine)
    through = any(e["agent"] == agent and e["time"] > last and e["state"] != "held" for e in load(session))
    if through and t - last > LIVE_S:
        with Lock(session):
            write_json(path(session, "live.json"),
                       [m for m in read_json(path(session, "live.json"), []) if m.get("agent") != agent])
        return False
    return True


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
    return ["Tell Joaquin in one line in your next message: " + l for l in lines]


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
        hold = bool(paused()) or (not broken(session) and not any(is_live(session, a, transcript) for a, _ in reports)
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


def stop(inp):
    """(exit code, message) for the turn-end holder check: held reports and no holder running refuses."""
    if inp.get("agent_id"):
        return 0, ""
    session, transcript = inp.get("session_id") or "?", inp.get("transcript_path")
    if transcript:
        scan_queued(session, transcript)
    # held ROUTINE reports need no wake: the holder never exits for them and take marks them sent unprinted
    held = [e for e in load(session) if e["state"] == "held" and (not e["routine"] or not_routine(e, transcript))]
    if paused() or broken(session) or holder_alive(session, transcript):
        return 0, ""
    if "DO NOT RESTART" in last_holder_notice(transcript):
        return 0, ""
    if not held:
        # the holder runs all the time (design C5): one refusal per turn, cleared by one command
        turn = str(words_log.turn_start_uuid(transcript))
        sp = path(session, "hcheck")
        try:
            if open(sp).read().strip() == turn:
                return 0, ""
        except OSError:
            pass
        os.makedirs(DIR, exist_ok=True)
        open(sp, "w").write(turn)
        return 2, ("OUTBOX: no batch holder runs in this session, so the next reports would each start a turn of "
                   "their own. Start it: Bash with run_in_background, `python3 tools/batch_timer.py`.")
    return 2, ("OUTBOX: %d report(s) are held for the batch and no batch holder is running, so nothing would wake this "
               "session to send them. Start it now: Bash with run_in_background, `python3 tools/batch_timer.py`; or "
               "send them now: `python3 tools/outbox.py take`." % len(held))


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
    subjects = _git("log", "--format=%h %s", *rng)
    if by_path is None or subjects is None:
        return None
    named = [l.split(" ", 1)[0] for l in subjects.splitlines()
             if re.match(r"%s\b" % re.escape(study), l.split(" ", 1)[-1])]
    return list(dict.fromkeys(by_path.split() + named))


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
        designs = [_stamp(m)[0] for m in re.findall(r"design reviewed " + _DAY, sec)]
        sub = run_submitted(runs)
        unknown = [r for r in runs if not sub.get(r)]
        bad = [r for r in runs if sub.get(r) and not any(iso(d)[:10] <= iso(sub[r])[:10] for d in designs)]
        msg = "design reviewed: " + ("OK for its %d run(s)" % len(runs) if not bad else
                                     "MISSING for %s (no design reviewed on or before submission)" % ", ".join(bad))
        if unknown:
            msg += "; not in the run registry: %s" % ", ".join(unknown)
        out.append(msg)
    else:
        out.append("design reviewed: no run named in the report")
    return "checks for %s (design C9; a MISSING one is done before this finding goes to Joaquin): %s" % (
        study, " | ".join(out))


def questions():
    try:
        r = subprocess.run(QUESTIONS_CMD, shell=True, capture_output=True, text=True, timeout=60, cwd=ROOT)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.rstrip()
        return "(the open-question list could not be printed: %s)" % (r.stderr or r.stdout).strip()[-200:]
    except Exception as e:
        return "(the open-question list could not be printed: %r)" % (e,)


def take(sessions, transcript):
    out, ids = [], {}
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
            if not e["routine"]:
                study = study_of(e["agent"], transcript)
                if study:
                    out.append(review_checks(e, study))
    for s, i in ids.items():
        set_state(s, set(i), "sent")
    head = "OUTBOX: %d report(s) for Joaquin in one message." % len(out)
    tail = [] if paused() else ["Restart the holder now: Bash with run_in_background, `python3 tools/batch_timer.py`."]
    return "\n".join([head] + out + ["", "Open questions (end the message with this list, marker line included):",
                                     questions(), ""] + tail)


def transcript_of(session):
    return next(iter(glob.glob(os.path.expanduser("~/.claude/projects/*/%s.jsonl" % session))), None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["take", "show", "unsent", "live", "pause"])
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
