#!/usr/bin/env python3
"""Joaquin's words log (design C1, plan/design_2026-12.txt): every message he types is appended to plan/joaquin_log.txt
(gitignored), with its time, the session, and the last 1,500 characters of the main session's message it replies to.

    words_log.py prompt     UserPromptSubmit: logs the typed prompt, then scans the transcript as `stop` does
    words_log.py stop       Stop: scans the transcript from where the last scan ended for messages of human origin
                            (a message typed while a turn runs arrives as a queued command, and UserPromptSubmit is not
                            known to fire for those) and logs any not logged yet; then, once per turn, puts the reply's
                            unrecorded "I'll ..." lines into notices.pending as a note (design H5; never refuses)

Only prompts with no agent_id are logged; notifications, agent reports and system frames are skipped by the prefixes
reply_check skips. A record is human when the transcript says so (origin.kind "human"). Dedupe: the prompt id, else the
same text in the same session within 5 minutes. Appends take a lock (two sessions at once). Never blocks: any error
exits 0 with a note on stderr.

The transcript readers here (human_records, turn_start_words, last_human_time) and the log readers (entries,
recent_words_of_log, span_in_log: are these his recent words, are recorded words still his) are shared with
tools/outbox.py, tools/hook_incident.py and tools/studies_index.py. WORDS_LOG, OUTBOX_STUDIES and OUTBOX_NOTICES
override the paths (tests)."""
import datetime as dt, fcntl, hashlib, json, os, re, sys, time

ROOT = os.environ.get("CLAUDE_PROJECT_DIR") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOG = os.environ.get("WORDS_LOG") or os.path.join(ROOT, "plan", "joaquin_log.txt")
SKIP = ("<system-reminder", "[SYSTEM NOTIFICATION", "Stop hook feedback", "<task-notification", "<command-",
        "<local-command", "Caveat:", "Goal check-in", "[Request interrupted", "Another Claude session sent",
        "<agent-message")          # reply_check.SKIP, plus the bare agent message the hook receives
ANSWER_CHARS = 1500
DEDUPE_S = 300
TAIL = 8 << 20                     # bytes of transcript read when no scan offset is known


def text_of(c):
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
    return ""


def typed(text):
    t = (text or "").lstrip()
    return bool(t) and not t.startswith(SKIP)


def _iso(ts=None):
    return dt.datetime.fromtimestamp(ts if ts is not None else time.time(), dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _epoch(iso):
    try:
        return dt.datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()
    except (ValueError, AttributeError):
        return None


def records(path, offset=0):
    """(end offset, [parsed records]) of the transcript from offset; a partial last line is left for the next read."""
    out = []
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            if offset > size:
                offset = 0
            f.seek(offset)
            data = f.read()
    except (OSError, TypeError):
        return offset, out
    cut = data.rfind(b"\n") + 1
    for line in data[:cut].splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return offset + cut, out


def tail_records(path, size=TAIL):
    try:
        n = os.path.getsize(path)
    except (OSError, TypeError):
        return []
    start = max(0, n - size)
    if start:
        with open(path, "rb") as f:
            f.seek(start)
            start += len(f.readline())  # to the next line start
    return records(path, start)[1]


def classify(r):
    """('human', text, key, ts) / ('start', None, ...) for another turn-starting record / ('assistant', text) / None."""
    t = r.get("type")
    if t == "assistant":
        return ("assistant", text_of((r.get("message") or {}).get("content")).strip(), None, None)
    if t == "attachment":
        a = r.get("attachment") or {}
        if a.get("type") != "queued_command":
            return None
        p = a.get("prompt")
        p = p if isinstance(p, str) else text_of(p)
        if (a.get("origin") or {}).get("kind") == "human" and typed(p):
            return ("queued", p.strip(), r.get("uuid") or a.get("source_uuid"), a.get("timestamp") or r.get("timestamp"))
        return None
    if t != "user" or r.get("isMeta") or r.get("isCompactSummary") or r.get("toolUseResult") is not None:
        return None
    c = (r.get("message") or {}).get("content")
    if isinstance(c, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in c):
        return None
    txt = text_of(c).strip()
    if (r.get("origin") or {}).get("kind") == "human" and typed(txt):
        return ("human", txt, r.get("promptId") or r.get("uuid"), r.get("timestamp"))
    return ("start", txt, None, r.get("timestamp"))


class Walk:
    """Walks records keeping the main session's last message (the text it replies to)."""

    def __init__(self, last=""):
        self.cur, self.last = [], last

    def answered(self):
        return ("\n\n".join(self.cur) or self.last)[-ANSWER_CHARS:]

    def feed(self, r):
        k = classify(r)
        if not k:
            return None
        if k[0] == "assistant":
            if k[1]:
                self.cur.append(k[1])
            return None
        ans = self.answered()
        if k[0] in ("human", "start"):           # a turn starts: the previous turn's text is "my last message"
            if self.cur:
                self.last = "\n\n".join(self.cur)[-ANSWER_CHARS:]
            self.cur = []
        if k[0] == "start":
            return None
        return {"kind": "typed" if k[0] == "human" else "queued", "text": k[1], "key": k[2], "time": k[3], "answers": ans}


def human_records(path, offset=0, last=""):
    """(end offset, last reply text, [human messages from offset])."""
    end, recs = records(path, offset)
    w = Walk(last)
    msgs = [m for m in (w.feed(r) for r in recs) if m]
    if w.cur:
        w.last = "\n\n".join(w.cur)[-ANSWER_CHARS:]
    return end, w.last, msgs


def turn_start_words(path):
    """The texts Joaquin typed in the current turn: the turn's prompt when it is his, and every message of his queued
    after it (a fact of the transcript: origin.kind "human")."""
    words = []
    for r in tail_records(path):
        k = classify(r)
        if not k or k[0] == "assistant":
            continue
        if k[0] in ("human", "start"):
            words = []
        if k[0] in ("human", "queued"):
            words.append(k[1])
    return words


def recent_words(path, seconds, t=None):
    """the texts Joaquin typed in the last `seconds` (by the transcript's timestamps)."""
    t = t or time.time()
    out = []
    for r in tail_records(path):
        k = classify(r)
        if k and k[0] in ("human", "queued") and (_epoch(k[3]) or 0) >= t - seconds:
            out.append(k[1])
    return out


def turn_start_uuid(path):
    """the uuid of the record that started the current turn, or None."""
    u = None
    for r in tail_records(path):
        k = classify(r)
        if k and k[0] in ("human", "start"):
            u = r.get("uuid")
    return u


def last_human_time(path):
    """epoch of Joaquin's last message in the transcript tail, or None."""
    t = None
    for r in tail_records(path):
        k = classify(r)
        if k and k[0] in ("human", "queued"):
            t = _epoch(k[3]) or t
    return t


# ------------------------------------------------------------------ reading the log back (design H2, H3)
HEAD = re.compile(r"(?m)^==== (\S+) \| session \S+ \| \w+ \| key (\S+)\n")
RECENT_S = 1800
SPAN_MIN = 40


def _norm(s):
    return " ".join((s or "").split())


def entries(log=None):
    """[(epoch, key or None, his text)] of the log, in file order."""
    try:
        text = open(log or LOG, errors="replace").read()
    except OSError:
        return []
    heads = list(HEAD.finditer(text))
    out = []
    for i, m in enumerate(heads):
        body = text[m.end():heads[i + 1].start() if i + 1 < len(heads) else len(text)]
        his = body.split("\n-- Joaquin:\n", 1)
        if len(his) == 2:
            out.append((_epoch(m.group(1)) or 0, None if m.group(2) == "-" else m.group(2), his[1].strip()))
    return out


def recent_words_of_log(words, t=None, log=None):
    """(entry key, span) when `words` are his, typed in the last 30 minutes: 40 characters or more found verbatim
    (whitespace runs as one space) in a log entry whose time is within 30 minutes; a shorter text only as the whole
    newest entry, under 30 minutes old. Else None: a "Yes" from days ago switches nothing off."""
    t = t or time.time()
    w, es = _norm(words), entries(log)
    if not w or not es:
        return None
    if len(w) >= SPAN_MIN:
        for ts, key, his in reversed(es):
            if t - ts <= RECENT_S and w in _norm(his):
                return key or "-", w
        return None
    ts, key, his = es[-1]
    return (key or "-", w) if t - ts <= RECENT_S and _norm(his) == w else None


def span_in_log(span, key=None, log=None):
    """the recorded span is still found in the log: in the entry of that key when it has one, else in any entry (a
    short span only as a whole entry). A record written by hand, with words he never typed, fails."""
    s = _norm(span)
    if not s:
        return False
    for ts, k, his in entries(log):
        if key not in (None, "-") and k != key:
            continue
        h = _norm(his)
        if (s in h) if len(s) >= SPAN_MIN else (h == s):
            return True
    return False


# ------------------------------------------------------------------ the main session's commitments (design H5)
COMMIT = re.compile(r"\b(?:I'll|I will|I'm going to|[Nn]ext I)\b")
STUDIES = os.environ.get("OUTBOX_STUDIES") or os.path.join(ROOT, "STUDIES.md")
NOTICES = os.environ.get("OUTBOX_NOTICES", "").split(":")[0] or os.path.join(ROOT, ".claude", "hooks", "notices.pending")
NOTE_HEAD = "said, not in a section: "
# the next step a commitment becomes (CLAUDE.md, How work runs, holds this text; tests/test_words_outbox.py checks it)
COMMIT_FORMAT = '- [n] <what> (ready | waits on ...) told Joaquin <date>: "<the sentence as sent>"'


def unrecorded_commitments(reply, studies_text):
    """the reply's lines that say what the main session will do and have no 40-character span (or the whole line) in
    STUDIES.md. A note, never a block: about half of such lines are quotes or talk about the rule (design H5)."""
    st = _norm(studies_text)
    out = []
    for line in reply.splitlines():
        l = _norm(line.strip(" -*>#"))
        if not l or not COMMIT.search(l):
            continue
        if len(l) <= SPAN_MIN:
            if l in st:
                continue
        elif any(l[i:i + SPAN_MIN] in st for i in range(0, len(l) - SPAN_MIN + 1)):
            continue
        out.append(l)
    return out


def commitments_note(transcript, ss):
    """Stop, main session: the turn's reply to Joaquin (it starts "Joaquin") is checked once per turn; unrecorded lines
    go to notices.pending as one note (tools/outbox.py pops it on a report that goes through, a typed message or take)."""
    start, texts = None, []
    for r in tail_records(transcript):
        k = classify(r)
        if not k:
            continue
        if k[0] in ("human", "start"):
            start, texts = r.get("uuid"), []
        elif k[0] == "assistant" and k[1]:
            texts.append(k[1])
    reply = "\n\n".join(texts)
    if not start or ss.get("commit_turn") == start or not reply.lstrip().startswith("Joaquin"):
        return 0
    try:
        studies = open(STUDIES, errors="replace").read()
    except OSError:
        studies = ""
    lines = unrecorded_commitments(reply, studies)
    ss["commit_turn"] = start
    if not lines:
        return 0
    with open(NOTICES + ".lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        with open(NOTICES, "a") as f:
            f.write(NOTE_HEAD + " | ".join(x[:300] for x in lines) + "\n")
    return len(lines)


# ------------------------------------------------------------------ the log
def _lock():
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    f = open(LOG + ".lock", "a")
    fcntl.flock(f, fcntl.LOCK_EX)
    return f


def _state():
    try:
        return json.load(open(LOG + ".state.json"))
    except (OSError, ValueError):
        return {}


def _save_state(st):
    tmp = LOG + ".state.json.tmp%d" % os.getpid()
    json.dump(st, open(tmp, "w"))
    os.replace(tmp, LOG + ".state.json")


def _sha(s):
    return hashlib.sha1(s.encode("utf-8", "replace")).hexdigest()[:16]


def _seen(ss, m, ts):
    if m.get("key") and m["key"] in ss.get("keys", []):
        return True
    h = _sha(m["text"])
    return any(h == x[0] and abs(ts - x[1]) <= DEDUPE_S for x in ss.get("texts", []))


def _append(session, m, ss):
    ts = _epoch(m.get("time")) or time.time()
    if _seen(ss, m, ts):
        return False
    with open(LOG, "a") as f:
        f.write("==== %s | session %s | %s | key %s\n-- answers (last %d characters of the message before it):\n%s\n"
                "-- Joaquin:\n%s\n\n" % (_iso(ts), session, m["kind"], m.get("key") or "-", ANSWER_CHARS,
                                         m.get("answers") or "(none)", m["text"]))
    if m.get("key"):
        ss["keys"] = (ss.get("keys", []) + [m["key"]])[-300:]
    ss["texts"] = (ss.get("texts", []) + [[_sha(m["text"]), ts]])[-300:]
    return True


def scan(session, transcript, ss):
    if not transcript:
        return 0
    off = ss.get("offset")
    if off is None:                       # first run in this session: only the tail
        try:
            off = max(0, os.path.getsize(transcript) - TAIL)
            if off:
                with open(transcript, "rb") as f:
                    f.seek(off)
                    off += len(f.readline())
        except OSError:
            return 0
    end, last, msgs = human_records(transcript, off, ss.get("last", ""))
    n = sum(_append(session, m, ss) for m in msgs)
    ss["offset"], ss["last"] = end, last
    return n


def run(mode, inp):
    if inp.get("agent_id"):
        return 0
    session = inp.get("session_id") or "?"
    transcript = inp.get("transcript_path")
    lk = _lock()
    try:
        st = _state()
        ss = st.setdefault(session, {})
        if mode == "prompt":
            p = str(inp.get("prompt") or "")
            if typed(p):
                ans = Walk()
                for r in tail_records(transcript) if transcript else []:
                    ans.feed(r)
                _append(session, {"kind": "typed", "text": p.strip(), "key": inp.get("prompt_id"),
                                  "time": _iso(), "answers": ans.answered()}, ss)
        scan(session, transcript, ss)
        if mode == "stop" and transcript:
            try:
                commitments_note(transcript, ss)
            except Exception as e:      # a note never blocks, and never stops the log
                print("words_log.py: commitments note: %r" % (e,), file=sys.stderr)
        _save_state(st)
    finally:
        lk.close()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run(sys.argv[1] if len(sys.argv) > 1 else "prompt", json.load(sys.stdin)))
    except Exception as e:                # never block on our own error
        print("words_log.py: %r" % (e,), file=sys.stderr)
        sys.exit(0)
