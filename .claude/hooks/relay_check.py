#!/usr/bin/env python3
"""Stop hook (main session only): what the main session tells Joaquin rests on a primary source it read, never only on
an agent's report. Joaquin 2026-12-03: "I'm not talking about you fixing this particular instance, do you not
understand that this is an issue that came up hundreds of times??" (14:40 UTC: "30 of the 36 learning-rate searches
... Configs: commit c28d429b5" relayed from a hand-back; the turn's only read printed "6").

For the turn's messages to Joaquin (assistant text starting "Joaquin"), with his quoted words removed:
  - every evidence token (commit hash, run id FA-<site>-<hex8>, event id E<n>, test_* name, file path, number with a
    unit or in scientific notation) must appear in a primary tool result since his last message: the output of Bash,
    Read, Grep or Glob (a Read's own path counts; a path also counts when a primary command names it), never a
    SendMessage/Agent result, a task-notification, hook text, a Bash read of an agent's report (the hand-back
    spool, an agent task's output, a subagent transcript, `plan.py show|brief|handoff`) or a line echoing one (a
    HANDBACK preview in `site events`); his own messages count too, the plotted values (`<base>.data.json`, written
    by plot_style.save) of a figure the window read or sent, and the CLAUDE.md files for a token verbatim;
  - every sentence asserting an outcome (fixed, tested, passes, committed, pushed, launched, submitted, running,
    finished, done, shows, is <number>) carries at least one such token found there, or else a read of its kind
    (run state: a live read of this turn; committed: git; tested or fixed: a test run or git; shows: any read).
Refusal (exit 2) names the token or sentence. Subagents are not covered. Registered through notchecked_check.py's
Stop entry (its condition "relay": disabled.json "notchecked_check.py:relay" turns it off). Fails open on unreadable input."""
import json, os, re, sys

NOT_HIS = ("Stop hook feedback", "<task-notification>", "Another Claude session", "This session is being continued",
           "[Request interrupted", "Goal check-in", "<local-command", "<command-name>", "[Your previous response",
           "[Usage limit", "[Earlier usage", "<system-reminder>", "Caveat:")
RULES = ("~/work/CLAUDE.md", "~/work/FA/CLAUDE.md")
# reads count from his WINDOW-th last message: a value read in the exchange before his last message may be repeated
WINDOW = 2
PRIMARY = {"Bash", "Read", "Grep", "Glob"}
# a Bash read of an agent's own report is not a source
ECHO = re.compile(r"\bHANDBACK\b|hand-back from|<agent-message", re.I)
REPORT_READ = re.compile(r"ccorch/spool|/tasks/a[0-9a-f]{16}|subagents/agent-|plan\.py\s+(?:show|brief|handoff)")

RUN = r"\bFA-[a-z]+-[0-9a-f]{8}\b"
EVENT = r"\bE\d{3,6}\b"
HASH = r"(?<![\w-])(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{7,40}(?![\w-])"
TEST = r"\btest_\w+"
PATH = r"(?<![\w/.~-])[~.]?[\w.-]*(?:/[\w.*-]+)+\.[A-Za-z]\w*|(?<=`)[~.]?[\w.-]*(?:/[\w.*-]+)+/?(?=`)"
UNIT = r"(?:GPU-h|GPU h|GPU-hours?|hours?|h|min|ms|s|GB|MB|TB|kB|%)"
NUM = (r"(?<![\w.^-])\d+(?:\.\d+)?(?:\s?(?:[eE][-+]?\d+|[×x]\s?10\^?[-−⁻]?[\d⁰¹²³⁴⁵⁶⁷⁸⁹]+))"
       r"|(?<![\w.^-])\d+(?:\.\d+)?\s?" + UNIT + r"(?![\w])")
TOKEN = re.compile("|".join("(%s)" % p for p in (RUN, EVENT, HASH, TEST, PATH, NUM)))
# an outcome verb and the kind of primary read that can back it when the sentence names no token
_LIVE = r"\bsite\s+(?:runs|poll|logs|status|items|events)\b|squeue|condor_q|watchdog\.py|runs\.db"
_GIT = r"\bgit\s+(?:log|show|status|diff|branch|commit|push|merge|rev-parse)\b"
_TEST = r"pytest|\btests?/|\btest_\w+|" + _GIT
# kind 0 (run state) must be read in this turn (CLAUDE.md: a run's state is read in that turn)
KINDS = [(r"launched|submitted|(?:is|are|still|now|been|being)\s+(?:running|queued|driven)|running (?:on|now)|"
          r"in the queue|(?:is|are|was|were|been|has|have|had|just)\s+(?:done|finished|ended)|(?:finished|ended) (?:at|in|on)", _LIVE + "|" + _GIT),
         (r"committed|pushed|merged", _GIT),
         (r"tested|pass(?:es|ed)", _TEST),
         (r"(?:is|are|was|were|been|now|I|we|has|have|'s)\s+fixed", _TEST),
         (r"shows?|showed|(?:is|are|was|were|comes? to|came to)\s+(?:about\s+|~)?\d", r".")]
OUTCOME = [(re.compile(r"\b(?:%s)\b" % v, re.I), re.compile(k)) for v, k in KINDS]
# a tokenless sentence about text the turn read: its distinctive words (identifier_with_underscore, file.py, CamelCase,
# line NNNN, a 3+ digit number) found in the reads back it (a paraphrase of read text passes)
DISTINCT = re.compile(r"\b\w+_\w+\b|\b\w+\.(?:py|yaml|tex|sh|json)\b|\b[A-Za-z]*[a-z][A-Z]\w*|\bline \d{3,}|\b\d{3,}\b")
CHECKED = re.compile(r"\bchecked\b[^.]*\bagainst the (?:code|source)\b", re.I)
HEADER = re.compile(r"^\W*\*\*[^*]{0,60}\*\*\W*$")
# a promise or a condition claims nothing yet
NOT_YET = re.compile(r"\b(?:will|would|to be|going to|once|when|if|after|until|as soon as|whether|before)\b"
                     r"[^,;:.]*$", re.I)
SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻−", "0123456789--")
# a sentence retracting a figure as unverified clears that token in the turn's earlier messages
RETRACT = re.compile(r"agent'?s report|not from anything I read|unverified|not checked", re.I)
MSG = ("relay_check: %s is only in an agent's report: read its source (git show, site runs, the file, the test run) "
       "before saying it")


def _text(c):
    if isinstance(c, str):
        return c
    return " ".join(x.get("text", "") if x.get("type") == "text" else _text(x.get("content")) if
                    x.get("type") == "tool_result" else "" for x in c or [] if isinstance(x, dict))


def _his(r):
    if r.get("type") != "user" or r.get("isSidechain") or r.get("isMeta"):
        return False
    c = (r.get("message") or {}).get("content")
    if isinstance(c, list) and any(isinstance(x, dict) and x.get("type") == "tool_result" for x in c):
        return False
    t = _text(c).lstrip()
    return bool(t) and not t.startswith(NOT_HIS)


def _turn_start(records):
    """index of the record that opened the turn: the last user record that is not a tool result or Stop feedback."""
    for i in range(len(records) - 1, -1, -1):
        r = records[i]
        if r.get("type") != "user" or r.get("isSidechain"):
            continue
        c = (r.get("message") or {}).get("content")
        if isinstance(c, list) and any(isinstance(x, dict) and x.get("type") == "tool_result" for x in c):
            continue
        if _text(c).lstrip().startswith("Stop hook feedback"):
            continue
        return i
    return 0


def evidence(records):
    """(text of primary reads and his messages since his WINDOW-th last message, text of primary commands' inputs
    there, the same inputs of this turn only, the rules' text)."""
    his = [i for i, r in enumerate(records) if _his(r)]
    start = his[-WINDOW] if len(his) >= WINDOW else 0
    turn = _turn_start(records)
    uses, reads, cmds, now, figs = {}, [], [], [], []
    for k, r in enumerate(records[start:], start):
        c = (r.get("message") or {}).get("content")
        if _his(r):
            reads.append(_text(c))
        if not isinstance(c, list):
            continue
        for x in c:
            if not isinstance(x, dict):
                continue
            if x.get("type") == "tool_use" and r.get("type") == "assistant":
                inp = json.dumps(x.get("input") or {})
                figs += _figures(x)
                if x.get("name") in ("SendMessage", "Agent", "Task"):    # what the main session itself wrote to an agent is its own
                    reads.append(json.dumps(x.get("input") or {}, ensure_ascii=False))
                if x.get("name") in PRIMARY and not REPORT_READ.search(inp):
                    uses[x.get("id")] = x
                    cmds.append(inp)
                    if k >= turn:
                        now.append(inp)
            elif x.get("type") == "tool_result" and x.get("tool_use_id") in uses and not x.get("is_error"):
                u = uses[x["tool_use_id"]]
                reads.append(_read(x.get("content")))
                if u.get("name") == "Read":
                    reads.append((u.get("input") or {}).get("file_path", ""))
    for f in dict.fromkeys(figs):     # the plotted values of a figure the window read or sent
        try:
            reads.append(open(re.sub(r"\.(?:png|pdf)$", ".data.json", f)).read())
        except OSError:
            pass
    rules = []
    for f in RULES:
        try:
            rules.append(open(os.path.expanduser(f)).read())
        except OSError:
            pass
    j = lambda xs: "\n".join(xs).replace("\\/", "/")     # noqa: E731
    return "\n".join(reads), j(cmds), j(now), "\n".join(rules)


def _figures(use):
    """the figure files a Read or a SendUserFile call opens or sends."""
    inp = use.get("input") or {}
    fs = [inp.get("file_path")] if use.get("name") == "Read" else \
        inp.get("files") or [] if "SendUserFile" in (use.get("name") or "") else []
    return [f for f in fs if isinstance(f, str) and re.search(r"\.(?:png|pdf)$", f)]


def _read(c):
    """a tool result's text without what echoes an agent's report (a hand-back's preview in `site events`/`digest`)
    or Read's line numbers."""
    return "\n".join(re.sub(r"^\s*\d+\t", "", ln) for ln in _text(c).splitlines() if not ECHO.search(ln))


def _num(s):
    """(value, half width of its last written digit) of a number token, None when it is not one."""
    s = s.translate(SUP).replace(" ", "")
    m = re.match(r"(\d+(?:\.(\d+))?)(?:(?:[eE]|[×x]10\^?)([-+]?\d+))?", s)
    if not m:
        return None
    exp = int(m.group(3) or 0)
    return float(m.group(1)) * 10 ** exp, 0.5 * 10 ** (exp - len(m.group(2) or ""))


_READ_NUMS = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def found(tok, reads, cmds, nums=None):
    if tok in reads:
        return True
    if re.fullmatch(NUM, tok):
        v = _num(tok)
        if v is None:
            return False
        vals = nums if nums is not None else [float(x) for x in _READ_NUMS.findall(reads)]
        return any(abs(x - v[0]) <= v[1] * 1.0001 for x in vals)
    if "/" in tok:
        p = re.sub(r"^(?:~|/home/\w+)/work/FA/|^\./", "", tok.rstrip("/"))
        if "*" in p:
            rx = re.compile(re.escape(p).replace(r"\*", r"[^\s/'\"]*"))
            return bool(rx.search(reads) or rx.search(cmds))
        base = p.rsplit("/", 1)[-1]
        return any(x in reads or x in cmds for x in (p, base))
    return False


def _sentences(text):
    text = re.sub(r"\"[^\"\n]*\"|“[^”]*”", "", text)   # his words quoted are not our claims
    for s in re.split(r"(?<=[.!?])\s+(?=[A-Z*(`\-])|\n+", text):
        if s.strip():
            yield s.strip()


def refusals(records, msgs=None):
    """the refusal reasons for the turn's messages to Joaquin (msgs overrides them), [] when all are backed."""
    if msgs is None:    # every text block of the turn from its first "Joaquin" one (a message split by a tool call)
        msgs = []
        for r in records[_turn_start(records):]:
            c = (r.get("message") or {}).get("content")
            if r.get("type") == "assistant" and isinstance(c, list):
                msgs += [x["text"] for x in c if isinstance(x, dict) and x.get("type") == "text"
                         and (msgs or x.get("text", "").lstrip().startswith("Joaquin"))]
    if not msgs:
        return []
    reads, cmds, now, rules = evidence(records)
    nums = [float(x) for x in _READ_NUMS.findall(reads)]
    out = []
    retracted = [{m.group(0) for s in _sentences(t) if RETRACT.search(s) for m in TOKEN.finditer(s)} for t in msgs]
    quoted = [[q.lower() for q in re.findall(r"\"([^\"\n]{8,})\"|“([^”]{8,})”|'([^'\n]{8,})'", t) for q in q if q]
               if RETRACT.search(t) else [] for t in msgs]    # fragments a retracting message quotes
    for i, t in enumerate(msgs):
        later = set().union(*retracted[i + 1:])
        cleared = [q for qs in quoted[i + 1:] for q in qs]
        for s in _sentences(t):
            toks = [m.group(0) for m in TOKEN.finditer(s)]
            if RETRACT.search(s) or any(q in s.lower() for q in cleared):
                toks = []
                if not RETRACT.search(s):
                    continue    # a sentence claim quoted in a later retraction
            toks = [x for x in toks if x not in later]
            ok = [x for x in toks if x in rules or found(x, reads, cmds, nums)]
            out += ["'%s'" % x for x in toks if x not in ok]
            if toks or s.rstrip().endswith("?") or HEADER.match(s):
                continue
            for n, (v, kind) in enumerate(OUTCOME):
                m = v.search(s)
                if m and not NOT_YET.search(s[:m.start()]) and not kind.search(now if n == 0 else cmds):
                    if n and (CHECKED.search(s) and reads.strip() or
                              (n == 4 or (n == 3 and s[m.end():].lstrip().startswith("by "))) and    # "shows"; "fixed by the cards" is no fix claim
                              any(d.group(0) in reads for d in DISTINCT.finditer(s))):
                        break
                    out.append("the claim '%s'" % s[:160])
                    break
    return list(dict.fromkeys(out))


def check(inp):
    """the refusal text for a Stop hook input, None when it passes (or is a subagent's, or unreadable)."""
    try:
        if inp.get("agent_id") or inp.get("agent_type"):
            return None
        import stop_conditions as sc
        path = inp.get("transcript_path") or ""
        recs = sc._tail_records(path, 16 << 20)
        if not any(_his(r) for r in recs):
            recs = sc._tail_records(path, 64 << 20)
        bad = refusals(recs)
    except Exception:       # noqa: BLE001
        return None
    return MSG % ", ".join(bad[:6]) if bad else None


def main():
    try:
        why = check(json.load(sys.stdin))
    except ValueError:
        return 0
    if why:
        print(why, file=sys.stderr)
        return 2
    return 0


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # stop_conditions, beside it

if __name__ == "__main__":
    sys.exit(main())
