#!/usr/bin/env python3
"""Stop (main session): a reply that asks Joaquin something carries the open-question list (design C6).

A reply (every text block the main session wrote since the turn's prompt) with a line ending in "?", or a "Questions"
heading, must hold the marker line of the current open-question list: the last non-empty line that
`python3 tools/studies_index.py --questions` prints now (it holds a hash of the open-question set, so a pasted old list
fails). If it does not, the turn is refused once per turn; a turn already refused by this check ends. The list tool
failing, or printing nothing, lets the turn end (no fact to block on). QUESTION_CHECK_CMD and QUESTION_CHECK_STATE
override the command and the state directory (tests). An error of its own exits 0."""
import json, os, re, subprocess, sys

ROOT = os.environ.get("CLAUDE_PROJECT_DIR") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import words_log  # noqa: E402

CMD = os.environ.get("QUESTION_CHECK_CMD") or "python3 tools/studies_index.py --questions"
STATE = os.environ.get("QUESTION_CHECK_STATE") or os.path.join(ROOT, ".claude", "outbox")
HEADING = re.compile(r"^\s*(?:#+\s*|\*\*)?(?:open\s+)?questions?\b", re.I)


def reply_of(transcript):
    """(the turn's start uuid, the text the main session wrote since it)."""
    start, texts = None, []
    for r in words_log.tail_records(transcript):
        k = words_log.classify(r)
        if not k:
            continue
        if k[0] in ("human", "start"):
            start, texts = r.get("uuid"), []
        elif k[0] == "assistant" and k[1]:
            texts.append(k[1])
    return start, "\n\n".join(texts)


def asks(reply):
    for line in reply.splitlines():
        if line.rstrip().endswith("?") or HEADING.match(line):
            return line.strip()
    return None


def marker():
    try:
        r = subprocess.run(CMD, shell=True, capture_output=True, text=True, timeout=60, cwd=ROOT)
    except Exception:
        return None
    lines = [l for l in (r.stdout or "").splitlines() if l.strip()]
    return lines[-1].strip() if r.returncode == 0 and lines else None


def check(inp):
    if inp.get("agent_id") or not inp.get("transcript_path"):
        return 0, ""
    start, reply = reply_of(inp["transcript_path"])
    reply = reply or str(inp.get("last_assistant_message") or "")
    line = asks(reply)
    if not line:
        return 0, ""
    m = marker()
    if not m or m in reply:
        return 0, ""
    sp = os.path.join(STATE, "%s.qcheck" % (inp.get("session_id") or "?"))
    try:
        if open(sp).read().strip() == str(start):
            return 0, ""                                   # refused once this turn already
    except OSError:
        pass
    os.makedirs(STATE, exist_ok=True)
    open(sp, "w").write(str(start))
    return 2, ("QUESTION LIST: this reply asks something (%r) but does not end with the open-question list. Run "
               "`python3 tools/studies_index.py --questions` and put its whole output, its last line included, at the "
               "end of the message." % line[:120])


if __name__ == "__main__":
    try:
        rc, msg = check(json.load(sys.stdin))
        if rc:
            print(msg, file=sys.stderr)
        sys.exit(rc)
    except Exception as e:
        print("question_check.py: %r" % (e,), file=sys.stderr)
        sys.exit(0)
