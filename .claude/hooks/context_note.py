"""PostToolUse note (never a refusal): tells an agent how full its context is, because it cannot see that itself.
A subagent past WORKER_AT is told to write where it stands into its STUDIES.md section and end; the main session,
NOTE_BELOW tokens before auto-compaction, is told to write into STUDIES.md whatever of Joaquin's words and state is
not there yet. Repeated every STEP tokens past the mark. Compaction loses detail; ending on files loses none.
For the main session it also carries tools/outbox.py mid_turn(): what a report that arrived in mid-turn misses."""
import json, os, sys


def context_tokens(path):
    """The current context: the last assistant call's input, cache read and cache write, from the transcript's tail
    (moved from context_guard.py when it was retired, design 2026-12 C10). Unreadable: 0."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - (1 << 20)))
            lines = f.read().split(b"\n")
    except (OSError, TypeError):
        return 0
    for line in reversed(lines):
        if b'"usage"' not in line:
            continue
        try:
            u = json.loads(line)["message"]["usage"]
        except (ValueError, KeyError, TypeError):
            continue
        return (u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0)
                + u.get("cache_creation_input_tokens", 0))
    return 0


def window_tokens():
    try:
        return int(os.environ.get("CLAUDE_CODE_AUTO_COMPACT_WINDOW") or 400000)
    except ValueError:
        return 400000


WORKER_AT, NOTE_BELOW, STEP = 300000, 60000, 50000
STATE = os.path.join(os.environ.get("TMPDIR", "/tmp"), "fa_context_note")


def transcript(inp):
    t = inp.get("transcript_path") or ""
    if inp.get("agent_id"):
        return os.path.join(t[:-len(".jsonl")], "subagents", "agent-%s.jsonl" % inp["agent_id"])
    return t


def note(inp, tokens):
    agent = inp.get("agent_id")
    mark = WORKER_AT if agent else window_tokens() - NOTE_BELOW
    if tokens < mark:
        return None
    os.makedirs(STATE, exist_ok=True)
    f = os.path.join(STATE, agent or inp.get("session_id", "main"))
    level = (tokens - mark) // STEP
    try:
        if int(open(f).read()) >= level:
            return None
    except (OSError, ValueError):
        pass
    open(f, "w").write(str(level))
    if agent:
        return ("CONTEXT: you are at %dk tokens. Write where you stand into your study's STUDIES.md section now "
                "(done, in flight with run ids, next steps), commit it, and end with your report; a fresh worker "
                "continues from the section." % (tokens // 1000))
    return ("CONTEXT: %dk tokens; auto-compaction at %dk. Write into STUDIES.md now anything of Joaquin's words, "
            "answers or open state that is not there yet." % (tokens // 1000, window_tokens() // 1000))


def main():
    inp = json.load(sys.stdin)
    msg = note(inp, context_tokens(transcript(inp)))
    if not inp.get("agent_id"):
        try:
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
            import outbox
            msg = "\n".join(m for m in (msg, outbox.mid_turn(inp)) if m)
        except Exception as e:      # noqa: BLE001  (a note is never worth a failed hook)
            print("context_note.py: %r" % (e,), file=sys.stderr)
    if msg:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": msg}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
