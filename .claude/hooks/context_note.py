"""PostToolUse note (never a refusal): tells an agent how full its context is, because it cannot see that itself.
A subagent past WORKER_AT is told to write where it stands into its STUDIES.md section and end; the main session,
NOTE_BELOW tokens before auto-compaction, is told to write into STUDIES.md whatever of Joaquin's words and state is
not there yet. Repeated every STEP tokens past the mark. Compaction loses detail; ending on files loses none."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from context_guard import context_tokens, window_tokens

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
    if msg:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": msg}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
