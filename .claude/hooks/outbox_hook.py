#!/usr/bin/env python3
"""The outbox hook (design C5): the logic is in tools/outbox.py.

    outbox_hook.py prompt   UserPromptSubmit: blocks the two empty agent notices; holds a report (no turn) only when
                            the holder is alive by both facts or Joaquin paused, else lets it through; releases the
                            held reports into his typed turn; carries the dispatcher's one-line notices
    outbox_hook.py live     PreToolUse Agent|SendMessage: marks a worker live (a verbatim span of his words this turn)
    outbox_hook.py stop     Stop: logs reports that came in as queued commands; then the main session's one turn-end
                            check (design H2): no holder, no live or a hung supervisor, a question without the list,
                            judged together and refused once per turn in one message (question_check.py retired)

Any error of its own exits 0 with a note on stderr: the prompt goes through, the call and the turn end are allowed."""
import json, os, sys

ROOT = os.environ.get("CLAUDE_PROJECT_DIR") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(mode):
    inp = json.load(sys.stdin)
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import outbox
    if mode == "prompt":
        out = outbox.prompt(inp)
        if out:
            print(json.dumps(out))
    elif mode == "live":
        outbox.live_pre(inp)
    elif mode == "stop":
        rc, msg = outbox.stop(inp)
        if rc:
            print(msg, file=sys.stderr)
            return rc
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "prompt"))
    except Exception as e:
        print("outbox_hook.py: %r" % (e,), file=sys.stderr)
        sys.exit(0)
