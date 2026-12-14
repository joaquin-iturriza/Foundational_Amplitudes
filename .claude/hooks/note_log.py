"""The record of the notes that replaced refusals on 2026-12-13 (.claude/.review_state/note_log.jsonl), read by
tools/note_outcomes.py to count the notes ignored (the warned thing then happened). Only a live call is recorded:
its input names a transcript under ~/.claude/projects (test worlds have none, or set NOTE_LOG)."""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE = os.path.join(os.path.dirname(HERE), ".review_state", "note_log.jsonl")   # an ignored dir
PROJECTS = os.path.expanduser("~/.claude/projects/")


def log(check, text, inp=None):
    try:
        path = os.environ.get("NOTE_LOG")
        tp = (inp or {}).get("transcript_path") or ""
        if not path:
            if not (inp or {}).get("live") and not (tp.startswith(PROJECTS) and os.path.exists(tp)):  # live: the plan CLI
                return
            path = LIVE
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "check": check,
               "agent": (inp or {}).get("agent_id") or "main", "transcript": tp, "text": str(text)[:600]}
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass


if __name__ == "__main__":          # shell hooks: python3 note_log.py <check> <text>, the hook input on stdin
    try:
        inp = json.loads(sys.stdin.read() or "{}")
    except ValueError:
        inp = {}
    log(sys.argv[1], " ".join(sys.argv[2:]), inp)
