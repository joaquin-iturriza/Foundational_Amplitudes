#!/usr/bin/env python3
"""Stop hook (main session only): the turn's last message to Joaquin must not say a thing is "not checked" when a lookup
can settle it (CLAUDE.md, FA: 'A "not checked" that a lookup can settle never reaches me'; 2026-12-02: "I haven't yet
confirmed from the run's own config ..." about processes a one-line grep settled). Refused unless the same message
carries the marker "(no lookup settles this: <why>)". Subagents are not covered. Fails open on unreadable input."""
import json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PHRASE = re.compile(r"not checked|haven'?t (yet )?(checked|confirmed|verified)|not yet (checked|confirmed|verified)"
                    r"|not verified|haven\u2019t (yet )?(checked|confirmed|verified)", re.I)
MARKER = re.compile(r"\(no lookup settles this:[^)]+\)", re.I)
MSG = ("notchecked_check: your message says something is not checked/confirmed ('%s'). Read it now (site run / site "
       "logs / the file) and answer, or mark why no lookup settles it with \"(no lookup settles this: <why>)\".")


def main():
    try:
        inp = json.load(sys.stdin)
        if inp.get("agent_id") or inp.get("agent_type"):
            return 0
        last = inp.get("last_assistant_message") or ""
        if not last:    # the transcript's final assistant text block only
            import stop_conditions as sc
            for r in reversed(sc._tail_records(inp.get("transcript_path") or "")):
                bl = [b.get("text", "") for b in ((r.get("message") or {}).get("content") or [])
                      if r.get("type") == "assistant" and isinstance(b, dict) and b.get("type") == "text"]
                if bl:
                    last = bl[-1]
                    break
    except Exception:
        return 0
    last = re.sub(r"\"[^\"]*\"|\u201c[^\u201d]*\u201d", lambda q: q.group(0) if MARKER.search(q.group(0)) else "", last)
    m = PHRASE.search(last)
    if m and not MARKER.search(last):
        print(MSG % m.group(0), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
