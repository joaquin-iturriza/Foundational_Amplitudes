#!/usr/bin/env python3
"""PreToolUse Write (design C2): refuses a Write of an existing STUDIES.md. A Write replaces the whole file, so it wipes
the sections other workers edited since this agent read it; Edit replaces one string and refuses a stale read. A fact
read for certain: the path's name and that the file exists. Edit, MultiEdit and a new file pass. An error of its own
exits 0."""
import json, os, sys


def check(inp):
    if inp.get("tool_name", "Write") != "Write":
        return 0, ""
    fp = (inp.get("tool_input") or {}).get("file_path") or ""
    if os.path.basename(fp) != "STUDIES.md" or not os.path.exists(fp):
        return 0, ""
    return 2, ("BLOCKED by studies_write_guard: a Write replaces all of STUDIES.md and would wipe other workers' "
               "sections. Change your section with Edit (one string per edit; reread and retry if it says the file "
               "changed). Nothing was written.")


if __name__ == "__main__":
    try:
        rc, msg = check(json.load(sys.stdin))
        if rc:
            print(msg, file=sys.stderr)
        sys.exit(rc)
    except Exception as e:      # noqa: BLE001  a broken guard never blocks a tool call
        print("studies_write_guard.py: %r" % (e,), file=sys.stderr)
        sys.exit(0)
