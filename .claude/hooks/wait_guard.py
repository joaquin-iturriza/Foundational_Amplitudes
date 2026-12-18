#!/usr/bin/env python3
"""PreToolUse (Monitor, Bash): an agent may not run a Monitor, nor a background command that polls job state in a loop
(design 2026-12 C10). 2026-10-30: the generation owner held a background `site poll` loop with a Monitor on it for
about an hour, waking every few minutes. A worker waits on its runs with one background `site wait` (C3), which polls
the registry itself and wakes it once; the main session's batch holder is `python3 tools/batch_timer.py` (C5): both
pass, as does every main-session command and every agent background command that does not poll jobs in a loop. The
tools/detach.py routing is dropped (159 refusals of agents' own local commands, all bookkeeping)."""
import json
import re
import sys

POLL = re.compile(r"\bsite\s+(?:--\S+\s+)*(?:poll|runs|logs|status|events)\b|\bsqueue\b|\bcondor_q\b")
LOOP = re.compile(r"(?<![\w-])(?:for|while|until)\s|\bwatch\s")


def main():
    try:
        inp = json.loads(sys.stdin.read() or "{}")
    except ValueError:
        return 0
    if not isinstance(inp, dict) or not inp.get("agent_id"):
        return 0
    tool = inp.get("tool_name") or ""
    ti = inp.get("tool_input") or {}
    cmd = ti.get("command") or ""
    if tool == "Monitor":
        what = "a Monitor"
    elif tool == "Bash" and ti.get("run_in_background") and POLL.search(cmd) and LOOP.search(cmd):
        what = "a background loop polling job state"
    else:
        return 0
    print("wait_guard: %s is refused for an agent. Wait on your runs with one background `site wait <run ids>`, "
          "which wakes you when they end or something needs you; end your turn meanwhile." % what, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
