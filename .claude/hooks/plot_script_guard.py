#!/usr/bin/env python3
"""PreToolUse(Write), run by plot_guard.sh: refuse a NEW .py under analysis/ or tools/ that draws a figure (savefig,
ps.save, ps.figure) unless it carries the line `# plot.py cannot: <why>`.

Why: Joaquin 2026-12-03, "I asked many many times to write general scripts for plotting, not a single new script per
plot you make" (and 2026-10-29); that day alone four single-use figure scripts were written. Figures are drawn by
tools/plot.py from a JSON spec a reader writes; a reader that only writes JSON passes. Overwriting an existing file
passes (an Edit is never refused here)."""
import json
import os
import re
import sys

DRAWS = re.compile(r"savefig\(|\b(?:ps|plot_style)\.(?:save|figure)\(")
OVERRIDE = re.compile(r"^\s*#\s*plot\.py cannot:\s*\S.{9,}", re.M)   # a reason of ten characters at least
WHERE = re.compile(r"(?:^|/)(?:analysis|tools)/.+\.py$")


def refuse(inp):
    """The refusal text, or None when the Write passes."""
    if inp.get("tool_name") != "Write":
        return None
    ti = inp.get("tool_input") or {}
    fp, content = ti.get("file_path", ""), ti.get("content", "")
    root = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
    full = fp if os.path.isabs(fp) else os.path.join(root, fp)
    rel = re.sub(r"^worktrees/[^/]+/", "", os.path.relpath(full, root))
    if (not WHERE.search(rel) or rel.startswith("..") or rel == "tools/plot.py" or os.path.exists(full)
            or not DRAWS.search(content) or OVERRIDE.search(content)):
        return None
    hit = DRAWS.search(content).group(0)
    return (f"BLOCKED by plot_script_guard: {rel} is a new script that draws a figure ({hit}...).\n"
            "Joaquin 2026-12-03: \"I asked many many times to write general scripts for plotting, not a single new "
            "script per plot you make\".\n"
            "Write the data as a spec JSON and draw it with tools/plot.py (kinds: metric, delta, truepred; see its "
            "docstring), or extend tools/plot.py with the figure type.\n"
            "Only when tools/plot.py cannot draw it: add the line `# plot.py cannot: <why>` to the file.")


if __name__ == "__main__":
    try:
        msg = refuse(json.load(sys.stdin))
    except Exception:
        sys.exit(0)   # an unreadable input never blocks
    if msg:
        print(msg, file=sys.stderr)
        sys.exit(2)
