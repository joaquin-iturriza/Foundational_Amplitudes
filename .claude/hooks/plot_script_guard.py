#!/usr/bin/env python3
"""PreToolUse(Write|Edit|MultiEdit), run by plot_guard.sh: under analysis/ or tools/, refuse a Write of a NEW .py that
draws a figure (savefig, ps.save, ps.save_panels, ps.figure, ps.panels), and an Edit that adds such a call to a .py
(a stub filled by Edit, or one more figure function in an existing per-figure script), unless the file carries the
line `# plot.py cannot: <why>`.

Why: Joaquin 2026-12-03, "I asked many many times to write general scripts for plotting, not a single new script per
plot you make" (and 2026-10-29); that day alone four single-use figure scripts were written. Figures are drawn by
tools/plot.py from a JSON spec a reader writes; a reader that only writes JSON passes. Overwriting an existing file
passes; an Edit that changes an existing drawing call (its old text holds as many) passes."""
import json
import os
import re
import sys

DRAWS = re.compile(r"savefig\(|\b(?:ps|plot_style)\.(?:save|save_panels|figure|panels)\(")
OVERRIDE = re.compile(r"^\s*#\s*plot\.py cannot:\s*\S.{9,}", re.M)   # a reason of ten characters at least
WHERE = re.compile(r"(?:^|/)(?:analysis|tools)/.+\.py$")


def refuse(inp):
    """The refusal text, or None when the call passes."""
    tool = inp.get("tool_name")
    ti = inp.get("tool_input") or {}
    fp = ti.get("file_path", "")
    root = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
    full = fp if os.path.isabs(fp) else os.path.join(root, fp)
    rel = re.sub(r"^worktrees/[^/]+/", "", os.path.relpath(full, root))
    if not WHERE.search(rel) or rel.startswith("..") or rel == "tools/plot.py":
        return None
    if tool == "Write":
        if os.path.exists(full):
            return None
        new, old, after = ti.get("content", ""), "", ti.get("content", "")
    elif tool in ("Edit", "MultiEdit"):
        edits = ti.get("edits") if tool == "MultiEdit" else [ti]
        new = "\n".join(e.get("new_string", "") for e in edits or [])
        old = "\n".join(e.get("old_string", "") for e in edits or [])
        try:
            after = open(full).read() + "\n" + new   # the override may already be in the file
        except OSError:
            after = new
    else:
        return None
    if len(DRAWS.findall(new)) <= len(DRAWS.findall(old)) or OVERRIDE.search(after):
        return None
    hit = DRAWS.search(new).group(0)
    return (f"BLOCKED by plot_script_guard: this {tool} makes {rel} draw a figure of its own ({hit}...).\n"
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
