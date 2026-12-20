#!/usr/bin/env python3
"""PostToolUse Edit|MultiEdit|Write (agent_redesign 2026-12-20): records who wrote which line of a checkout file, so a
commit carries only its study's lines (tools/commit_own.py, the guard in git_verify_guard.py). The call's region is
the '+' lines of tool_response.structuredPatch (and the position of each pure deletion), found in the current file at
the hunk's newStart or, when the file moved since, by the hunk's new-side text; a Write with no patch: the whole
file. Changes outside the region (a racing edit, a Bash write) are recorded as `?` until their own hook claims them.
Skipped: STUDIES.md (its owner is the section), files outside a git checkout or inside .git, NotebookEdit (not
covered). Never blocks: any error of its own exits 0."""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def region(patch, cur):
    """set of 0-based line indices of cur this call wrote, or None (the whole file) when there is no patch"""
    if not patch:
        return None
    out = set()
    strip = lambda s: s.rstrip("\r\n")
    for h in patch:
        hl = h.get("lines") or []
        new_side = [l[1:] for l in hl if l[:1] in (" ", "+")]
        start = max(0, (h.get("newStart") or 1) - 1)
        if [strip(x) for x in cur[start:start + len(new_side)]] != [strip(x) for x in new_side]:
            start = next((s for s in range(len(cur) - len(new_side) + 1)
                          if [strip(x) for x in cur[s:s + len(new_side)]] == [strip(x) for x in new_side]), None)
            if start is None:
                continue
        j = start
        for l in hl:
            if l[:1] == "+":
                out.add(j)
                j += 1
            elif l[:1] == " ":
                j += 1
            elif l[:1] == "-":
                out.add(j)          # a deletion's position (its gap)
    return out


def main():
    inp = json.load(sys.stdin)
    if inp.get("tool_name") not in ("Edit", "MultiEdit", "Write"):
        return 0
    fp = os.path.abspath((inp.get("tool_input") or {}).get("file_path") or "")
    if not os.path.isfile(fp) or "/.git/" in fp:
        return 0
    top = subprocess.run(["git", "-C", os.path.dirname(fp), "rev-parse", "--show-toplevel"], capture_output=True,
                         text=True).stdout.strip()
    if not top or not os.path.exists(os.path.join(top, "tools", "commit_own.py")):
        return 0
    rel = os.path.relpath(fp, top)
    if rel == "STUDIES.md":
        return 0
    sys.path.insert(0, os.path.join(top, "tools"))
    import commit_own as co
    resp = inp.get("tool_response") or {}
    patch = resp.get("structuredPatch") if isinstance(resp, dict) else None
    cur = co.lines(co.read_text(fp))
    reg = region(patch, cur)
    if reg is None and inp.get("tool_name") != "Write":
        reg = set()                 # an edit with no patch to read: claim nothing for certain
    aid, sess = inp.get("agent_id"), inp.get("session_id")
    meta = None
    if aid and sess and inp.get("transcript_path"):
        meta = os.path.join(os.path.dirname(inp["transcript_path"]), sess, "subagents", "agent-%s.meta.json" % aid)
    co.record(rel, aid or "main", reg, root=top, agent_meta=meta)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:      # never block an edit
        sys.stderr.write("edit_owner: %s\n" % e)
        sys.exit(0)
