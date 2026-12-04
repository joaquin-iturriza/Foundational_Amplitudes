#!/usr/bin/env python3
"""PreToolUse (Bash): refuses `git commit` and `git push` when the staged diff (commit) or the commits being pushed
add a line holding a confidential KIT value (D787, public repo). The list is tools/kit_forbidden.py's; a refusal names
file and line, never the value. A commit with -a or paths is checked against HEAD. List file absent: pass, warning."""
import json, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import kit_forbidden  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmdparse  # noqa: E402


def main():
    try:
        inp = json.load(sys.stdin)
    except ValueError:
        return 0
    if inp.get("tool_name") != "Bash":
        return 0
    code = cmdparse.code_text((inp.get("tool_input") or {}).get("command") or "")
    hits = []
    if re.search(r"\bgit\b[^;&|\n]*\bcommit\b", code):
        paths = re.split(r"[;&|]", code.split(" -- ", 1)[1])[0].split() if " -- " in code else []
        hits += kit_forbidden.check_staged(bool(paths) or bool(re.search(r"\s-[A-Za-z]*a|\s--all\b", code)), paths)
    if re.search(r"\bgit\b[^;&|\n]*\bpush\b", code):
        hits += kit_forbidden.check_push()
    if hits:
        sys.stderr.write("kit value guard: refused, a KIT value (D787) is added at %s.\n" % ", ".join(sorted(set(hits))))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
