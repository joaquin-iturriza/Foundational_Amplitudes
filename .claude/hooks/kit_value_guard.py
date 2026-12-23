#!/usr/bin/env python3
"""PreToolUse (Bash): refuses `git commit` and `git push` when the staged diff (commit) or the commits being pushed
add a line holding a confidential KIT value (D808, public repo). The list is tools/kit_forbidden.py's; a refusal names
file and line, never the value. A commit with -a or paths is checked against HEAD. List file absent: pass, warning."""
import json, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import kit_forbidden  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmdparse  # noqa: E402
import git_verify_guard  # noqa: E402


def _repo(code, cwd):
    """The directory the git command acts on: git -C <dir>, else a leading `cd <dir> &&`, else the tool call's cwd."""
    for pat in (r"\bgit\s+-C\s+(\S+)", r"^\s*cd\s+(\S+)\s*&&"):
        m = re.search(pat, code)
        if m:
            return os.path.join(cwd, os.path.expanduser(m.group(1).strip("'\"")))
    return cwd


def _repos(code, cwd):
    """[(subcommand, dir)] for each git commit/push, the dir following the `cd`s before it (and its -C); a text that
    does not parse, holds a subshell, or has a cd it cannot resolve (cd -, $VAR, none) gives [] and the caller keeps _repo."""
    segs = cmdparse.all_segments(code)
    if segs is None or "(" in code:
        return []
    here, out = cwd, []
    for seg in (k for k in (cmdparse.strip_redirs(s) for s in segs) if k):
        words = cmdparse.words(seg)
        if cmdparse.prog(words) in ("cd", "pushd"):
            d = os.path.expanduser(words[1]) if len(words) == 2 else "$"
            if d == "-" or "$" in d or "`" in d:
                return []
            here = os.path.join(here, d)
            continue
        g = git_verify_guard.git_call(seg)
        if g and g[2] in ("commit", "push"):
            out.append((g[2], os.path.join(here, os.path.expanduser(g[0])) if g[0] else here))
    return out


def main():
    try:
        inp = json.load(sys.stdin)
    except ValueError:
        return 0
    if inp.get("tool_name") != "Bash":
        return 0
    code = cmdparse.code_text((inp.get("tool_input") or {}).get("command") or "")
    cwd = inp.get("cwd") or os.getcwd()
    repo, per = _repo(code, cwd), _repos(code, cwd)
    hits = []
    if re.search(r"\bgit\b[^;&|\n]*\bcommit\b", code):
        paths = re.split(r"[;&|]", code.split(" -- ", 1)[1])[0].split() if " -- " in code else []
        full = bool(paths) or bool(re.search(r"\s-[A-Za-z]*a|\s--all\b", code))
        for r in [d for k, d in per if k == "commit"] or [repo]:
            hits += kit_forbidden.check_staged(full, paths, r)
    if re.search(r"\bgit\b[^;&|\n]*\bpush\b", code):
        for r in [d for k, d in per if k == "push"] or [repo]:
            hits += kit_forbidden.check_push(r)
    if hits:
        sys.stderr.write("kit value guard: refused, a KIT value (D808) is added at %s.\n" % ", ".join(sorted(set(hits))))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
