#!/usr/bin/env python3
"""PreToolUse Bash: refuses a command that does a held part of an item (`site decide ... --covers <item>:<part>
--forbids <regex>`; the patterns are read with `site decisions --json`). The same for the main session and every agent.
A pattern is matched only against git and sha_remap.py commands that run in the project's repo (cwd or `cd`, git -C,
--source/--target under it), as their words minus the values of -m/-F/--grep/... (a quoted path argument is seen, a
commit message or an echo that only names the command is not; inner `bash -c` commands and substitutions are read). An unreadable ledger refuses nothing.
shortcut: a command built in a script file the hook cannot see (python run.py that shells out to git) is not read."""
import json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cmdparse  # noqa: E402
import dispatch  # noqa: E402

DATA_OPTS = {"-m", "-F", "-e", "-S", "-G", "--message", "--file", "--grep", "--author"}


def in_repo(d, root):
    d = os.path.realpath(os.path.expanduser(d))
    return d == root or d.startswith(root + os.sep)


def views(cmd, cwd, root):
    """The texts a pattern is matched against: for each command that runs in the repo (its cwd, a `cd` before it, git -C,
    --source/--target under root), a git or sha_remap command's words minus the values of -m/-F/--grep/... (a message
    that only names the command is data). A command that cannot be parsed: scan_text, when cwd is in the repo."""
    segs = cmdparse.all_segments(cmd)
    if segs is None:
        return [cmdparse.scan_text(cmd)] if in_repo(cwd, root) else []
    out, cur = [], cwd
    for seg in segs:
        ws = cmdparse.words(seg)
        p = cmdparse.prog(ws)
        if p == "cd" and len(ws) > 1:
            cur = os.path.join(cur, os.path.expanduser(ws[1]))
            continue
        if not (p in ("git", "git-filter-repo") or (p and p.startswith("python") and any(w.endswith("sha_remap.py") for w in ws))):
            continue
        keep, skip, dirs = [], False, [cur]
        for k, w in enumerate(ws):
            if skip:
                skip = False
            elif w in DATA_OPTS:
                skip = True
            elif not any(w.startswith(o + "=") for o in DATA_OPTS if o.startswith("--")):
                keep.append(w)
            if w == "-C" and k + 1 < len(ws):
                dirs = [os.path.join(cur, os.path.expanduser(ws[k + 1]))]
            for o in ("--source", "--target"):
                if w == o and k + 1 < len(ws):
                    dirs.append(os.path.join(cur, os.path.expanduser(ws[k + 1])))
                elif w.startswith(o + "="):
                    dirs.append(os.path.join(cur, os.path.expanduser(w.split("=", 1)[1])))
        if any(in_repo(d, root) for d in dirs):
            out.append(" ".join(keep))
    return out


def holds(cwd):
    try:
        proj = dispatch.project_name(os.environ.get("CLAUDE_PROJECT_DIR") or cwd)
        if not proj:
            return []
        r = subprocess.run([dispatch.SITE, "decisions", "--json", "--project", proj], capture_output=True, text=True,
                           timeout=10, cwd=cwd if os.path.isdir(cwd) else None)
        return json.loads(r.stdout) if r.returncode == 0 else []
    except Exception:
        return []


def main():
    try:
        inp = json.load(sys.stdin)
    except ValueError:
        return 0
    cmd = (inp.get("tool_input") or {}).get("command")
    if inp.get("tool_name") != "Bash" or not cmd:
        return 0
    vs = views(cmd, inp.get("cwd") or os.getcwd(), os.path.realpath(os.environ.get("CLAUDE_PROJECT_DIR") or inp.get("cwd") or os.getcwd()))
    if not vs:      # not a git or sha_remap command in the repo: no `site decisions` call
        return 0
    hs = [h for h in holds(inp.get("cwd") or os.getcwd()) if h.get("forbids")]
    if not hs:
        return 0
    for h in hs:
        for rx in h["forbids"]:
            try:
                if any(re.search(rx, t, re.M) for t in vs):
                    sys.stderr.write("%s holds %s in Joaquin's words '%s': this command does it\n"
                                     % (h["id"], ", ".join(h["parts"]), h["quote"]))
                    return 2
            except re.error:
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
