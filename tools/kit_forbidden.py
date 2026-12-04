#!/usr/bin/env python3
"""Git guard for confidential KIT values (D808; this repo is public). The values are never printed, only file and line.

    python3 tools/kit_forbidden.py build           write the gitignored list backups/kit_2026-12-04/forbidden_values.txt
    python3 tools/kit_forbidden.py staged|push     check the staged diff / the commits a push would send (exit 2 = refused)

Scope (D808): only the two-loop datasets KIT sent on 2026-12-04 (foundational.zip) and results derived from them.
Sources: floats of the json under backups/kit_2026-12-04/ derived/, data/ and figs/*.data.json, and the decimals of
notes_kit_twoloop.txt. The earlier benchmark sets (kit_vb_limits.json, vb_limits/, V/B fits) are not confidential and
not listed. Only strings with at least 5 significant digits are listed (repr, %.6g, %.5g), so short common numbers
never match. Used by .claude/hooks/kit_value_guard.py and tools/plan.py.
shortcut: a value rounded to fewer than 5 digits is not caught; extend build() if KIT values are ever quoted so."""
import glob, json, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "backups", "kit_2026-12-04")
LIST = os.environ.get("KIT_FORBIDDEN_LIST") or os.path.join(DIR, "forbidden_values.txt")   # env: tests
try:    # the list is gitignored: in a worktree it lives in the main checkout (the parent of the common git dir)
    _c = subprocess.run(["git", "-C", ROOT, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                        capture_output=True, text=True).stdout.strip()
    if _c and not os.path.exists(LIST):
        LIST = os.path.join(os.path.dirname(_c), "backups", "kit_2026-12-04", "forbidden_values.txt")
except OSError:
    pass


def _floats(o):
    if isinstance(o, float):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from _floats(v)
    elif isinstance(o, list):
        for v in o:
            yield from _floats(v)


def _sig(s):
    return len(re.sub(r"^0+", "", re.sub(r"[eE].*|[-+.]", "", s)))


def build():
    vals = set()
    objs = []
    for pat in ("derived/*.json", "data/**/*.json", "figs/*.data.json"):
        for p in glob.glob(os.path.join(DIR, pat), recursive=True):
            with open(p) as f:
                objs.append(json.load(f))
    cand = [x for o in objs for x in _floats(o)]
    with open(os.path.join(DIR, "notes_kit_twoloop.txt")) as f:
        cand += [float(t) for t in re.findall(r"(?<![\w.])\d+\.\d+(?:[eE][-+]?\d+)?", f.read())]
    for x in cand:
        for s in (repr(x), "%.6g" % x, "%.5g" % x):
            if _sig(s) >= 5:
                vals.add(s.lstrip("-"))
    with open(LIST, "w") as f:
        f.write("\n".join(sorted(vals)) + "\n")
    return len(vals)


def load():
    """The list as a set, or None (with a warning) when the file is absent."""
    try:
        vals = [l.strip() for l in open(LIST) if l.strip()]
    except OSError:
        sys.stderr.write("kit_forbidden: warning: %s absent, the KIT value check is skipped\n" % LIST)
        return None
    return set(vals)


NUM = re.compile(r"(?<![\w.])[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def _has(rx, line):
    return rx and any(m.group(0).lstrip("+-") in rx for m in NUM.finditer(line))


def hits_in_lines(lines, name="text", rx=None):
    """'name:line' for each line holding a listed value (never the value)."""
    rx = rx or load()
    return ["%s:%d" % (name, i) for i, l in enumerate(lines, 1) if _has(rx, l)]


def hits_in_diff(diff, rx=None):
    """'file:line' (new-file line numbers) for each added line of a unified diff holding a listed value."""
    rx = rx or load()
    out, fn, n = [], "?", 0
    for l in diff.splitlines():
        if l.startswith("+++ "):
            fn = l[6:] if l.startswith("+++ b/") else l[4:]
        elif l.startswith("@@"):
            m = re.search(r"\+(\d+)", l)
            n = int(m.group(1)) - 1 if m else 0
        elif l.startswith("+"):
            n += 1
            if _has(rx, l[1:]):
                out.append("%s:%d" % (fn, n))
        elif not l.startswith("-") and not l.startswith("\\"):
            n += 1
    return out


def _git(repo, *a):
    return subprocess.run(["git", "-C", repo or ROOT] + list(a), capture_output=True, text=True).stdout


def check_staged(extra_head=False, paths=(), repo=None):
    """extra_head: a commit with -a or paths (against HEAD, limited to the paths when given). repo: the repository
    (or worktree) the git command acts on."""
    return hits_in_diff(_git(repo, "diff", "HEAD" if extra_head else "--cached", "-U0",
                             *(["--"] + list(paths) if paths else [])))


def check_push(repo=None):
    up = _git(repo, "rev-parse", "--abbrev-ref", "@{u}").strip() or "origin/" + _git(repo, "branch", "--show-current").strip()
    return hits_in_diff(_git(repo, "log", "-p", "-U0", "--format=", "%s..HEAD" % up))


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    if c == "build":
        print("kit_forbidden: %d strings written to %s" % (build(), LIST))
    elif c in ("staged", "push"):
        h = check_staged() if c == "staged" else check_push()
        if h:
            sys.stderr.write("kit_forbidden: refused, KIT value at %s\n" % ", ".join(h))
        sys.exit(2 if h else 0)
    else:
        sys.exit(__doc__)
