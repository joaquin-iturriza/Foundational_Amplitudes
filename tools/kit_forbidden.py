#!/usr/bin/env python3
"""Git guard for confidential KIT values (D808; this repo is public). The values are never printed, only file and line.

    python3 tools/kit_forbidden.py build           write the gitignored list backups/kit_2026-12-04/forbidden_values.txt
    python3 tools/kit_forbidden.py staged|push     check the staged diff / the commits a push would send (exit 2 = refused)
    python3 tools/kit_forbidden.py msg <file>      check a commit message (two-loop decimal rule only)
Run by .githooks (pre-commit, commit-msg, pre-push) for every way of committing and pushing, and by kit_value_guard.py.

Scope (D808): only the two-loop datasets KIT sent on 2026-12-04 (foundational.zip) and results derived from them.
Sources: floats of the json under backups/kit_2026-12-04/ derived/ (not ours_site.json: one-loop benchmark), data/foundational/2-loop/ and figs/*.data.json, and the decimals of
notes_kit_twoloop.txt. The earlier benchmark sets (kit_vb_limits.json, vb_limits/, V/B fits) are not confidential and
not listed. Only strings with at least 8 significant digits are listed (repr, %.10g, %.8g), minus every token also written in our tracked files at HEAD or in runs/, so short common numbers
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


MINSIG = 8      # a shorter match is not a certain fact (279k strings): the guard blocks only on certain ones
NUM = re.compile(r"(?<![\w.])[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def _ours():
    """Numeric tokens (>= MINSIG significant digits) written in our own tracked files at HEAD and in runs/: not KIT's."""
    out = set()
    g = subprocess.run(["git", "-C", ROOT, "grep", "-h", "-o", "-E", r"[0-9]*\.[0-9]{7,}([eE][-+]?[0-9]+)?", "HEAD", "--", "."],
                       capture_output=True, text=True).stdout
    out.update(g.split())
    for p in glob.glob(os.path.join(ROOT, "runs", "**", "*"), recursive=True):
        try:
            if os.path.isfile(p) and os.path.getsize(p) < 50e6:
                out.update(m.group(0) for m in NUM.finditer(open(p, errors="ignore").read()))
        except OSError:
            pass
    return {t.lstrip("+-") for t in out}


def build():
    vals = {}     # string -> the backups/ file it came from
    cand = []
    for pat in ("derived/*.json", "data/foundational/2-loop/*.json", "figs/*.data.json"):
        for p in glob.glob(os.path.join(DIR, pat), recursive=True):
            if os.path.basename(p) == "ours_site.json":     # D808: KIT one-loop benchmark values, not confidential
                continue
            with open(p) as f:
                cand += [(x, os.path.relpath(p, DIR)) for x in _floats(json.load(f))]
    with open(os.path.join(DIR, "notes_kit_twoloop.txt")) as f:
        cand += [(float(t), "notes_kit_twoloop.txt") for t in re.findall(r"(?<![\w.])(?<!arxiv:)\d+\.\d+(?:[eE][-+]?\d+)?", re.sub(r"(?m)^% allow:.*$", "", f.read()), re.I)]
    for x, src in cand:
        for s in (repr(x), "%.10g" % x, "%.8g" % x):
            if _sig(s) >= MINSIG:
                vals.setdefault(s.lstrip("-"), src)
    ours = _ours()
    vals = {k: v for k, v in vals.items() if k not in ours}
    with open(LIST, "w") as f:
        f.write("".join("%s\t%s\n" % kv for kv in sorted(vals.items())))
    return len(vals)


def load():
    """The list as {string: source file}, or None (with a warning) when the file is absent."""
    try:
        rows = [l.rstrip("\n").split("\t") for l in open(LIST) if l.strip()]
    except OSError:
        sys.stderr.write("kit_forbidden: warning: %s absent, the KIT value check is skipped\n" % LIST)
        return None
    return {r[0]: (r[1] if len(r) > 1 else "?") for r in rows}


def _has(rx, line):
    """The backups/ source file of the first listed value in the line, else ''."""
    for m in NUM.finditer(line) if rx else ():
        if m.group(0).lstrip("+-") in rx:
            return rx[m.group(0).lstrip("+-")]
    return ""


# Second rule (Joaquin 2026-12-08, after 140e31a0e pushed a rounded KIT / BCF ratio the 8-digit list cannot hold): in
# two-loop scope (a file under analysis/kit_twoloop/ or tests/test_kit_twoloop*, or any line naming the two loops) an
# added decimal number is refused unless the line carries a "src:" tag naming where it comes from (e.g. "# src: arXiv:1312.6279").
TWOLOOP_PATH = re.compile(r"^(?:analysis/kit_twoloop/|tests/test_kit_twoloop)")
TWOLOOP_WORD = re.compile(r"two[- _]?loops?|2-loop|kit_twoloop|\bKIT\s*/\s*BCF|\bBCF\s*/\s*KIT", re.I)
DEC = re.compile(r"(?<![\w.])[-+]?(?:\d*\.\d+|\d+\.?\d*[eE][-+]?\d+)(?![\w.])")
SRC_TAG = re.compile(r"\bsrc:\s*\S")


def unsourced(fn, line):
    """True when `line` (of file `fn`) is in two-loop scope and adds a decimal number without a src: tag."""
    line = re.sub(r"arXiv:\s*\d{4}\.\d{4,5}", "", line)   # an arXiv id is a source, not a value
    return bool(DEC.search(line)) and not SRC_TAG.search(line) and bool(TWOLOOP_PATH.match(fn) or TWOLOOP_WORD.search(line))


def hits_in_lines(lines, name="text", rx=None):
    """'name:line' for each line holding a listed value (never the value)."""
    rx = rx or load()
    return ["%s:%d (listed from %s)" % (name, i, _has(rx, l)) for i, l in enumerate(lines, 1) if _has(rx, l)]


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
            src = _has(rx, l[1:])
            if src:
                out.append("%s:%d (listed from %s)" % (fn, n, src))
            elif unsourced(fn, l[1:]):
                out.append("%s:%d (a decimal in two-loop scope without a src: tag)" % (fn, n))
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
    msgs = [("commit message of %s:%d (a decimal naming the two loops without a src: tag)" % (c[:9], i))
            for c, b in (x.split("\n", 1) for x in _git(repo, "log", "--format=%x00%H%n%B", "%s..HEAD" % up).split("\0")[1:])
            for i, l in enumerate(b.splitlines(), 1) if unsourced("", l)]
    return hits_in_diff(_git(repo, "log", "-p", "-U0", "--format=", "%s..HEAD" % up)) + msgs


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    if c == "build":
        print("kit_forbidden: %d strings written to %s" % (build(), LIST))
    elif c == "msg":   # .githooks/commit-msg: the message file
        h = ["commit message:%d (a decimal naming the two loops without a src: tag)" % i
             for i, l in enumerate(open(sys.argv[2]).read().splitlines(), 1) if not l.startswith("#") and unsourced("", l)]
        if h:
            sys.stderr.write("kit_forbidden: refused, %s\n" % ", ".join(h))
        sys.exit(2 if h else 0)
    elif c in ("staged", "push"):
        h = check_staged() if c == "staged" else check_push()
        if h:
            sys.stderr.write("kit_forbidden: refused, KIT value at %s\n" % ", ".join(h))
        sys.exit(2 if h else 0)
    else:
        sys.exit(__doc__)
