#!/usr/bin/env python3
"""Git guard for confidential KIT values (D808; this repo is public). The values are never printed, only file and line.

    python3 tools/kit_forbidden.py build           write the gitignored list backups/kit_2026-12-04/forbidden_values.txt
    python3 tools/kit_forbidden.py staged|push     check the staged diff / the commits a push would send (exit 2 = refused)
    python3 tools/kit_forbidden.py msg <file>      check a commit message (two-loop decimal rule only)
    python3 tools/kit_forbidden.py history [revs]  every history line a wider rule flags: rules, commit, file:line
    python3 tools/kit_forbidden.py build-sizes     write the gitignored two-loop size list (needs h5py; D903)
    python3 tools/kit_forbidden.py head            every line of the tracked files that names a two-loop file size
Run by .githooks (pre-commit, commit-msg, pre-push) for every way of committing and pushing, and by kit_value_guard.py.

Scope (D808): only the two-loop datasets KIT sent on 2026-12-04 (foundational.zip) and results derived from them.
Sources: floats of the json under backups/kit_2026-12-04/ derived/ (not ours_site.json: one-loop benchmark), data/foundational/2-loop/ and figs/*.data.json, and the decimals of
notes_kit_twoloop.txt. The earlier benchmark sets (kit_vb_limits.json, vb_limits/, V/B fits) are not confidential and
not listed. Only strings with at least 8 significant digits are listed (repr, %.10g, %.8g), minus every token also written in our tracked files at HEAD or in runs/, so short common numbers
never match. Used by .claude/hooks/kit_value_guard.py and tools/plan.py.
shortcut: a value rounded to fewer than 5 digits is not caught; extend build() if KIT values are ever quoted so."""
from fractions import Fraction
import functools, glob, json, math, os, re, subprocess, sys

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


def _cand():
    """(value, source file) of every float in the two-loop sources, unfiltered."""
    cand = []
    with open(os.path.join(DIR, "derived", "ours_site.json")) as f:     # our own one-loop benchmark points: figs/*.data.json
        own = set(_floats(json.load(f)))                                # carry them as axis values (sqrt_s), not KIT's (2026-12-21)
    for pat in ("derived/*.json", "data/foundational/2-loop/*.json", "figs/*.data.json"):
        for p in glob.glob(os.path.join(DIR, pat), recursive=True):
            if os.path.basename(p) == "ours_site.json":     # D808: KIT one-loop benchmark values, not confidential
                continue
            with open(p) as f:
                cand += [(x, os.path.relpath(p, DIR)) for x in _floats(json.load(f)) if x not in own]
    with open(os.path.join(DIR, "notes_kit_twoloop.txt")) as f:
        cand += [(float(t), "notes_kit_twoloop.txt") for t in re.findall(r"(?<![\w.])(?<!arxiv:)\d+\.\d+(?:[eE][-+]?\d+)?", re.sub(r"(?m)^% allow:.*$", "", f.read()), re.I)]
    return cand


def _strings(cand):
    vals = {}     # string -> the backups/ file it came from
    for x, src in cand:
        for s in (repr(x), "%.10g" % x, "%.8g" % x):
            if _sig(s) >= MINSIG:
                vals.setdefault(s.lstrip("-"), src)
    return vals


def build():
    vals = _strings(_cand())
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


def small_rational(tok, qmax=20):
    """True for a float that is exactly p/q with 1 < q <= qmax (9/7 = 1.2857142857142858): a ratio of two small counts,
    not a measured value; it matched a listed string by coincidence (a histogram ratio in a curve spec, 2026-12-18)."""
    try:
        x = float(tok)
    except ValueError:
        return False
    f = Fraction(x).limit_denominator(qmax)
    return f.denominator > 1 and float(f) == x


def log_grid(tok, qmax=24):
    """True for a float equal to 10**(p/q), integers p and q <= qmax (a log-spaced histogram bin edge such as 6.8129e-06
    = 10**(-31/6)): a generated grid value that matched a listed string by coincidence (fg_preproc delta specs,
    2026-12-21). A measured value lies within 1e-12 of such a power with probability ~1e-10."""
    try:
        x = float(tok)
        return x > 0 and any(abs(10 ** (round(math.log10(x) * q) / q) / x - 1) < 1e-12 for q in range(1, qmax + 1))
    except (ValueError, OverflowError):
        return False


def _has(rx, line):
    """The backups/ source file of the first listed value in the line, else ''."""
    for m in NUM.finditer(line) if rx else ():
        if m.group(0).lstrip("+-") in rx and not small_rational(m.group(0)) and not log_grid(m.group(0)):
            return rx[m.group(0).lstrip("+-")]
    return ""


# Second rule (Joaquin 2026-12-08, after 140e31a0e pushed a rounded KIT / BCF ratio the 8-digit list cannot hold; then:
# "We don't make them public, period ... it's not your place to decide that you will just push things and cite them"):
# in two-loop scope (a two-loop path, or any line naming the two loops, a two-loop pool or KIT / BCF) every added decimal
# number is refused, with no tag that lets it through. Published-paper constants live in one file, CONSTANTS, the
# only exemption; a change to it is refused unless the sha256 of its new content is in REVIEWED at HEAD (a line
# "<sha256> <reviewer> <date>" committed by the review that read the new content, before the change).
TWOLOOP_PATH = re.compile(r"^(?:analysis/kit_twoloop/|tests/test_kit_twoloop|tools/kit_hardps\.py$|tools/kit_twoloop|"
                          r"sweep/gen_ho2\.py$|scripts/job_u2)")
TWOLOOP_WORD = re.compile(r"two[- _]?loops?|(?<![A-Za-z0-9])2[- _]?loop|kit_twoloop|\bKIT\s*/\s*BCF|\bBCF\s*/\s*KIT|\bBCF\b|\bU2\b|"
                          r"\bho_(?:gg_tt|uu_tt|ee_uugg|gg_hh)|ee_uugg_lc|(?<!v4_)gg_hh_|gg_tt_2|uu_tt_2|foundational\.zip", re.I)
# STUDIES.md prose outside a kit_* section: the bare phrase "two loop" (a quoted request, a model name) is no scope there,
# the KIT / BCF names, pools and files still are; a kit_twoloop pointer (path, study name) is no scope either (a long line must not be
# scope by one phrase). Shortcut: a KIT value written beside only such a pointer in a non-kit_* section is not caught.
TWOLOOP_STRONG = re.compile(r"\bKIT\s*/\s*BCF|\bBCF\s*/\s*KIT|\bBCF\b|\bU2\b|"
                            r"\bho_(?:gg_tt|uu_tt|ee_uugg|gg_hh)|ee_uugg_lc|(?<!v4_)gg_hh_|gg_tt_2|uu_tt_2|foundational\.zip", re.I)
DEC = re.compile(r"(?<![\w.])[-+]?(?:\d*\.\d+|\d+\.?\d*[eE][-+]?\d+)(?![\w.])")
# A commit hash such as 74359e419 has the shape of a decimal. It is no value when its exponent overflows a double
# (> 308): decided on that fact, never on the shape; any other such token stays refused (fail-closed).
# shortcut: a hash like 12345e6 is still refused; upgrade with `git cat-file -e <tok>^{commit}` if that bites.
OVERFLOW = re.compile(r"(?<![\w.])\d+[eE]\+?(\d+)(?![\w.])")


# arXiv identifier, with or without "arXiv:" and vN: 2312.12242, 2312.12242v2, hep-ph/0507011 (a source, never a value)
_MM = r"(?:0[1-9]|1[0-2])"   # a bare id must be a valid one (YYMM, month 01-12; 4 decimals to 1412, 5 from 1501), else 1520.43817 is a value
ARXIV = re.compile(r"(?<![\w.])(?:arXiv:\s*\d{4}\.\d{4,5}|(?:0[7-9]|1[0-4])" + _MM + r"\.\d{4}|(?:1[5-9]|[2-9]\d)" + _MM + r"\.\d{5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?(?![\w.])", re.I)


def _no_overflow(line):
    return OVERFLOW.sub(lambda m: "" if int(m.group(1)) > 308 else m.group(0), line)
CONSTANTS = "twoloop_constants.py"
REVIEWED = "tools/kit_constants.reviewed"


# Generic numerical tolerances (an rtol, a log floor, a plotting alpha) in two-loop scope: allowed only when listed in
# GENERIC ("value<TAB>why<TAB>reviewer<TAB>date", written by a reviewer, never the file's owner) AND matching no KIT
# value, leaked value, size or 3+-digit rounding (a 1-2-digit rounding is skipped for a listed constant). KIT grid values written in code or captions stay refused (read them from the data).
GENERIC = os.environ.get("KIT_GENERIC_LIST") or os.path.join(ROOT, "tools", "kit_generic_constants.reviewed")


@functools.lru_cache(maxsize=None)   # read once per process: unsourced() calls it per scanned line
def generic_ok():
    """The listed tolerance strings that match no KIT value, leaked value or size (empty when the list or sources are absent)."""
    try:
        rows = [l.rstrip("\n").split("\t") for l in open(GENERIC) if l.strip() and not l.startswith("#")]
    except OSError:
        return set()
    vals = {r[0].lstrip("+-") for r in rows if len(r) >= 4 and all(x.strip() for x in r[:4])}
    if not vals:
        return set()
    try:
        bad = set(load() or ()) | {l.strip() for l in open(os.path.join(DIR, "leaked_values.txt"))} | set(_strings(_cand())) | sizes()   # a reviewed constant skips every rounding test (D917)
    except (OSError, ValueError):
        return set()   # the KIT sources cannot be read: nothing is certain, nothing is exempted
    return {v for v in vals if v not in bad and ("%g" % float(v)) not in bad}


def unsourced(fn, line, kit_section=True):
    """True when `line` (of file `fn`) is in two-loop scope and holds a decimal number (no tag exempts it; the
    published-constants file is checked by constants_unreviewed instead). The name is kept for the callers."""
    if fn == CONSTANTS:
        return False
    line = _no_overflow(ARXIV.sub("", line))   # an arXiv id is a source, not a value
    ok = generic_ok()
    if ok:   # a reviewed generic tolerance (rtol, floor, alpha) is no KIT value: dropped before the decimal test
        line = DEC.sub(lambda m: "" if m.group(0).lstrip("+-") in ok else m.group(0), line)
    return bool(DEC.search(line)) and bool(TWOLOOP_PATH.match(fn) or (TWOLOOP_WORD if kit_section else TWOLOOP_STRONG).search(line))


def constants_unreviewed(repo=None, staged=True):
    """A refusal when the staged (or working) CONSTANTS differs from HEAD and its sha256 is not in REVIEWED at HEAD."""
    import hashlib
    r = repo or ROOT
    if not _git(r, "diff", "--cached" if staged else "HEAD", "--name-only", "--", CONSTANTS).strip():
        return []
    new = subprocess.run(["git", "-C", r, "show", ":" + CONSTANTS] if staged else ["cat", os.path.join(r, CONSTANTS)],
                         capture_output=True).stdout
    h = hashlib.sha256(new).hexdigest()
    ok = {l.split()[0] for l in _git(r, "show", "HEAD:" + REVIEWED).splitlines() if l.strip() and not l.startswith("#")}
    return [] if h in ok else ["%s (changed, sha256 %s not in %s at HEAD: review it first)" % (CONSTANTS, h[:12], REVIEWED)]


# Third rule (D903, Joaquin 2026-12-08: "nothing goes public in the repo that leaks the two loop datasets numbers"):
# the two-loop files' point counts and split sizes. SIZES (gitignored, written by `build-sizes` from the private files,
# needs h5py) holds every dataset length of every two-loop file and each bulk_train size less each training size of
# the study's design (a val size); the design's own values (its training sizes, seeds 42-44) are not counts of KIT's
# and pass. In two-loop scope (TWOLOOP_PATH, or a line naming the two loops or a two-loop pool) a standalone integer in SIZES is refused. shortcut: a size written in exponent or k notation is not caught.
SIZES = os.path.join(os.path.dirname(LIST), "forbidden_sizes.txt")
SIZE_WORD = re.compile(r"two[- _]?loops?|(?<![A-Za-z0-9])2[- _]?loop|kit_twoloop|kit_ho_|\bho2_|\bho_(?:gg_tt|uu_tt|ee_uugg|gg_hh)\b|"
                       r"\bU2\b|\bvb2\b|\bV_?2\s*/\s*B|\bBCF\b|foundational\.zip|ee_uugg_lc", re.I)
INT = re.compile(r"(?<![\w.])\d+(?![\w.])")
DESIGN_SEEDS = {42, 43, 44}


def build_sizes():
    """Write SIZES from the private two-loop files (backups/kit_2026-12-04/ho_amp/*.h5); returns how many."""
    import h5py, importlib.util
    spec = importlib.util.spec_from_file_location("gen_ho2", os.path.join(ROOT, "sweep", "gen_ho2.py"))
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    grid = {int(d) for v in g.TARGETS.values() for d in v[-1]}
    design = grid | DESIGN_SEEDS
    out = set()
    for p in glob.glob(os.path.join(DIR, "ho_amp", "*.h5")):
        with h5py.File(p, "r") as f:
            f.visititems(lambda n, o: out.add(int(o.shape[0])) if isinstance(o, h5py.Dataset) and o.shape else None)
            rows = {n: int(o.shape[0]) for n, o in _walk(f) if n.endswith("/momenta")}
            out.add(sum(rows.values()))                                   # the file's point count
            for top in {n.split("/")[0] for n in rows}:                   # and each split's (bulk_train + hard_train, ...)
                out.add(sum(v for n, v in rows.items() if n.startswith(top + "/")))
            N = int(f["bulk_train/bulk/momenta"].shape[0])
            out |= {N - d for d in grid if 0 < d < N}
    out -= design
    with open(SIZES, "w") as f:
        f.write("".join("%d\n" % n for n in sorted(out)))
    return len(out)


def _walk(f):
    out = []
    f.visititems(lambda n, o: out.append((n, o)) if hasattr(o, "shape") else None)
    return out


_SZ = None


def sizes():
    global _SZ
    if _SZ is None:
        try:
            _SZ = {l.strip() for l in open(SIZES) if l.strip()}
        except OSError:
            sys.stderr.write("kit_forbidden: warning: %s absent, the two-loop size check is skipped\n" % SIZES)
            _SZ = set()
    return _SZ


MIN_SIZE = 1000   # in prose (a commit message, STUDIES.md) a smaller integer is a count, not a file size (the smallest sizes are 3 digits)


def size_hit(fn, line, kit_section=True):
    """True when `line` (of file `fn`) is in two-loop scope and holds an integer equal to a two-loop file's size.
    kit_section=False (a STUDIES.md line under a non-kit_* heading) is out of scope; integers under MIN_SIZE
    count only in files, never in prose."""
    path = bool(TWOLOOP_PATH.match(fn))
    prose = fn in ("", "STUDIES.md")
    if not kit_section or not (path or SIZE_WORD.search(line)):
        return False
    s = sizes()
    return any(m.group(0) in s and (not prose or int(m.group(0)) >= MIN_SIZE) for m in INT.finditer(line))


def hits_in_lines(lines, name="text", rx=None):
    """'name:line' for each line holding a listed value (never the value)."""
    rx = rx or load()
    return ["%s:%d (listed from %s)" % (name, i, _has(rx, l)) for i, l in enumerate(lines, 1) if _has(rx, l)]


def _kit_section(lines, n):
    """False when line n (1-based) of a STUDIES.md text lies under a `## ` heading that is not a kit_* study."""
    for l in reversed(lines[:n]):
        if l.startswith("## "):
            return l.startswith("## kit_")
    return True


def hits_in_diff(diff, rx=None, text_of=None):
    """'file:line' (new-file line numbers) for each added line of a unified diff holding a listed value.
    text_of(fn) -> the new file's lines, used only to tell which STUDIES.md section an added line is in."""
    rx = rx or load()
    texts = {}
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
            elif unsourced(fn, l[1:], _kit_section(texts.setdefault(fn, text_of(fn) or []), n)
                           if fn == "STUDIES.md" and text_of else True):
                out.append("%s:%d (a decimal in two-loop scope)" % (fn, n))
            elif size_hit(fn, l[1:], _kit_section(texts.setdefault(fn, text_of(fn) or []), n)
                          if fn == "STUDIES.md" and text_of else True):
                out.append("%s:%d (a two-loop file size)" % (fn, n))
        elif not l.startswith("-") and not l.startswith("\\"):
            n += 1
    return out


def _git(repo, *a):
    return subprocess.run(["git", "-C", repo or ROOT] + list(a), capture_output=True, text=True).stdout


def check_staged(extra_head=False, paths=(), repo=None):
    """extra_head: a commit with -a or paths (against HEAD, limited to the paths when given). repo: the repository
    (or worktree) the git command acts on."""
    text_of = lambda fn: (_git(repo, "show", ":" + fn) if not extra_head else
                          open(os.path.join(repo or ROOT, fn)).read()).splitlines()
    return hits_in_diff(_git(repo, "diff", "HEAD" if extra_head else "--cached", "-U0",
                             *(["--"] + list(paths) if paths else [])), text_of=text_of) + constants_unreviewed(repo, not extra_head)


def check_push(repo=None):
    up = _git(repo, "rev-parse", "--abbrev-ref", "@{u}").strip() or "origin/" + _git(repo, "branch", "--show-current").strip()
    msgs = [("commit message of %s:%d (a decimal naming the two loops)" % (c[:9], i))
            for c, b in (x.split("\n", 1) for x in _git(repo, "log", "--format=%x00%H%n%B", "%s..HEAD" % up).split("\0")[1:])
            for i, l in enumerate(b.splitlines(), 1) if unsourced("", l) or size_hit("", l)]
    # per commit, with that commit's file text, so a STUDIES.md line is judged by its own section (kit_* or not) as at commit
    hits = [h for c in _git(repo, "rev-list", "--reverse", "--no-merges", "%s..HEAD" % up).split()
            for h in hits_in_diff(_git(repo, "show", "-U0", "--format=", c),
                                  text_of=lambda fn, c=c: _git(repo, "show", "%s:%s" % (c, fn)).splitlines())]
    return hits + msgs


# History scan (step 29, after 140e31a0e): every added line and commit-message line of the whole history of every ref.
# Wider than the guard on purpose (a by-hand review reads every hit): the listed strings without dropping our own
# tokens (a leak present at HEAD would be dropped by build()), the leaked strings and their roundings, the two-loop
# scope rule, and a decimal on a line naming any two-loop pool, source or author.
WIDE = re.compile(r"2[-_ ]?loop|two[- _]?loops?|\bU2\b|\bBCF\b|Czakon|B(?:ae|\u00e4|a)rnreuther|Fiedler|1312\.6279|"
                  r"foundational\.zip|ee_uugg_lc|gg_hh|gg_tt_2|uu_tt_2|kit_twoloop|\bho2?_\w|\bvb2\b|hhgrid", re.I)
WIDE_CS = re.compile(r"\bV_?2\b|\u2082")      # tools/plan.py _TWOLOOP's case-sensitive names (V_2, subscript two)


def _names(line):
    return bool(WIDE.search(line) or WIDE_CS.search(line) or TWOLOOP_WORD.search(line))


def _rounded(cand, lo=3, hi=7):
    return {("%%.%dg" % n % abs(x)) for x, _ in cand for n in range(lo, hi + 1) if x}


def classify(fn, line, rx, leaked, leaked_r, rnd):
    """The rule names a history line trips ('' when none); never the value."""
    toks = [m.group(0).lstrip("+-") for m in NUM.finditer(line)]
    ctx = unsourced(fn, line) or (bool(DEC.search(_no_overflow(line))) and _names(line))
    out = []
    if any(t in rx for t in toks):
        out.append("listed")
    if any(t in leaked for t in toks):
        out.append("leaked")
    elif ctx and any(t in leaked_r for t in toks):
        out.append("leaked-rounded")
    if size_hit(fn, line):
        out.append("size")
    if ctx:
        out.append("scope" if unsourced(fn, line) else "wide")
        if any(t in rnd for t in toks):
            out.append("rounds-a-source-value")
    return ",".join(out)


def history(revs=("--all",), repo=None):
    """Yield (rules, commit, place, line) over `git log -p` of `revs` (first-parent diffs, so every line of every tree
    is seen where it was added) and every commit message."""
    cand = _cand()
    rx = _strings(cand)
    lk = [l.strip() for l in open(os.path.join(DIR, "leaked_values.txt")) if l.strip()]
    leaked, leaked_r = set(lk), {("%%.%dg" % n % float(t)) for t in lk for n in range(3, 6)}
    rnd = _rounded(cand)
    p = subprocess.Popen(["git", "-C", repo or ROOT, "log", *revs, "-p", "-U0", "--no-renames", "--no-color",
                          "--diff-merges=first-parent", "--format=%x01%H%n%B%x02"], stdout=subprocess.PIPE)
    c, fn, n, inmsg, mi, block = "?", "?", 0, False, 0, []

    def flush():
        """A run of added lines: each line a rule flags, and (rule 'block') every decimal line of a run that names
        the two loops anywhere in it (a plan finding spans many lines, its numbers rarely beside the name)."""
        named = any(_names(t) for _, t in block)
        for k, t in block:
            r = classify(fn, t, rx, leaked, leaked_r, rnd)
            if not r and named and DEC.search(_no_overflow(re.sub(r"arXiv:\s*\d{4}\.\d{4,5}", "", t))):
                r = "block"
            if r:
                yield r, c, "%s:%d" % (fn, k), t
        block.clear()

    for raw in p.stdout:
        l = raw.decode("utf-8", "replace").rstrip("\n")
        if l.startswith("\x01"):
            yield from flush()
            c, inmsg, mi = l[1:], True, 0
            continue
        if inmsg:
            if l.startswith("\x02"):
                inmsg = False
                continue
            mi += 1
            r = classify("", l, rx, leaked, leaked_r, rnd)
            if r:
                yield r, c, "commit message:%d" % mi, l
            continue
        if l.startswith("+") and not l.startswith("+++ "):
            n += 1
            block.append((n, l[1:]))
            continue
        yield from flush()
        if l.startswith("+++ "):
            fn = l[6:] if l.startswith("+++ b/") else l[4:]
        elif l.startswith("@@"):
            m = re.search(r"\+(\d+)", l)
            n = int(m.group(1)) - 1 if m else 0
    yield from flush()
    p.wait()


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    if c == "build":
        print("kit_forbidden: %d strings written to %s" % (build(), LIST))
    elif c == "build-sizes":   # needs h5py: .venv-cpu/bin/python tools/kit_forbidden.py build-sizes
        print("kit_forbidden: %d sizes written to %s" % (build_sizes(), SIZES))
    elif c == "head":   # every line of the tracked files at HEAD a size or two-loop decimal rule flags: file:line, rule
        for fn in _git(None, "ls-files").splitlines():
            try:
                L = open(os.path.join(ROOT, fn), errors="ignore").read().splitlines()
            except OSError:
                continue
            for i, l in enumerate(L, 1):
                if size_hit(fn, l):
                    print("%s:%d\tsize" % (fn, i))
    elif c == "msg":   # .githooks/commit-msg: the message file
        h = ["commit message:%d (a decimal naming the two loops)" % i
             for i, l in enumerate(open(sys.argv[2]).read().splitlines(), 1)
             if not l.startswith("#") and (unsourced("", l) or size_hit("", l))]
        if h:
            sys.stderr.write("kit_forbidden: refused, %s\n" % ", ".join(h))
        sys.exit(2 if h else 0)
    elif c in ("staged", "push"):
        h = check_staged() if c == "staged" else check_push()
        if h:
            sys.stderr.write("kit_forbidden: refused, KIT value at %s\n" % ", ".join(h))
        sys.exit(2 if h else 0)
    elif c == "history":   # rules<TAB>commit<TAB>file:line, never the value; --lines adds the line (local review only)
        for r, cm, place, l in history(tuple(a for a in sys.argv[2:] if a != "--lines") or ("--all",)):
            print("%s\t%s\t%s%s" % (r, cm[:9], place, "\t" + l if "--lines" in sys.argv else ""))
    else:
        sys.exit(__doc__)
