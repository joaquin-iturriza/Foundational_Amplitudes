#!/usr/bin/env python3
"""PreToolUse hook for SendUserFile: a figure or deck that reaches the user reads on its own (2026-10-27, the user:
"the rules say that your figures should be understandable and self contained ... And no cryptic unexplained names
too. So it's a general problem"; CLAUDE.md 0e).

For each file the tool call names: a .png is read through its sibling .pdf (every figure ships as both; a .png
without one is refused), a .pdf (figure or deck) through pdftotext, page by page. Since 2026-12-04 only a missing
png or a missing .pdf twin refuses (exit 2); everything below is a NOTE in additionalContext, never a refusal. A note
is given when the text holds, on any page:
  - an identifier with an underscore (snake_case, a config key, a file stem); a math subscript (one letter, then up
    to three characters: s_0, m_k, c_v) is not one, so formulas keep their symbols;
  - a code-like token that lost its underscore in the PDF (TeX draws \\_ as a rule, so "catalog\\_v3" extracts as
    "catalog v3"): a short lowercase stem glued to digits, such as v3, tp3, pp13 (a math word glued to digits, min2pi from "min 2p_i p_j", is mathtext residue, not one);
  - a run id (FA-<site>-<hash>, trial_NNNN) or a bare hex hash;
  - a recipe or arm prefix (tp3_, tp2_, v3_, v4_, pp13_, dc_, zz_);
  - a held-out axis code (H1..H9 with any suffix, H2p5, H7E, H7c, XV3, XV4) or a decision or event code (D12, E345);
  - a label with "ratio" or "gain" that is not written as a formula a/b, or a "/" with one side empty (a quantity is math, never spelled out in words)
    on one side.

Axes rule (2026-11-07, the user: "what is the x axis in the top plots?"), a NOTE since 2026-12-04: a figure sent
with a `caption` gets a note showing its recorded axis labels unless the caption names both axes: an x description ("x axis/axes", "x-axis", "x:",
"horizontal", or an x followed later by "against") and a y description ("y axis/axes", "y-axis", "y:", "vertical"); the
pattern "<y quantity> against <x quantity>" gives both. When the caption names panels "(a)", "(b)", ..., each
panel's text must do so (a text before the first letter counts for all panels, so a shared "x axis ..." sentence
there is enough).

Legend rule (2026-11-16, Joaquin: "why do you not do something about it instead of fixing each individual occurrence
of the mistake?"): every figure (.png, .pdf) other than a deck, a draft or a run's own plot is read through
<base>.legend.txt, which plot_style.save and legend_strip write beside it. A note is given when that file is
missing (the figure was not drawn through ps.save: an ad hoc montage or a hand-saved image), when the script it names
is not committed at the content that drew it (git blob), when the save recorded a style warning (a legend entry over
two lines of 40 characters, a figure-level legend, a panel file or a legend strip of its own: Joaquin 2026-11-17, one
file per figure with its legend inside), or when the caption never writes a symbol of a legend entry: an entry in
plain words (two words of three letters or more outside math) names its curve itself (Joaquin 2026-11-17, figures read
without the text); of any other entry each letter symbol of its math (TeX greek as its letter) must appear somewhere
in the caption (undefined_symbols). The legend entries are shown at every send. A panel file or
legend strip the paper draft includes (an includegraphics stem ending in _a.._j or _legend, of a .tex under ~/drafts)
is never sent loose: it goes as made by tools/draft_figure.py <label>; a one-file draft figure goes as itself.

Certainty (2026-12-04, Joaquin: "FIX THE HOOK ... I don't want to see the hook misfire again, for any reason"; then
CLAUDE.md: a hook blocks only on a fact it reads for certain, every judgment about content is a note): every finding
below is a note; the only refusals are a missing png or pdf twin. Earlier text: a check refuses only on a fact it reads for certain from the figure's own files (<base>.legend.txt, .layout.json,
.data.json, the plot spec, the PDF's literal text) and the send record; when the fact is missing or ambiguous it
passes with a note. Caption wording is never parsed to guess a fact about the figure. Non-blocking (notes only): the
axes rule, the resend rule, the in-order rule, a missing .layout.json or legend file on a figure older than the
ps.save that writes it, an uncommitted producer that cannot be located, and the wording-based style warnings (ratio
panel, bookkeeping word, phrase label). tests/test_send_check_replay.py replays every accepted send and the 12-03/12-04
refusals.

A term listed in docs/glossary.txt (term<TAB>plain definition) is allowed, in its underscore or its spaced form.

Read-only use: python3 .claude/hooks/send_check.py --scan FILE... prints the findings (a .txt file is read as one
page, for tests) and exits 1 when there are any; --changes FIG.png prints the points it moved against the last sent
figure of its family (the "Changed points:" line a resend needs).
"""
import time
import functools, json, os, re, subprocess, sys

ROOT = os.environ.get("CLAUDE_PROJECT_DIR") or os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
PREFIXES = ("tp3", "tp2", "v3", "v4", "pp13", "dc", "zz")
RULES = [  # (what it is, pattern); order = priority when several match the same string
    ("run id", re.compile(r"\bFA-[A-Za-z0-9]+-[0-9a-f]{4,}\b|\btrial_\d+\b")),
    ("recipe or arm prefix", re.compile(r"\b(?:%s)_\w*" % "|".join(PREFIXES))),
    ("held-out axis code", re.compile(r"\bH[1-9](?:p\d|[A-Za-z])?\b|\bXV[0-9]\b")),
    ("decision or event code", re.compile(r"\b[DE]\d+\b")),
    ("hex hash", re.compile(r"\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{7,40}\b")),
    ("identifier with an underscore", re.compile(r"\b(?![A-Za-z]_[A-Za-z0-9]{1,3}\b)\w*[A-Za-z0-9]_\w*|\b_\w+")),
    ("code-like token (a lost underscore?)", re.compile(r"(?<![\w.])(?!(?:log|ln|min|max|exp|sin|cos|tan)\d)(?:[a-z]{2,4}\d+[a-z0-9]*|v\d+)\b")),
]
# certain on a PDF's literal text (mathtext and TeX math never draw an underscore or a run id); the others (codes,
# hashes, lost underscores, ratio words) are read only from the legend file's labels as written, outside $...$ math
PDF_RULES = [r for r in RULES if r[0] in ("run id", "recipe or arm prefix", "identifier with an underscore")]
RATIO = re.compile(r"\b(ratios?|gains?)\b", re.I)
BOTH_SIDES = re.compile(r"(?:[A-Za-z]|\$)\S*\s*/\s*\S*[A-Za-z0-9]")   # a $...$ left side is named


def glossary(root=ROOT):
    terms = []
    p = os.path.join(root, "docs", "glossary.txt")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            if "PROPOSED" in line and line.lstrip().startswith("#"):
                break                     # entries below the marker wait for the user's acceptance: not allowed yet
            t = line.split("\t", 1)[0].strip()
            if t and not t.startswith("#"):
                terms.append(t)
    return terms


def mask(text, terms):
    """Blank out every glossary term (case-insensitive, whole words; a term's underscores also match a space, since
    TeX's \\_ extracts as a gap) so nothing inside one is reported."""
    for t in sorted(terms, key=len, reverse=True):
        pat = r"(?<!\w)" + r"[_ ]".join(re.escape(w) for w in re.split(r"[_ ]", t)) + r"(?!\w)"
        text = re.sub(pat, lambda m: " " * len(m.group(0)), text, flags=re.I)
    return text


def pages(path):
    """[(page number, text)] of a file, or raise ValueError with why it cannot be read."""
    if path.lower().endswith(".txt"):
        return [(1, open(path, encoding="utf-8").read())]
    if path.lower().endswith(".png"):
        pdf = path[:-4] + ".pdf"
        if not os.path.exists(pdf):
            raise ValueError("no sibling .pdf (%s): every figure ships as both, and the check reads the PDF's text"
                             % pdf)
        path = pdf
    r = subprocess.run(["pdftotext", "-enc", "UTF-8", path, "-"], capture_output=True, text=True)
    if r.returncode:
        raise ValueError("pdftotext failed: %s" % r.stderr.strip()[:200])
    return [(i + 1, t) for i, t in enumerate(r.stdout.split("\f")) if t.strip()]


def findings(text, terms, slash=True, rules=RULES, ratio=True):
    """[(what, string)] in the order found, each string once."""
    out, seen = [], set()
    clean = mask(text, terms)
    for line, raw in zip(clean.splitlines(), text.splitlines()):   # masking keeps lengths and newlines
        taken = []                         # spans already reported by a higher-priority rule
        for what, rx in rules:
            for m in rx.finditer(line):
                if any(a < m.end() and m.start() < b for a, b in taken):
                    continue
                taken.append(m.span())
                if m.group(0) not in seen:
                    seen.add(m.group(0))
                    out.append((what, m.group(0)))
        s = raw.strip()                  # unmasked: a glossary term names a side of a ratio
        if ratio and RATIO.search(s) and not BOTH_SIDES.search(s):
            key = ("ratio or gain not written as a formula a/b", s)
        elif slash and "/" in s and re.search(r"(^|\s)/|/(\s|$)", s) and not BOTH_SIDES.search(s):
            key = ("'/' with a side unnamed", s)
        else:
            continue
        if key[1] not in seen:
            seen.add(key[1])
            out.append(key)
    return out


def is_draft(path):
    """Compiled pages of the paper draft (draft_*.pdf, or under ~/drafts/) are a document: its prose is never linted."""
    n = os.path.normpath(os.path.expanduser(path))
    return n.lower().endswith(".pdf") and (os.path.basename(n).startswith("draft_")
                                           or n.startswith(os.path.expanduser("~/drafts") + os.sep))


def is_run_plot(path):
    """A run's own plot: <artifacts>/<project>/<run>/.../plots_<n>/ (site fetch mirror), drawn by the run's committed code."""
    parts = os.path.normpath(os.path.expanduser(path)).split(os.sep)
    root = os.path.normpath(os.path.expanduser("~/.local/share/ccorch/artifacts")).split(os.sep)
    return (parts[:len(root)] == root and len(parts) > len(root) + 3
            and any(re.fullmatch(r"plots_\d+", d) for d in parts[len(root) + 2:-1]))


def check(path, terms):
    """Lines of findings for one file (empty if it passes)."""
    if is_draft(path):
        return []
    if is_run_plot(path) or "run_plots" in os.path.normpath(path).split(os.sep):   # a run's own plot, copied unchanged: labels are the training code's
        return []
    try:
        pp = pages(path)
    except (OSError, ValueError) as e:
        return ["%s: cannot be read: %s" % (path, e)]
    lines = []
    for n, t in pp:     # PDF text garbles math ($E_1$ extracts as E1): only the rules certain on it
        for what, s in findings(t, terms, slash=False, rules=PDF_RULES, ratio=False):
            lines.append("%s, page %d: %s: %r" % (path, n, what, s))
    lg = read_legend(path)    # the labels as written: every rule, on the text outside $...$ math
    for e in (lg[3] + ylabels(path) + ylabels(path, "xlabel: ") if lg else []):
        plain = re.sub(r"\$[^$]*\$", " ", e.replace("\\n", " "))
        for what, s in findings(plain, terms, slash=False, ratio=False):
            lines.append("%s, label %r: %s: %r" % (path, e, what, s))
        if RATIO.search(plain) and not BOTH_SIDES.search(e):
            lines.append("%s, label: ratio or gain not written as a formula a/b: %r" % (path, e))
        if re.search(r"(^|\s)/|/(\s|$)", e) and not BOTH_SIDES.search(e):
            lines.append("%s, legend: '/' with a side unnamed: %r" % (path, e))
    return lines


FIG_EXT = (".png", ".pdf", ".svg")
# "x is log|M|², y the events" and "log10|M|² (x) ... events (y)" name the axes too (2026-11-15, 11-16 refusals)
X_AXIS = re.compile(r"\bx[\s-]*ax[ie]s|\bx\s*[:=]|\bx\s+is\b|\(x\)|horizontal|\bx\b.*\bagainst\b", re.I | re.S)
Y_AXIS = re.compile(r"\by[\s-]*ax[ie]s|\by\s*[:=]|\by\s+(?:is|the)\b|\(y\)|vertical", re.I)
AGAINST = re.compile(r"\S.*\bagainst\b\s*\S", re.I | re.S)
PANEL = re.compile(r"(?:^|(?<=\. ))\(([a-h])\)", re.M)   # only a letter opening a line or sentence


def has_axes(text):
    return bool(AGAINST.search(text)) or (bool(X_AXIS.search(text)) and bool(Y_AXIS.search(text)))


def axes_missing(caption):
    """True when a caption does not name both axes (per panel when it names panels)."""
    caption = caption or ""
    parts = PANEL.split(caption)          # [shared, letter, text, letter, text, ...]
    if len(parts) < 5:
        return not has_axes(caption)
    shared = parts[0]
    return any(not has_axes(shared + " " + parts[i]) for i in range(2, len(parts), 2))


def is_deck(path):
    """A slide-deck PDF (under a talks/ directory) has no single pair of axes: exempt from the axes rule."""
    return path.lower().endswith(".pdf") and "talks" in os.path.normpath(path).split(os.sep)


def is_document(path):
    """A PDF of several pages (the whole paper, a set of pages) is a document, not one figure: no axes to name."""
    try:
        return path.lower().endswith(".pdf") and len(pages(path)) > 1
    except (ValueError, OSError):
        return False


def twin_sent(path):
    """True for a .pdf whose .png twin (same base) was sent with the same plotted-data hash: the caption that went with
    the png already named its axes and legend (2026-12-03, Joaquin: "you have to send me the pdfs")."""
    if not path.lower().endswith(".pdf"):
        return False
    d, png = data_line(path), re.sub(r"\.pdf$", ".png", os.path.basename(path), flags=re.I)
    try:
        for l in open(SENT_STATE):
            f = l.split()
            if d and len(f) > 4 and f[1] == png and f[4] == d:
                return True
    except OSError:
        pass
    return False


def scoped(tool_input, cwd):
    """tool_input with every file outside the repo's figure directories (analysis, talks, docs) blanked: a scratchpad
    page, a compiled document or a text file is never linted as a figure (2026-12-03)."""
    if isinstance(tool_input, dict):
        return {k: scoped(v, cwd) for k, v in tool_input.items()}
    if isinstance(tool_input, list):
        return [scoped(v, cwd) for v in tool_input]
    if isinstance(tool_input, str) and tool_input.lower().endswith(FIG_EXT + (".txt",)) and "/" in tool_input:
        a = os.path.abspath(tool_input if os.path.isabs(tool_input) else os.path.join(cwd, tool_input))
        if not any(a.startswith(os.path.join(os.path.abspath(ROOT), d) + os.sep) for d in ("analysis", "talks", "docs")):
            return ""
    return tool_input


def axes_findings(tool_input, cwd):
    """NOTES, never refusals: whether a caption names the axes is a guess from its wording (12-03 refusals of captions
    that did, in other words). The note shows the figure's own axis labels (axis_pairs)."""
    cap = " ".join(_captions(tool_input))
    out = []
    for p in sent_files(tool_input, FIG_EXT):
        if is_deck(p) or is_draft(p) or is_document(p) or (panel_strip(p) and p[:-4].endswith("_legend")) or twin_sent(p if os.path.isabs(p) else os.path.join(cwd, p)) or stem_sent(p) is not None:
            continue
        if axes_missing(cap):
            pairs = axis_pairs(p if os.path.isabs(p) else os.path.join(cwd, p))
            out.append("%s: the caption may not name the axes; the figure's own: %s" % (os.path.basename(p), "; ".join(
                "x %s, y %s" % xy for xy in pairs) if pairs else "not recorded"))
    return out


GREEK = dict(zip("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau upsilon phi "
                 "chi psi omega".split(), "αβγδεζηθικλμνξπρστυφχψω"))
GREEK.update({"varepsilon": "ε", "varphi": "φ", "vartheta": "θ", "ell": "l"})
WORDS = ("log", "ln", "exp", "sin", "cos", "tan", "min", "max", "lim")


def _skeleton(text):
    """text with TeX macros reduced (greek to its letter, \\bar/\\to/... dropped) and Unicode decomposed (NFKD: super/
    subscripts to digits or signs, precomposed bars like u-macron to u plus a mark) with the combining marks removed."""
    import unicodedata
    t = re.sub(r"\\([A-Za-z]+)", lambda m: GREEK.get(m.group(1).lower(), "") if m.group(1).lower() in GREEK
               else (m.group(1) if m.group(1) in WORDS else ""), text)
    t = unicodedata.normalize("NFKD", t)
    return "".join(c for c in t.lower() if not unicodedata.combining(c))


def norm(text):
    """Letters and digits only, lowercase, TeX greek as its letter, Unicode super/subscripts as plain digits, bars and
    arrows gone: '$e^+e^-\\to u\\bar ug$' and 'e+e- -> u(u-bar)g' written in Unicode reduce to the same skeleton."""
    return "".join(c for c in _skeleton(text) if c.isalnum())


GREEK_NAME = {v: k for k, v in GREEK.items() if not k.startswith("var") and k != "ell"}


def _unwrap(text):
    """text with a literal backslash-n (a two-line entry, a caption's line break) turned into a space outside $...$
    math only: inside math it is a macro (\\nu, \\nabla)."""
    return "$".join(x if i % 2 else x.replace("\\n", " ") for i, x in enumerate(text.split("$")))


def symbols(entry):
    """The letter symbols of a legend entry: of its $...$ math when it has any, else of all of it; a symbol is a run of
    letters of the skeleton (TeX macros dropped, \\mathrm{med} kept as med), a Greek letter on its own."""
    entry = _unwrap(entry)
    math = re.findall(r"\$([^$]*)\$", entry)   # words beside math name the curve themselves ("scratch on $V$")
    sk = _skeleton(" ".join(math) if math else entry)
    return [t for run in re.findall(r"[^\W\d_]+", sk) for t in re.findall(r"[α-ω]|[^\W\d_α-ω]+", run)]


def undefined_symbols(entry, caption):
    """The symbols of a legend entry the caption never writes, anywhere (certain: absent from all of it). Presence is
    a substring of the caption's skeleton (med in median; t in "t tbar" or "ttH", which TeX and plain text write
    differently); a Greek letter counts as its name too (σ as sigma). What is written somewhere passes: whether it is
    defined there is wording, never read."""
    sk = _skeleton(_unwrap(caption))
    out = []
    for t in symbols(entry):
        if not (t in sk or (t in GREEK_NAME and GREEK_NAME[t] in sk)) and t not in out:
            out.append(t)
    return out


def defined_in(entry, caption):
    """True unless the caption leaves out a symbol of the entry for certain (undefined_symbols)."""
    return not undefined_symbols(entry, caption)


def plain_words(entry):
    """True when a legend entry names its curve in words: two words of three letters or more outside $...$ math."""
    if len(re.findall(r"[A-Za-z]{3,}", re.sub(r"\$[^$]*\$", " ", entry))) >= 2:
        return True
    # no math at all and every word 2+ letters ("no preprocessing", "Maitre"): needs no definition (2026-12-03)
    return not re.search(r"[$\\^_=<>+*/|0-9]", entry) and bool(re.fullmatch(r"[A-Za-z]{2,}(?: [A-Za-z]{2,})*", entry.strip()))


def sent_stem(path):
    """Basename without extension, _v<n> and a _row, _a/_b/_c, _panel_a.. or target panel (_hist, _ymin, _shat) suffix: target_zgggg_row -> target_zgggg."""
    n = re.sub(r"\.(png|pdf|svg)$", "", os.path.basename(path), flags=re.I)
    return re.sub(r"_(row|panel_[a-c]|[a-c]|hist|ymin|shat)$", "", re.sub(r"_v\d+$", "", n))


def stem_sent(path):
    """Legend entries (None when no record) of figures ever sent with the same basename stem, any age: a redraw keeps
    the legend and axes already sent (2026-12-03, Joaquin: "I asked you to fix the hook")."""
    from urllib.parse import unquote
    st, out = sent_stem(path), None
    try:
        for l in open(SENT_STATE):
            f = l.split()
            if len(f) > 1 and f[1].endswith(".png") and sent_stem(f[1]) == st:
                out = (out or []) + (unquote(f[5]).split("\n") if len(f) > 5 and f[5] != "-" else [])
    except OSError:
        pass
    return out


def legend_file(path):
    return re.sub(r"\.(png|pdf|svg)$", "", path, flags=re.I) + ".legend.txt"


def read_legend(path):
    """(producer script, blob, [warnings], [entries]) of a figure's legend file, None when it has none."""
    p = legend_file(path)
    if not os.path.exists(p):
        return None
    script, blob, warns, labels = "", "", [], []
    for line in open(p, encoding="utf-8").read().splitlines():
        if line.startswith("# producer: "):
            script, _, blob = line[len("# producer: "):].rpartition(" ")
        elif line.startswith("# warn: "):
            warns.append(line[len("# warn: "):])
        elif line.strip() and not line.startswith(("ylabel: ", "xlabel: ", "axes: ", "#")):
            labels.append(line)
    return script, blob, warns, labels


OBJECTIVE = re.compile(r"\\ln\s*\\sigma|\(y\s*-\s*\\mu\)|val[_ ]loss|validation loss|\bNLL\b", re.I)
MEDIAN = re.compile(r"med\b.*(?:\\log|\\ln|log|ln)", re.I | re.S)


def ylabels(path, key="ylabel: "):
    p = legend_file(path)
    if not os.path.exists(p):
        return []
    return [l[len(key):] for l in open(p, encoding="utf-8").read().splitlines() if l.startswith(key)]


# a search axis: the objective against the learning rate, the training step or another searched hyperparameter is no
# result (Joaquin 2026-12-04) and passes; against any other recorded x (D_train, compute, multiplicity, a process) it is
# a result shown in the objective and refused (repo-reviewer 2026-12-04: a val loss against C passed).
SEARCH_X = re.compile(r"\\eta(?![A-Za-z])|\u03b7|learning[- ]rate|\blr\b|\bsteps?\b|N_\{?\\rm\s*steps|\bepochs?\b|batch[- ]size|"
                      r"warm-?up|weight[- ]decay|\btrials?\b|\biterations?\b", re.I)


@functools.lru_cache(maxsize=None)   # one hook process reads it once; a replay many times
def _plot_specs(root=None):
    """{figure base (absolute, no extension): [(xlabel, ylabel)]} of every tools/plot.py spec (*.plot.json) in the
    figure directories: the backfill for figures drawn before ps.save recorded 'axes:' lines."""
    import glob
    root, out = root or ROOT, {}
    for d in ("analysis", "talks", "docs"):
        for f in glob.glob(os.path.join(root, d, "**", "*.plot.json"), recursive=True):
            try:
                sp = json.load(open(f))
                base = sp["out"] if os.path.isabs(sp["out"]) else os.path.join(root, sp["out"])
                out[re.sub(r"\.(png|pdf|svg)$", "", os.path.normpath(base))] = [(sp.get("xlabel") or "", sp.get("ylabel") or "")]
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
    return out


def axis_pairs(p):
    """[(xlabel, ylabel)] per axes of a figure, read for certain: the legend file's 'axes:' lines (ps.save since
    2026-12-04), else its tools/plot.py spec, else one xlabel and one ylabel line; None when not recorded or ambiguous."""
    lf = legend_file(p)
    if os.path.exists(lf):
        ax = [json.loads(l[6:]) for l in open(lf, encoding="utf-8") if l.startswith("axes: ")]
        if ax:
            return [(a.get("x") or "", a.get("y") or "") for a in ax]
    sp = _plot_specs().get(re.sub(r"\.(png|pdf|svg)$", "", os.path.normpath(p), flags=re.I))
    if sp:
        return sp
    xs, ys = ylabels(p, "xlabel: "), ylabels(p)
    return [(xs[0], ys[0])] if len(xs) == 1 and len(ys) == 1 else None


def objective_findings(tool_input, cwd, notes=None):
    """Refusals for a sent figure with an axes whose y is the training objective and whose recorded x is no search axis
    (SEARCH_X), unless the figure also shows the median measure. x not recorded: a note, never a refusal."""
    bad = []
    for p in sent_files(tool_input, (".png", ".pdf")):
        p = p if os.path.isabs(p) else os.path.join(cwd, p)
        ys = ylabels(p)
        if not any(OBJECTIVE.search(y) for y in ys) or any(MEDIAN.search(y) for y in ys):
            continue
        pairs = axis_pairs(p)
        hit = [x or "(an empty x label)" for x, y in pairs or [] if OBJECTIVE.search(y) and x.strip() and not SEARCH_X.search(x)]
        if hit:
            bad.append("%s: y axis is the training objective against %s; CLAUDE.md: every result is shown in "
                       "med|log(|M|^2_pred/|M|^2_true)|, the objective only beside it" % (p, hit[0]))
        elif pairs is None and notes is not None:
            notes.append("%s: y is the training objective, x axis not recorded: not checked" % os.path.basename(p))
    return bad


@functools.lru_cache(maxsize=None)   # one hook process reads it once; a replay many times
def producer_state(script, blob):
    """'committed' when some commit holds `script` at exactly `blob` (the content that drew the figure), 'uncommitted'
    when git says none does or no script drew it ('<interactive>', no blob), 'unknown' when the script is not found
    here or git cannot answer (then the check passes with a note).
    shortcut: only the top-level script is checked, not the repo modules it imports (plot_style, helpers); hash
    those too if an uncommitted helper ever draws a sent figure."""
    if not script or not blob or script == "<interactive>":
        return "uncommitted"
    if not os.path.isfile(script) and "/Foundational_Amplitudes/" in script:
        # drawn on a site (the checkouts of sites/sites.yaml all end in Foundational_Amplitudes): the same file here
        script = os.path.join(ROOT, script.split("/Foundational_Amplitudes/", 1)[1])
    if not os.path.isfile(script):
        return "unknown"
    try:
        r = subprocess.run(["git", "-C", os.path.dirname(script), "log", "-m", "--all", "-1", "--format=%h",
                            "--find-object=" + blob, "--", os.path.basename(script)], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if r.returncode:     # outside every repository no commit holds it; any other git failure cannot tell
        return "uncommitted" if "not a git repository" in r.stderr else "unknown"
    return "committed" if r.stdout.strip() else "uncommitted"


def committed(script, blob):
    """False only when the producer is certainly not committed at the content that drew the figure."""
    return producer_state(script, blob) != "uncommitted"


@functools.lru_cache(maxsize=None)   # one hook process reads it once; a replay many times
def draft_stems(drafts=None):
    """Stems of every figure an \\includegraphics of a .tex under ~/drafts names."""
    import glob
    drafts = drafts or os.path.expanduser("~/drafts")
    out = set()
    for tex in glob.glob(os.path.join(drafts, "**", "*.tex"), recursive=True):
        try:
            body = open(tex, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body):
            out.add(re.sub(r"\.(pdf|png)$", "", os.path.basename(m.group(1).strip())))
    return out


def repo_rel(path):
    """`path` relative to the top of its own checkout (the main one or a worktree: the nearest parent holding .git),
    so the same script compares equal from any checkout; the absolute path when none holds it."""
    p = os.path.realpath(path)
    d = os.path.dirname(p)
    while d != os.path.dirname(d):
        if os.path.exists(os.path.join(d, ".git")):
            return os.path.relpath(p, d)
        d = os.path.dirname(d)
    return p


@functools.lru_cache(maxsize=None)   # one hook process reads it once; a replay many times
def rejected_producers(root=ROOT):
    """{repo-relative path: (entry, Joaquin's words)} of every file an entry's intent record says he rejected
    (`plan intent --rejects`, D534): a figure drawn by one, from any checkout, never reaches him again."""
    try:
        import yaml
        with open(os.path.join(root, "plan", "plan.yaml"), encoding="utf-8") as f:
            d = yaml.load(f, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {}   # 4 MB: C loader 0.2 s vs 3.6 s
    except Exception:
        return {}
    es = d.get("entries", d) if isinstance(d, dict) else d
    es = es.values() if isinstance(es, dict) else es
    out = {}
    for e in es or []:
        for x in (e.get("intent") or []) if isinstance(e, dict) else []:
            if x.get("rejects"):
                out[x["rejects"]] = (e.get("id"), x.get("text"))
    return out


def recent_entries(ttl=1800):
    """Legend entries of figures sent in the last `ttl` s (recorded only by sends that passed, so already defined): a
    batch's later figures may say "same legend" (2026-12-03)."""
    from urllib.parse import unquote
    out = []
    try:
        for l in open(SENT_STATE):
            f = l.split()
            if len(f) > 5 and f[5] != "-" and time.time() - float(f[2]) < ttl:
                out += unquote(f[5]).split("\n")
    except (OSError, ValueError):
        pass
    return out


def panel_strip(path):
    """The legend-strip file <base>_legend.png of a panel set when `path` is <base>_[a-j] or that strip, else ''."""
    m = re.fullmatch(r"(.+)_(?:[a-j]|legend)\.(?:png|pdf|svg)", path, flags=re.I)
    strip = m and m.group(1) + "_legend.png"
    return strip if strip and os.path.exists(legend_file(strip)) else ""


def table_note(ti):
    """NOTE when a caption carries a markdown table (a '|---|' row or 3+ lines starting with '|'); 2026-12-08."""
    for c in _captions(ti):
        ls = [l.strip() for l in c.replace("\\n", "\n").splitlines()]
        if any(re.match(r"\|[\s:|-]*-[\s:|-]*\|?$", l) for l in ls) or sum(l.startswith("|") for l in ls) >= 3:
            return ['caption carries a table of plotted values; Joaquin 2026-12-08: "why are you sending me a table of '
                    'the plotted values with the figure?" - the figure carries the numbers, say in words only what it shows']
    return []


def _captions(x):
    if isinstance(x, dict):
        return [c for k, v in x.items() for c in ([v] if k == "caption" and isinstance(v, str) else _captions(v))]
    return [c for v in x for c in _captions(v)] if isinstance(x, list) else []


TF32_SINCE = 1796730660.0    # D885, 2026-12-08T12:51


def tf32_findings(tool_input, cwd):
    """D885 ("Don't even mention TF32"): a refusal for a caption, or a sent figure's legend file, that says TF32."""
    if time.time() < TF32_SINCE:
        return []                                  # sends before the decision are replayed unchanged
    bad = ["caption mentions TF32: Joaquin's D885 is \"Don't even mention TF32\"; remove it" for c in _captions(tool_input)
           if re.search("tf32", c, re.I)]
    for p in sent_files(tool_input, (".png", ".pdf")):
        p = p if os.path.isabs(p) else os.path.join(cwd, p)
        try:
            if re.search("tf32", open(legend_file(p), encoding="utf-8").read(), re.I):
                bad.append("%s: legend file mentions TF32: D885 is \"Don't even mention TF32\"; redraw without it" % p)
        except OSError:
            pass
    return bad


# when ps.save began writing each record (git log -S on plot_style.py): a figure older than that cannot have one
LEGEND_SINCE = 1794861266    # cfe97bf57, 2026-11-16 21:34:26 +0100: <base>.legend.txt
LAYOUT_SINCE = 1796001962    # 0970189d2, 2026-11-30 02:26:02 +0100: <base>.layout.json
NOTES = []                   # non-blocking lines of the current send, shown with the legend entries
# a recorded style warning refuses only when it is measured (length, a figure-level legend, a panel file of
# save_panels); the wording-based ones (ratio panel, bookkeeping word, phrase label) are notes
CERTAIN_WARN = ("legend entry", "outside legend", "a panel file or a legend strip")


def _mtime(p):
    try:
        return os.path.getmtime(p)
    except OSError:
        return float("inf")     # a missing file is no old figure


def legend_findings(tool_input, cwd, drafts=None):
    """([refusal lines], [legend lines shown]) for the figures of a SendUserFile call (see the legend rule)."""
    cap_text = " ".join(_captions(tool_input) + recent_entries())   # a caption of any file of the call counts for all
    bad, shown, stems = [], [], None
    rejects = None
    for p in sent_files(tool_input, (".png", ".pdf")):
        p = p if os.path.isabs(p) else os.path.join(cwd, p)
        if twin_sent(p) or already_sent(p) or is_deck(p) or is_draft(p) or is_run_plot(p) or "run_plots" in os.path.normpath(p).split(os.sep):
            continue                              # (already_sent: these exact bytes reached him before, e.g. a v1 beside its redraw)
        if p.lower().endswith(".pdf") and (is_document(p) or not os.path.abspath(p).startswith(os.path.abspath(ROOT) + os.sep)):
            continue                              # a PDF outside the checkout, or of several pages, is a document
        pset = panel_strip(p)      # a ps.save_panels file or its ps.shared_legend strip: the draft's own format
        stems = draft_stems(drafts) if stems is None else stems
        lg0 = read_legend(p)
        made_by_tool = lg0 is not None and os.path.basename(lg0[0]) == "draft_figure.py"   # the figure itself
        stem = re.sub(r"\.(png|pdf)$", "", os.path.basename(p), flags=re.I)
        if not pset and not made_by_tool and stem in stems and re.search(r"_(?:[a-j]|legend)$", stem):
            bad.append("%s: a figure of the paper draft: make it standalone with tools/draft_figure.py <label> "
                       "(legend strip plus panels, no caption) and send that file, never the loose panel" % p)
            continue
        lg = read_legend(p)
        if lg is None:
            if _mtime(p) <= LEGEND_SINCE:
                NOTES.append("%s: drawn before ps.save wrote legend files: legend not checked" % os.path.basename(p))
                continue
            bad.append("%s: no %s: not drawn through ps.save by a committed tool (an ad hoc montage or a hand-saved "
                       "image); draw it with a committed script. If this is compiled pages of the paper draft (a document, "
                       "not a figure), name it draft_<something>.pdf and send it again; draft_*.pdf is never linted "
                       "as a figure." % (p, os.path.basename(legend_file(p))))
            continue
        script, blob, warns, labels = lg
        try:
            lay = json.load(open(re.sub(r"\.(png|pdf|svg)$", "", p, flags=re.I) + ".layout.json"))
        except (OSError, ValueError):
            lay = None
        if lay is None and pset and stem.endswith("_legend"):
            pass                                   # the strip is a legend alone: no axes to lay out
        elif lay is None and made_by_tool:
            NOTES.append("%s: layout checked on its panels at save" % os.path.basename(p))   # draft_figure.py compiles saved panels, writes no .layout.json
        elif lay is None and _mtime(p) <= LAYOUT_SINCE:
            NOTES.append("%s: drawn before ps.save wrote layout records: layout not checked" % os.path.basename(p))
        elif lay is None:
            bad.append("%s: no .layout.json: not saved by the current ps.save; redraw it" % p)
        elif lay.get("outside_text") or lay.get("rotated_ticks") or not lay.get("legend_inside"):
            bad.append("%s: layout record shows text off the canvas %s, %s rotated tick labels, or a legend outside "
                       "its axes: redraw it" % (p, lay.get("outside_text"), lay.get("rotated_ticks")))
        if lay and lay.get("number_cells"):
            bad.append("%s: a table or grid of numbers drawn as an image (%d annotated cells): plot the quantities "
                       "themselves (CLAUDE.md: a result reaches Joaquin as a plot, never a table or grid of numbers)"
                       % (p, lay["number_cells"]))
        if script and rejects is None:
            rejects = rejected_producers()       # read only when a sent figure names a producer
        rej = rejects.get(repo_rel(script)) if script else None
        if rej:
            bad.append('%s: drawn by %s, which Joaquin rejected on %s ("%s"): draw it with the tool his reference '
                       'calls for (plan brief %s, first lines)' % (p, script, rej[0], rej[1], rej[0]))
            continue
        st = producer_state(script, blob)
        if st == "uncommitted":
            bad.append("%s: drawn by %s, not committed at the content that drew it: commit the script and redraw"
                       % (p, script or "no script"))
        elif st == "unknown":
            NOTES.append("%s: producer %s not found here: commit not checked" % (os.path.basename(p), script))
        for w in warns:
            if pset and w.startswith("a panel file or a legend strip"):
                continue
            (bad if w.startswith(CERTAIN_WARN) else NOTES).append("%s: %s" % (p if w.startswith(CERTAIN_WARN) else os.path.basename(p), w))
        if pset and not stem.endswith("_legend"):
            labels = labels + (read_legend(pset) or (0, 0, 0, []))[3]     # the strip's entries stand for all panels
        shown.append("%s: %s" % (os.path.basename(p), " | ".join(labels) if labels else "(no legend)"))
        old = stem_sent(p) or []
        miss = ["%s (%s)" % (l, ", ".join(undefined_symbols(l, cap_text))) for l in labels
                if norm(l) and not plain_words(l) and l not in old and not defined_in(l, cap_text)]
        if miss:    # caption wording: a note, never a refusal (Joaquin 2026-12-04)
            NOTES.append("%s: the caption never writes these symbols of its legend entries: %s (the legend holds: %s)"
                         % (os.path.basename(p), " | ".join(miss), " | ".join(labels)))
    return bad, shown


REFUSED_TTL = 120   # seconds a refused figure blocks later sends
# SEND_SENT_STATE: a test's own record (a test send must never enter the live delivery record: 186 /tmp lines by 2026-12-13)
SENT_STATE = os.environ.get("SEND_SENT_STATE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".sent_figs")


def legend_hash(path):
    """sha1 of the legend file without its '# producer' line (a redraw changes that line), '' when there is none."""
    import hashlib
    p = legend_file(path)
    if not os.path.exists(p):
        return ""
    body = "\n".join(l for l in open(p, encoding="utf-8").read().splitlines() if not l.startswith(("# producer", "# data:")))
    return hashlib.sha1(body.encode()).hexdigest()


def data_line(path):
    """The '# data:' hash ps.save wrote into the legend file, '' when there is none."""
    p = legend_file(path)
    if not os.path.exists(p):
        return ""
    return next((l[7:].strip() for l in open(p, encoding="utf-8") if l.startswith("# data:")), "")


def resend_findings(tool_input, cwd):
    """Notes for evaluate, never refusals: a png last sent with the same legend and data hash may be a restyle he asked
    for (font, colour, marker) or an unchanged resend; the files cannot tell which (only the png bytes differ)."""
    last = {}
    try:
        for l in open(SENT_STATE):
            f = l.split()
            if len(f) >= 2:
                last[f[1]] = (f[3] if len(f) > 3 and f[3] != "-" else "", f[4] if len(f) > 4 and f[4] != "-" else "")
    except OSError:
        return []
    out = []
    # a caption line 'Resent unchanged: <why>' (a figure inside a result that carries it) lets an identical resend pass
    if any(l.lstrip().startswith("Resent unchanged:") for c in _captions(tool_input) for l in c.replace("\\n", "\n").splitlines()):
        return []
    for p in sent_files(tool_input, (".png",)):
        p = p if os.path.isabs(p) else os.path.join(cwd, p)
        h, d, b = legend_hash(p), data_line(p), os.path.basename(p)
        if h and d and last.get(b) == (h, d) and already_sent(p):
            out.append("%s was sent before with the same png bytes (sha1), legend and plotted data: resend only what he asked for." % b)
    return out


def _sha(path):
    import hashlib
    try:
        return hashlib.sha1(open(path, "rb").read()).hexdigest()
    except OSError:
        return ""


def already_sent(path):
    """True when these exact png bytes were sent before (the send record's sha1): the version he already has."""
    if not path.lower().endswith(".png"):
        return False
    sha = _sha(path)
    try:
        return bool(sha) and any(l.split()[:1] == [sha] for l in open(SENT_STATE))
    except OSError:
        return False


def sent_entries(path):
    """Legend entries of a figure on disk, None when it has no legend file."""
    lg = read_legend(path)
    return None if lg is None else lg[3]


def same_figure_record(path):
    """The fields of the latest send record of this same figure, None when there is none: the record's full path (7th
    column, written since 2026-12-04) is this path, or this path with a _v<n> suffix added or dropped in the same
    directory. A name shared only by prefix, or an old record without its path, is no certain match."""
    from urllib.parse import unquote
    p = os.path.realpath(path)
    d, n = os.path.split(re.sub(r"\.png$", "", p, flags=re.I))
    key = re.sub(r"_v\d+$", "", n)
    last = None
    try:
        for l in open(SENT_STATE):
            f = l.split()
            if len(f) < 7 or not f[1].endswith(".png"):
                continue
            rd, rn = os.path.split(re.sub(r"\.png$", "", unquote(f[6]), flags=re.I))
            if rd == d and re.sub(r"_v\d+$", "", rn) == key:
                last = f
    except OSError:
        return None
    return last


TYPED_CACHE = os.path.join(ROOT, ".claude", ".typed_quotes.json")


def said_minute(quote):
    """'YYYY-MM-DDTHH:MM' (UTC) of the first time Joaquin typed `quote` (site's user_said, the search `site decide`
    uses, over FA's interactive sessions of the last 30 days), None when he never did. Answers are cached: a quote is
    relayed after he typed it, so a miss stays a miss. (Moved here from tools/plan.py, retired in design H12.)"""
    k = re.sub(r"\s+", " ", quote).strip().lower()
    try:
        cache = json.load(open(TYPED_CACHE))
    except (OSError, ValueError):
        cache = {}
    if k in cache:
        return cache[k]
    import importlib.machinery, importlib.util, shutil
    path = shutil.which("site")
    spec = importlib.util.spec_from_file_location("site_tool", path, loader=importlib.machinery.SourceFileLoader("site_tool", path))
    site = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(site)
    ts = [x for x in site.user_said(quote, "FA") if x and x != "?"]
    if not ts:
        return None
    cache[k] = min(ts)[:16]
    try:
        tmp = TYPED_CACHE + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(cache, fh)
        os.replace(tmp, TYPED_CACHE)
    except OSError:
        pass
    return cache[k]


def _labels_quote_ok(tool_input):
    """A caption holding 'Labels changed: "<his words>"' (anywhere) whose words Joaquin typed (said_minute)
    overrides the check (a hook cannot see a session's env var, 2026-12-04)."""
    cap = " ".join(_captions(tool_input)).replace("\\n", "\n")
    for m in re.finditer(r'Labels changed:\s*["\u201c]([^"\u201d]{12,})["\u201d]', cap, re.I):
        if said_minute(m.group(1)):
            return True
    return False


def _asked_again_ok(tool_input, ev=None):
    """A caption line 'Asked again: "<his words>"' whose words Joaquin typed (said_minute, the search `site decide`
    uses) lets an unchanged figure be sent again (2026-12-06, D857)."""
    cap = " ".join(_captions(tool_input)).replace("\\n", "\n")
    for m in re.finditer(r'Asked again:\s*["\u201c]([^"\u201d]{12,})["\u201d]', cap, re.I):
        q = re.sub(r"\s+", " ", m.group(1)).strip().lower()
        if any(q in re.sub(r"\s+", " ", t).lower() for t in last_user_texts(ev or {}, 3)) or said_minute(m.group(1)):
            return True
    return False


def last_user_texts(ev, n=3, tail=4 << 20):
    """Joaquin's last n typed messages in the event's transcript, newest first ([] when unreadable); tool results are no message."""
    path = ev.get("transcript_path") or ""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - tail))
            lines = f.read().decode("utf-8", "ignore").splitlines()
    except OSError:
        return []
    out = []
    for l in reversed(lines):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        c = (r.get("message") or {}).get("content")
        if r.get("type") != "user" or r.get("isSidechain"):
            continue
        t = c if isinstance(c, str) else " ".join(b.get("text", "") for b in c or [] if isinstance(b, dict) and b.get("type") == "text")
        if t.strip():
            out.append(t)
            if len(out) == n:
                break
    return out


def last_user_text(ev):
    return (last_user_texts(ev, 1) or [""])[0]


def asked_in_last_message(ev, path):
    """His last message asks for this figure again: 'again' / 'resend', or 'send' with the figure's basename stem."""
    t = " ".join(last_user_texts(ev, 3)).lower()   # "????" after the ask still stands for it
    if re.search(r"show me|final version|\bfigures?\b|\bresults?\b", t):   # asks to see results again (2026-12-21)
        return True
    stem = re.sub(r"(_v\d+)?\.png$", "", os.path.basename(path), flags=re.I).lower()
    return bool(re.search(r"\bagain\b|re-?send", t) or (re.search(r"\bsend", t) and
                (stem in t or stem.replace("_", " ") in t)))


def label_findings(tool_input, cwd):
    """Refusals for a png that redraws the same figure (same_figure_record) with legend entries that are not the sent
    ones or a subset of them in the same order (2026-12-03, Joaquin: "I didn't ask you to change the labels of the
    curves"); the sent entries are the ones the record stored. Overridden by his words quoted after 'Labels changed:'."""
    from urllib.parse import unquote
    if os.environ.get("SEND_LABELS_OK"):
        return []
    bad = []
    for p in sent_files(tool_input, (".png",)):
        p = p if os.path.isabs(p) else os.path.join(cwd, p)
        new = sent_entries(p)
        if new is None or panel_strip(p) or already_sent(p):
            continue            # a panel file or strip is not a redraw of the whole figure
        f = same_figure_record(p)
        if not f or f[5] == "-":
            continue            # no certain earlier version, or it had no legend entries recorded
        old = unquote(f[5]).split("\n")
        it = iter(old)
        nit = iter(new)
        if all(e in it for e in new) or all(e in nit for e in old) or _labels_quote_ok(tool_input):   # arms dropped or entries added (sent ones kept, same order) pass (2026-12-03, 2026-12-04)
            continue
        bad.append("%s: its legend [%s] differs from the sent %s ([%s]); a redraw keeps the labels he was sent "
                   "unless he asked for the change. Add to the caption Labels changed: \"<his words asking for it>\" "
                   "(verbatim) to send anyway." % (os.path.basename(p), " | ".join(new), f[1], " | ".join(old)))
    return bad


SENT_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".sent_data")   # <png sha1>.json: data.json at send


def data_file(path):
    return re.sub(r"\.(png|pdf|svg)$", "", path, flags=re.I) + ".data.json"


def _series(data):
    """{(axes, label, k): [[x, y], ...]} of a data.json (k: the label's occurrence on that axes); an old file without
    labels names its artists 'artist <j>'."""
    out = {}
    for i, ax in enumerate(data or []):
        seen = {}
        for j, a in enumerate(ax):
            lab, xy = (a.get("label"), a.get("xy")) if isinstance(a, dict) else ("artist %d" % j, a)
            k = seen[lab] = seen.get(lab, -1) + 1
            out[(i, lab, k)] = xy or []
    return out


def _same(u, v):
    f = lambda x: x != x or abs(x) == float("inf")      # nan, inf
    return all((f(a) and f(b) and str(a) == str(b)) or (not f(a) and not f(b) and abs(a - b) <= 1e-9 * max(abs(a), abs(b), 1e-300))
               for a, b in zip(u, v)) and len(u) == len(v)


def point_changes(old, new):
    """[(label, text)] for each series whose plotted points differ between two data.json contents: the points moved
    (x: old y -> new y), added or removed, by artist label (D778 (e): a redraw changes only what Joaquin asked)."""
    g = lambda v: "%.4g" % v
    A, B = _series(old), _series(new)
    out = []
    for key in list(A) + [k for k in B if k not in A]:
        a, b = A.get(key), B.get(key)
        if a is not None and b is not None and len(a) == len(b) and all(_same(p, q) for p, q in zip(a, b)):
            continue
        if a is None or b is None:
            out.append((key[1], "%s (panel %d): series %s" % (key[1], key[0] + 1, "added" if a is None else "removed")))
            continue
        bx = {g(p[0]): p for p in b}
        ax_ = {g(p[0]): p for p in a}
        pts = ["x=%s: %s -> %s" % (x, g(ax_[x][1]), g(bx[x][1])) for x in ax_ if x in bx and not _same(ax_[x], bx[x])]
        pts += ["x=%s removed" % x for x in ax_ if x not in bx] + ["x=%s added (%s)" % (x, g(bx[x][1])) for x in bx if x not in ax_]
        out.append((key[1], "%s (panel %d): %s" % (key[1], key[0] + 1, "; ".join(pts) or "points reordered")))
    return out


def sent_data(path):
    """The data.json content stored when this same figure (same_figure_record) was last sent, and that figure's
    basename; (None, name) when it was sent before data was stored, (None, None) when it was never sent."""
    f = same_figure_record(path)
    if not f:
        return None, None
    try:
        return json.load(open(os.path.join(SENT_DATA, f[0] + ".json"))), f[1]
    except (OSError, ValueError):
        return None, f[1]


def changed_points_findings(tool_input, cwd):
    """A redraw of a sent figure whose plotted points moved names each moved series after 'Changed points:' in its
    caption (2026-12-04, Joaquin: "the scratch V/B is lower in the new one with no explanation"; D778 (e)). Certain
    only when this same figure's sent data was stored and its data.json is on disk: the moved series are computed
    (point_changes); otherwise a note."""
    cap = " ".join(_captions(tool_input)).replace("\\n", "\n")
    m = re.search(r"changed points:(.*)", cap, re.I | re.S)
    bad = []
    for p in sent_files(tool_input, (".png",)):
        p = p if os.path.isabs(p) else os.path.join(cwd, p)
        if already_sent(p):
            continue
        old, name = sent_data(p)
        if name is None:
            continue
        try:
            ch = point_changes(old, json.load(open(data_file(p)))) if old is not None else None
        except (OSError, ValueError):
            ch = None
        if ch is None:
            if not m:
                NOTES.append("%s: %s was sent before; no stored data to diff, so the moved points are not checked"
                             % (os.path.basename(p), name))
            continue
        ch = [(lab, t) for lab, t in ch if isinstance(lab, str) and not lab.startswith("_") and lab != "None"]
        miss = [t for lab, t in ch if not (m and defined_in(lab, m.group(1)))]
        if miss:
            bad.append("%s: against the sent %s these points moved; the caption's \"Changed points:\" names each "
                       "moved series by its legend label, with why (a redraw changes only what Joaquin asked):\n    %s"
                       % (os.path.basename(p), name, "\n    ".join(miss)))
    return bad


def record_sent(files, cwd):
    """Append '<sha1> <basename> <time> <legend> <data> <entries> <path>' per sent png: stop_conditions.figures_handed_back
    compares bytes, not mtimes."""
    import hashlib, time
    from urllib.parse import quote
    try:
        with open(SENT_STATE, "a") as f:
            for p in files:
                p = p if os.path.isabs(p) else os.path.join(cwd, p)
                if p.lower().endswith(".pdf") and os.path.isfile(p):   # stop_conditions.latex_pdfs_sent reads it
                    sha = hashlib.sha1(open(p, "rb").read()).hexdigest()
                    f.write("%s %s %d - - - %s\n" % (sha, os.path.basename(p), time.time(), quote(os.path.realpath(p))))
                    continue
                if p.lower().endswith(".png") and os.path.isfile(p):
                    from urllib.parse import quote
                    ents = sent_entries(p)
                    sha = hashlib.sha1(open(p, "rb").read()).hexdigest()
                    f.write("%s %s %d %s %s %s %s\n" % (sha, os.path.basename(p), time.time(), legend_hash(p) or "-",
                                                data_line(p) or "-", quote("\n".join(ents)) if ents else "-",
                                                quote(os.path.realpath(p))))   # the full path: two figs may share a name
                    if os.path.exists(data_file(p)):     # the plotted points as sent: the next redraw is diffed against them
                        import shutil
                        os.makedirs(SENT_DATA, exist_ok=True)
                        shutil.copyfile(data_file(p), os.path.join(SENT_DATA, sha + ".json"))
    except OSError:
        pass


def sent_files(tool_input, exts=(".png", ".pdf")):
    """Every .png/.pdf path (or exts) in the tool input, whatever its field is called."""
    out = []
    def walk(x):
        if isinstance(x, str):
            if x.lower().endswith(exts):
                out.append(x)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(tool_input)
    return out


def main(argv):
    terms = glossary()
    if argv[1:2] == ["--changes"]:      # the points a figure moved against its family's last sent version
        old, name = sent_data(argv[2])
        if old is None:
            print("no stored data of a sent version" + (" (%s was sent before data was stored)" % name if name else ""))
            return 1
        ch = point_changes(old, json.load(open(data_file(argv[2]))))
        print("against the sent %s:\n" % name + ("\n".join(t for _, t in ch) or "no plotted point moved"))
        return 0
    if argv[1:2] == ["--scan"]:
        bad = [l for p in argv[2:] for l in check(p, terms)]
        print("\n".join(bad) if bad else "clean")
        return 1 if bad else 0
    try:
        ev = json.load(sys.stdin)
    except ValueError:
        return 0
    if ev.get("tool_name") == "Read":
        return read_gate(ev, terms)
    if ev.get("tool_name") != "SendUserFile":
        return 0
    # figures arrive in order (2026-11-30): after a refusal, a send within REFUSED_TTL that lacks the refused file gets a note
    import time
    cwd = ev.get("cwd") or ROOT
    mp = os.path.join(os.environ.get("SEND_CHECK_STATE") or os.path.expanduser("~/.cache"),
                      "send_check_refused_%s.json" % re.sub(r"\W", "_", str(ev.get("session_id") or "none")))
    files = {os.path.abspath(p if os.path.isabs(p) else os.path.join(cwd, p))
             for p in sent_files(scoped(ev.get("tool_input") or {}, cwd), FIG_EXT)}
    try:
        mk = json.load(open(mp)) if ev.get("session_id") else None
        if mk and time.time() - mk["time"] >= REFUSED_TTL:
            mk = None
    except (OSError, ValueError, KeyError):
        mk = None
    if mk and not files & set(mk["files"]):   # a note: a fix may go under another name, or the figure be dropped
        NOTES.append("an earlier figure was refused %d s ago (%s): figures reach him in order"
                     % (time.time() - mk["time"], ", ".join(os.path.basename(f) for f in mk["files"])))
    rc = evaluate(ev, terms, cwd)
    if not ev.get("session_id"):
        return rc                      # no session to key the marker by
    try:
        if rc == 2:
            os.makedirs(os.path.dirname(mp), exist_ok=True)
            json.dump({"files": sorted(files), "time": time.time()}, open(mp, "w"))
        elif mk:
            os.remove(mp)
    except OSError:
        pass
    return rc


def read_gate(ev, terms):
    """PreToolUse(Read), main session only (no agent_id): opening a figure of the checkout shows it to Joaquin
    (2026-12-01 08:43, "You literally just sent a figure"), so it must pass this check first, caption aside: its text,
    its legend file, layout record, style warnings and committed producer. Agents read freely; files outside the
    checkout (his own images) and other types pass."""
    p = (ev.get("tool_input") or {}).get("file_path") or ""
    if ev.get("agent_id") or not p.lower().endswith((".png", ".pdf")):
        return 0
    p = os.path.abspath(p)
    if not p.startswith(os.path.abspath(ROOT) + os.sep):
        return 0
    lg, _shown = legend_findings({"files": [p]}, ROOT)
    bad = check(p, terms) + [x for x in lg if "the caption never writes" not in x]
    if not bad:
        return 0
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext":
          "send_check note (not a refusal): opening a figure in the main session shows it to Joaquin, and this one has "
          "findings; its owner redraws it first:\n  " + "\n  ".join(bad)}}))
    return 0


def forbidden_figs(files, root=None):
    """Refusal lines for sent files whose basename matches a glob of .claude/forbidden_figs.txt (`<glob> D<n> <reason>`)."""
    import fnmatch
    try:
        rows = [l.split(None, 2) for l in open(os.path.join(root or ROOT, ".claude", "forbidden_figs.txt"))
                if l.strip() and not l.startswith("#")]
    except OSError:
        return []
    return ["%s: forbidden by %s (%s)" % (f, r[1], r[2].strip() if len(r) > 2 else "")
            for f in files for r in rows if len(r) > 1 and fnmatch.fnmatch(os.path.basename(f), r[0])]


def crowded_findings(ti, cwd):
    """Notes: a panel of <base>.data.json with more than 4 labelled arms (a label not starting with "_"), or an
    overlap recorded by plot_style.save in <base>.layout.json (display space needs the drawn figure)."""
    out = []
    for p in sent_files(ti, (".png",)):
        p = p if os.path.isabs(p) else os.path.join(cwd, p)
        try:
            for i, ax in enumerate(json.load(open(data_file(p)))):
                n = len({a.get("label") for a in ax if isinstance(a, dict) and a.get("label") is not None
                         and not str(a["label"]).startswith("_")})
                if n > 4:
                    out.append("%s: crowded, axes %d draws %d arms (more than 4); split or thin it" % (os.path.basename(p), i, n))
        except (OSError, ValueError):
            pass
        try:
            out += ["%s: %s" % (os.path.basename(p), c) for c in json.load(open(p[:-4] + ".layout.json")).get("crowded", [])
                    if "marker size" in c]
        except (OSError, ValueError):
            pass
    return out


def evaluate(ev, terms, cwd):
    """2 and the refusals on stderr when a check read a violation for certain; else 0, the figure recorded, and the
    legend entries and notes (never blocking) given back as context."""
    raw = ev.get("tool_input") or {}     # every file sent is recorded, linted or not (12-04: backups/ sends went unrecorded)
    ti = scoped(raw, cwd)
    if len({f for f in sent_files(ti) if f.lower().endswith(".png")}) > 1:
        NOTES.append("one figure per SendUserFile call, each with its own caption (CLAUDE.md: a caption that stands alone)")
    bad = []
    for p in sent_files(ti):
        p = p if os.path.isabs(p) else os.path.join(cwd, p)
        bad += [] if already_sent(p) else check(p, terms)
    # D857: an unchanged resend (same bytes, legend, data) is refused unless his last message asks for it again or a caption
    # line 'Asked again: "<his words>"' he typed says so
    rs = [] if _asked_again_ok(ti, ev) else resend_findings(ti, cwd)
    resent = [l for l in rs if not asked_in_last_message(ev, l.split()[0])]
    NOTES.extend(l + " (his last message asks to see results; sent as a note)" for l in rs if l not in resent)
    NOTES.extend(table_note(ti))
    NOTES.extend(crowded_findings(ti, cwd))
    NOTES.extend(axes_findings(ti, cwd))
    lg, shown = legend_findings(ti, cwd)
    lg += objective_findings(ti, cwd, NOTES)
    NOTES.extend(label_findings(ti, cwd) + changed_points_findings(ti, cwd))   # notes, never refusals (2026-12-04)
    # a hook blocks only on a certain fact (CLAUDE.md, 2026-12-04): a missing png or its missing .pdf twin; the rest is notes
    fatal = [os.path.join(cwd, p) + ": file does not exist" for p in sent_files(ti, (".png",))
             if not os.path.exists(p if os.path.isabs(p) else os.path.join(cwd, p))]
    fatal += [l for l in bad if "no sibling .pdf" in l]
    fatal += forbidden_figs(sent_files(ti))
    fatal += resent
    fatal += tf32_findings(ti, cwd)
    NOTES.extend(l for l in lg + bad if l not in fatal)
    if fatal:
        sys.stderr.write("send_check: " + "\n  ".join(fatal) + "\n")
        return 2
    record_sent(sent_files(raw), cwd)
    ctx = (["send_check: legend entries sent:"] + shown if shown else []) + (["send_check notes (not refusals):"] + NOTES if NOTES else [])
    if ctx:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": "\n".join(ctx)}}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
