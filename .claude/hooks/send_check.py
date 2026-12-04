#!/usr/bin/env python3
"""PreToolUse hook for SendUserFile: a figure or deck that reaches the user reads on its own (2026-10-27, the user:
"the rules say that your figures should be understandable and self contained ... And no cryptic unexplained names
too. So it's a general problem"; CLAUDE.md 0e).

For each file the tool call names: a .png is read through its sibling .pdf (every figure ships as both; a .png
without one is refused), a .pdf (figure or deck) through pdftotext, page by page. The send is refused (exit 2) when
the text holds, on any page:
  - an identifier with an underscore (snake_case, a config key, a file stem); a math subscript (one letter, then up
    to three characters: s_0, m_k, c_v) is not one, so formulas keep their symbols;
  - a code-like token that lost its underscore in the PDF (TeX draws \\_ as a rule, so "catalog\\_v3" extracts as
    "catalog v3"): a short lowercase stem glued to digits, such as v3, tp3, pp13 (a math word glued to digits, min2pi from "min 2p_i p_j", is mathtext residue, not one);
  - a run id (FA-<site>-<hash>, trial_NNNN) or a bare hex hash;
  - a recipe or arm prefix (tp3_, tp2_, v3_, v4_, pp13_, dc_, zz_);
  - a held-out axis code (H1..H9 with any suffix, H2p5, H7E, H7c, XV3, XV4) or a decision or event code (D12, E345);
  - a label with "ratio" or "gain" that is not written as a formula a/b, or a "/" with one side empty (a quantity is math, never spelled out in words)
    on one side.

Axes rule (2026-11-07, the user: "what is the x axis in the top plots?"): a figure (.png, .pdf, .svg) sent with a
`caption` is also refused unless the caption names both axes: an x description ("x axis/axes", "x-axis", "x:",
"horizontal", or an x followed later by "against") and a y description ("y axis/axes", "y-axis", "y:", "vertical"); the
pattern "<y quantity> against <x quantity>" gives both. When the caption names panels "(a)", "(b)", ..., each
panel's text must do so (a text before the first letter counts for all panels, so a shared "x axis ..." sentence
there is enough).

Legend rule (2026-11-16, Joaquin: "why do you not do something about it instead of fixing each individual occurrence
of the mistake?"): every figure (.png, .pdf) other than a deck, a draft or a run's own plot is read through
<base>.legend.txt, which plot_style.save and legend_strip write beside it. The send is refused when that file is
missing (the figure was not drawn through ps.save: an ad hoc montage or a hand-saved image), when the script it names
is not committed at the content that drew it (git blob), when the save recorded a style warning (a legend entry over
two lines of 40 characters, a ratio panel that is not a hist_ratio inset, a panel file or a legend strip of its own:
Joaquin 2026-11-17, one file per figure with its legend inside), or when the caption leaves a symbol entry undefined:
an entry in plain words (two words of three letters or more outside math) names its curve itself (Joaquin 2026-11-17,
figures read without the text); any other entry, reduced to its letters and digits, TeX symbols as their Unicode
letters, must appear in the caption reduced the same way. The legend entries are shown at every send. A panel file or
legend strip the paper draft includes (an includegraphics stem ending in _a.._j or _legend, of a .tex under ~/drafts)
is never sent loose: it goes as made by tools/draft_figure.py <label>; a one-file draft figure goes as itself.

A term listed in docs/glossary.txt (term<TAB>plain definition) is allowed, in its underscore or its spaced form.

Read-only use: python3 .claude/hooks/send_check.py --scan FILE... prints the findings (a .txt file is read as one
page, for tests) and exits 1 when there are any; --changes FIG.png prints the points it moved against the last sent
figure of its family (the "Changed points:" line a resend needs).
"""
import time
import json, os, re, subprocess, sys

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


def findings(text, terms, slash=True):
    """[(what, string)] in the order found, each string once."""
    out, seen = [], set()
    clean = mask(text, terms)
    for line, raw in zip(clean.splitlines(), text.splitlines()):   # masking keeps lengths and newlines
        taken = []                         # spans already reported by a higher-priority rule
        for what, rx in RULES:
            for m in rx.finditer(line):
                if any(a < m.end() and m.start() < b for a, b in taken):
                    continue
                taken.append(m.span())
                if m.group(0) not in seen:
                    seen.add(m.group(0))
                    out.append((what, m.group(0)))
        s = raw.strip()                  # unmasked: a glossary term names a side of a ratio
        if RATIO.search(s) and not BOTH_SIDES.search(s):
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
    lg = read_legend(path)    # PDF text garbles mathtext and wraps: the '/' rule reads the legend entries, as written
    for n, t in pp:
        for what, s in findings(t, terms, slash=lg is None):
            lines.append("%s, page %d: %s: %r" % (path, n, what, s))
    for e in (lg[3] if lg else []):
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
    cap = " ".join(_captions(tool_input))
    out = []
    for p in sent_files(tool_input, FIG_EXT):
        if is_deck(p) or is_draft(p) or is_document(p) or (panel_strip(p) and p[:-4].endswith("_legend")) or twin_sent(p if os.path.isabs(p) else os.path.join(cwd, p)) or stem_sent(p) is not None:
            continue
        if axes_missing(cap):
            out.append("%s: its caption must say what the x and y axes are (e.g. \"x axis: ..., y axis: ...\" or "
                       "\"<y quantity> against <x quantity>\", for each panel)" % p)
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


def defined_in(entry, caption):
    """True when the caption holds the legend entry's skeleton (see norm). A process entry (with an arrow) must also not
    run on into more letters of the caption: 'q qbar -> Z g' is not defined by 'q qbar -> Z g g'."""
    entry = " ".join(entry.replace("\\n", " ").split())   # a two-line entry is written with a literal backslash-n
    caption = caption.replace("\\n", " ")
    ne = norm(entry)
    if ne not in norm(caption):
        return False
    if not re.search(r"\\to\b|→|\\rightarrow", entry):
        return True
    sk = _skeleton(caption)
    idx = [i for i, c in enumerate(sk) if c.isalnum()]
    nc = "".join(sk[i] for i in idx)
    for m in re.finditer(re.escape(ne), nc):
        end = idx[m.end() - 1] + 1
        if end >= len(sk) or not sk[end].isalpha():
            return True
    return False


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
        elif line.strip() and not line.startswith(("ylabel: ", "xlabel: ", "#")):
            labels.append(line)
    return script, blob, warns, labels


OBJECTIVE = re.compile(r"\\ln\s*\\sigma|\(y\s*-\s*\\mu\)|val[_ ]loss|validation loss|\bNLL\b", re.I)
MEDIAN = re.compile(r"med\b.*(?:\\log|\\ln|log|ln)", re.I | re.S)


def ylabels(path, key="ylabel: "):
    p = legend_file(path)
    if not os.path.exists(p):
        return []
    return [l[len(key):] for l in open(p, encoding="utf-8").read().splitlines() if l.startswith(key)]


# a loss against the learning rate (an HPO search) or the training step (a training curve) is no result axis (Joaquin 2026-12-04)
LR_STEP_X = re.compile(r"\\eta\b|\u03b7|learning rate|training step|N_\{?\\rm steps|\bsteps?\b", re.I)
CAPTION_X = re.compile(r"\bx\s*(?:axis|-axis)?\s*[:=]\s*([^,;.]*)|\bagainst\s+(?:the\s+)?([^,;.]*)", re.I)


def lr_or_step_x(p, tool_input):
    """True when the figure's x axis is the learning rate or the training step: its xlabel line, else the caption's x part."""
    xs = ylabels(p, "xlabel: ") or [m.group(1) or m.group(2) for c in _captions(tool_input) for m in CAPTION_X.finditer(c)]
    return any(LR_STEP_X.search(x) for x in xs)


def objective_findings(tool_input, cwd):
    """Refusals for sent figures whose y axis is the training objective, unless the send holds a median-measure figure."""
    figs = [p if os.path.isabs(p) else os.path.join(cwd, p) for p in sent_files(tool_input, (".png", ".pdf"))]
    ys = {p: ylabels(p) for p in figs}
    if any(MEDIAN.search(y) for v in ys.values() for y in v):
        return []
    return ["%s: y axis is the training objective; CLAUDE.md: every result is shown in "
            "med|log(|M|^2_pred/|M|^2_true)|, the objective only beside it" % p
            for p, v in ys.items() if any(OBJECTIVE.search(y) for y in v) and not lr_or_step_x(p, tool_input)]


def committed(script, blob):
    """True when `script` is in git and some commit holds it at exactly `blob` (the content that drew the figure).
    shortcut: only the top-level script is checked, not the repo modules it imports (plot_style, helpers); hash
    those too if an uncommitted helper ever draws a sent figure."""
    if script and not os.path.isfile(script) and "/Foundational_Amplitudes/" in script:
        # drawn on a site (the checkouts of sites/sites.yaml all end in Foundational_Amplitudes): the same file here
        script = os.path.join(ROOT, script.split("/Foundational_Amplitudes/", 1)[1])
    if not blob or not os.path.isfile(script):
        return False
    d = os.path.dirname(script)
    r = subprocess.run(["git", "-C", d, "log", "-m", "--all", "-1", "--format=%h", "--find-object=" + blob, "--",
                        os.path.basename(script)], capture_output=True, text=True, timeout=30)
    return r.returncode == 0 and bool(r.stdout.strip())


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


def _captions(x):
    if isinstance(x, dict):
        return [c for k, v in x.items() for c in ([v] if k == "caption" and isinstance(v, str) else _captions(v))]
    return [c for v in x for c in _captions(v)] if isinstance(x, list) else []


def legend_findings(tool_input, cwd, drafts=None):
    """([refusal lines], [legend lines shown]) for the figures of a SendUserFile call (see the legend rule)."""
    cap_text = " ".join(_captions(tool_input) + recent_entries())   # a caption of any file of the call counts for all
    bad, shown, stems = [], [], None
    rejects = None
    for p in sent_files(tool_input, (".png", ".pdf")):
        p = p if os.path.isabs(p) else os.path.join(cwd, p)
        if twin_sent(p) or is_deck(p) or is_draft(p) or is_run_plot(p) or "run_plots" in os.path.normpath(p).split(os.sep):
            continue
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
        if not committed(script, blob):
            bad.append("%s: drawn by %s, not committed at the content that drew it: commit the script and redraw"
                       % (p, script or "no script"))
        bad += ["%s: %s" % (p, w) for w in warns if not (pset and w.startswith("a panel file or a legend strip"))]
        if pset and not stem.endswith("_legend"):
            labels = labels + (read_legend(pset) or (0, 0, 0, []))[3]     # the strip's entries stand for all panels
        shown.append("%s: %s" % (os.path.basename(p), " | ".join(labels) if labels else "(no legend)"))
        old = stem_sent(p) or []
        miss = [l for l in labels if norm(l) and not plain_words(l) and l not in old and not defined_in(l, cap_text)]
        if miss and not twin_sent(p):
            bad.append("%s: the caption does not define these legend entries: %s (the legend holds: %s)"
                       % (p, " | ".join(miss), " | ".join(labels)))
    return bad, shown


REFUSED_TTL = 120   # seconds a refused figure blocks later sends
SENT_STATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".sent_figs")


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
    """Refusals for a png whose basename was last sent with the same legend (cosmetic redraw); old records never refuse."""
    if os.environ.get("SEND_RESEND_OK") == "1":
        return []
    last = {}
    try:
        for l in open(SENT_STATE):
            f = l.split()
            if len(f) >= 2:
                last[f[1]] = (f[3] if len(f) > 3 and f[3] != "-" else "", f[4] if len(f) > 4 and f[4] != "-" else "")
    except OSError:
        return []
    bad = []
    for p in sent_files(tool_input, (".png",)):
        p = p if os.path.isabs(p) else os.path.join(cwd, p)
        h, b = legend_hash(p), os.path.basename(p)
        if h and last.get(b) == (h, data_line(p)):
            bad.append("%s was already sent with the same legend and plotted data; a cosmetic redraw is not resent. Resend only "
                       "when the plotted data or arms change." % b)
    return bad


def _sha(path):
    import hashlib
    try:
        return hashlib.sha1(open(path, "rb").read()).hexdigest()
    except OSError:
        return ""


def sent_entries(path):
    """Legend entries of a figure on disk, None when it has no legend file."""
    lg = read_legend(path)
    return None if lg is None else lg[3]


def _labels_quote_ok(tool_input):
    """A caption line 'Labels changed: "<his words>"' whose words Joaquin typed (plan.said_minute) overrides the check
    (a hook cannot see a session's env var, 2026-12-04)."""
    cap = " ".join(_captions(tool_input)).replace("\\n", "\n")
    m = re.search(r'(?m)^\s*Labels changed:\s*["\u201c]([^"\u201d\n]{12,})["\u201d]', cap)
    if not m:
        return False
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import plan
    return bool(plan.said_minute(m.group(1)))


def label_findings(tool_input, cwd):
    """Refusals for a png that redraws an earlier sent figure with other legend entries (2026-12-03, Joaquin: "I didn't
    ask you to change the labels of the curves"). The ancestor is a sent basename B with new == B, B_v<n>, or B_*; a sent
    B_v<n> also stands for its stem. Its entries are the ones stored at send, else the legend file of B or of a B_v<n>
    copy next to the new figure."""
    if os.environ.get("SEND_LABELS_OK") or _labels_quote_ok(tool_input):
        return []
    recs = []
    try:
        for l in open(SENT_STATE):
            f = l.split()
            if len(f) >= 2 and f[1].endswith(".png"):
                recs.append((f[1][:-4], f[0], f[3] if len(f) > 3 else "-"))
    except OSError:
        return []
    bad = []
    for p in sent_files(tool_input, (".png",)):
        p = p if os.path.isabs(p) else os.path.join(cwd, p)
        d, n = os.path.split(p)
        n, new = n[:-4], sent_entries(p)
        if new is None or panel_strip(p):
            continue            # a panel file or strip is not a redraw of the whole figure
        for b, sha, lh in reversed(recs):
            stem = re.sub(r"_v\d+$", "", b)
            if not (n == b or n.startswith(b + "_") or n == stem or n.startswith(stem + "_")):
                continue
            cands = [b] + sorted(f[:-11] for f in (os.listdir(d) if os.path.isdir(d) else [])
                                 if re.fullmatch(re.escape(stem) + r"_v\d+\.legend\.txt", f))
            old = next((sent_entries(os.path.join(d, c + ".png")) for c in cands if c != n
                        and sent_entries(os.path.join(d, c + ".png")) is not None
                        and _sha(os.path.join(d, c + ".png")) == sha
                        and lh in ("-", legend_hash(os.path.join(d, c + ".png")))), None)   # the copy whose bytes and legend were sent
            if old is None:
                continue
            it = iter(old)
            if not all(e in it for e in new):   # the sent legend with arms dropped (same order) passes (2026-12-03)
                bad.append("%s: its legend [%s] differs from the sent %s ([%s]); a redraw keeps the labels he was sent "
                           "unless he asked for the change. Add a caption line Labels changed: \"<his words asking for it>\" (verbatim) to send anyway."
                           % (n, " | ".join(new), b, " | ".join(old)))
            break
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
    """The data.json content stored when the latest figure of `path`'s family was sent, and that figure's basename;
    (None, name) when it was sent before data was stored, (None, None) when no figure of the family was sent."""
    n = sent_stem(path)
    last, same = None, None
    try:
        for l in open(SENT_STATE):
            f = l.split()
            if len(f) > 1 and f[1].endswith(".png"):
                o = sent_stem(f[1])
                if n == o or n.startswith(o + "_") or o.startswith(n + "_"):
                    last = f
                    if n == o:
                        same = f
    except OSError:
        return None, None
    if not last:
        return None, None
    if not same:            # only a parent or sibling of the family was sent: no version of this figure to diff against
        return None, last[1]
    last = same
    try:
        return json.load(open(os.path.join(SENT_DATA, last[0] + ".json"))), last[1]
    except (OSError, ValueError):
        return None, last[1]



def changed_points_findings(tool_input, cwd):
    """A png whose stem family was sent before needs a caption line 'Changed points: ...' (2026-12-04, Joaquin:
    "the scratch V/B is lower in the new one with no explanation"). Family: stems equal or one is the other plus
    '_<process...>' (ltr_vb_sofar_uubar_ZZ_nlo ~ ltr_vb_sofar). When the sent version's plotted data was stored, the
    points that moved are computed (point_changes) and that line must name the legend label of each moved series."""
    cap = " ".join(_captions(tool_input)).replace("\\n", "\n")
    m = re.search(r"(?m)^\s*Changed points:\s*(\S.*)$", cap)
    bad = []
    for p in sent_files(tool_input, (".png",)):
        p = p if os.path.isabs(p) else os.path.join(cwd, p)
        old, name = sent_data(p)
        if name is None:
            continue
        try:
            ch = point_changes(old, json.load(open(data_file(p)))) if old is not None else None
        except (OSError, ValueError):
            ch = None
        if ch is None:
            if not m:
                bad.append("%s: a figure of this family was sent before (%s); its caption needs a line starting \"Changed "
                           "points:\" naming each arm and D whose points moved against the sent one (and by how much)."
                           % (os.path.basename(p), name))
            continue
        miss = [t for lab, t in ch if not lab.startswith("_") and not (m and defined_in(lab, m.group(1)))]
        if ch and (not m or miss):
            bad.append("%s: against the sent %s these points moved; the caption's \"Changed points:\" line names each "
                       "moved series by its legend label, with why (a redraw changes only what Joaquin asked):\n    %s"
                       % (os.path.basename(p), name, "\n    ".join(miss or [t for _, t in ch])))
    return bad


def record_sent(files, cwd):
    """Append '<sha1> <basename> <time> <legend> <data> <entries> <path>' per sent png: stop_conditions.figures_handed_back
    compares bytes, not mtimes."""
    import hashlib, time
    try:
        with open(SENT_STATE, "a") as f:
            for p in files:
                p = p if os.path.isabs(p) else os.path.join(cwd, p)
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
    # figures arrive in order (2026-11-30): after a refusal, a send within REFUSED_TTL that lacks the refused file is refused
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
    if mk and not files & set(mk["files"]):
        sys.stderr.write("send_check: an earlier figure was refused and must go first, in order (%s): fix it and send "
                         "it before this one\n" % ", ".join(mk["files"]))
        return 2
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
    bad = check(p, terms) + [x for x in lg if "the caption does not define" not in x]
    if not bad:
        return 0
    sys.stderr.write("send_check: opening a figure in the main session shows it to Joaquin, and this one would be "
                     "refused at send; its owner redraws it first:\n  " + "\n  ".join(bad) + "\n")
    return 2


def evaluate(ev, terms, cwd):
    raw = ev.get("tool_input") or {}     # every file sent is recorded, linted or not (12-04: backups/ sends went unrecorded)
    ev = dict(ev, tool_input=scoped(raw, cwd))
    if len({f for f in sent_files(ev["tool_input"]) if f.lower().endswith(".png")}) > 1:
        sys.stderr.write("send_check: one figure per SendUserFile call, each with its own caption (CLAUDE.md: a caption that stands alone)\n")
        return 2
    bad = []
    for p in sent_files(ev.get("tool_input") or {}):
        bad += check(p if os.path.isabs(p) else os.path.join(cwd, p), terms)
    ax = axes_findings(ev.get("tool_input") or {}, cwd)
    lg, shown = legend_findings(ev.get("tool_input") or {}, cwd)
    lg += objective_findings(ev.get("tool_input") or {}, cwd)
    lg += resend_findings(ev.get("tool_input") or {}, cwd)
    lg += label_findings(ev.get("tool_input") or {}, cwd)
    lg += changed_points_findings(ev.get("tool_input") or {}, cwd)
    if lg:
        sys.stderr.write("send_check: a figure must be one file drawn by a committed tool through ps.save, its legend "
                         "entries in plain words or each defined in the caption:\n  " + "\n  ".join(lg) + "\n")
        return 2
    if ax:
        sys.stderr.write("send_check: a figure needs its axes named in the caption:\n  " + "\n  ".join(ax) + "\n")
    if not bad:
        if not ax:
            record_sent(sent_files(raw), cwd)
        if not ax and shown:
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext":
                                                     "send_check: legend entries sent:\n" + "\n".join(shown)}}))
        return 2 if ax else 0
    sys.stderr.write(
        "send_check: this file does not read on its own (CLAUDE.md, Talking to me: name a thing by what it is, no code alone). Redraw it with "
        "plain words for each of these, or, for a term the user has accepted, add it with its plain definition to "
        "docs/glossary.txt:\n  " + "\n  ".join(bad) + "\n")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
