"""Compile one figure of the paper draft standalone (legend strip plus panels, no caption).

    python3 tools/draft_figure.py <label> [--out DIR] [--tex ~/drafts/fm_amplitudes_2026-11/paper.tex]

Writes DIR/draft_fig_<label>.{pdf,png} (a leading 'fig:' dropped, ':' becomes '_') and a .legend.txt naming this tool and its
git blob, with the legend strip's text as the entries; send_check accepts that file instead of 'compiled draft pages'.
Refuses (exit 1) a figure whose panels are wider than the printable width (plot_style.MAX_FIG_IN: a row may overhang
the margins, never the paper), or whose panels and caption are taller
than its text height (Joaquin 2026-12-08: "Fig 37 clips out of the page"): \\textwidth and \\textheight are read from a stub
compiled with the paper's own class (text_box), the caption compiled at the class's caption width.
"""
import argparse, os, re, subprocess, sys, tempfile

HDR = (r"\documentclass{standalone}\usepackage{graphicx}\usepackage{amsmath,amssymb}" "\n"
       r"\graphicspath{{%s/}}" "\n"
       r"\newcommand{\pnl}[1]{\raisebox{-\height}{\includegraphics{#1}}}" "\n"
       r"\newcommand{\pnld}[2]{\raisebox{\dimexpr-\height-#1\relax}{\includegraphics{#2}}}" "\n"
       r"\newcommand{\widerow}[2][1]{#2}" "\n"
       r"\begin{document}\begin{tabular}{c}" "\n")


def block(tex, label):
    """Body of the figure environment holding \\label{label}, from after \\centering to before \\caption."""
    for m in re.finditer(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", tex, re.S):
        if "\\label{%s}" % label in m.group(0):
            b = m.group(0)
            b = b[b.index("\\centering") + len("\\centering"):b.index("\\caption")] if "\\centering" in b else b[:b.index("\\caption")]
            return b.strip().replace("\\hfill", r"\hspace{1em}")
    raise SystemExit("no figure with label %s" % label)


MM = 72.27 / 25.4   # TeX points per mm
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plot_style import MAX_FIG_IN  # noqa: E402


def text_box(tex, d, t):
    """(width, height) in pt of the text block of the paper `tex` (its source) in directory d: \\textwidth and
    \\textheight read from a stub compiled in t with the paper's own \\documentclass line and class file (repo reviewer
    2026-12-08: re-deriving the geometry left out \\headsep, 9 mm, and read only mm on A4); None when it does not compile."""
    m = re.search(r"^\s*\\documentclass(\[[^]]*\])?\{[^}]*\}", tex, re.M)
    if not m:
        return None
    open(os.path.join(t, "box.tex"), "w").write(
        m.group(0) + "\n\\begin{document}\\typeout{TEXTBOX=\\the\\textwidth,\\the\\textheight}\\end{document}\n")
    out = subprocess.run(["pdflatex", "-interaction=nonstopmode", "box.tex"], cwd=t, capture_output=True, text=True,
                         env=dict(os.environ, TEXINPUTS=d + ":")).stdout
    g = re.search(r"TEXTBOX=([\d.]+)pt,([\d.]+)pt", out)
    return (float(g.group(1)), float(g.group(2))) if g else None


def pdf_size(path):
    """(width, height) in pt of the first page of a pdf (pdfinfo)."""
    out = subprocess.run(["pdfinfo", path], capture_output=True, text=True).stdout
    w, h = re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", out).groups()
    return float(w) * 72.27 / 72, float(h) * 72.27 / 72


def caption_height(caption, width, t):
    """Height in pt of the caption set at `width` pt in 11pt type (standalone); 0 when it does not compile."""
    open(os.path.join(t, "c.tex"), "w").write(
        "\\documentclass[11pt]{standalone}\\usepackage{amsmath,amssymb}\\newcommand{\\eqref}[1]{(1)}"
        "\\begin{document}\\parbox{%.1fpt}{Figure 1: %s}\\end{document}\n" % (width, caption))
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "c.tex"], cwd=t, capture_output=True, text=True)
    return pdf_size(os.path.join(t, "c.pdf"))[1] if os.path.exists(os.path.join(t, "c.pdf")) else 0.0


def fits(body_wh, cap_h, box):
    """Why the figure does not fit the text block `box` (width, height in pt), or '' when it fits."""
    (w, h), (tw, th) = body_wh, box
    why = []
    if w > MAX_FIG_IN * 72.27 + 1:
        why.append("panels %.0fmm wide, printable width %.0fmm: fewer panels per row" % (w / MM, MAX_FIG_IN * 25.4))
    if h + cap_h > th + 1:
        why.append("panels %.0fmm + caption %.0fmm tall, text height %.0fmm: split the figure" % (h / MM, cap_h / MM, th / MM))
    return "; ".join(why)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--out", default=os.getcwd())
    ap.add_argument("--tex", default=os.path.expanduser("~/drafts/fm_amplitudes_2026-11/paper.tex"))
    a = ap.parse_args()
    d = os.path.dirname(os.path.abspath(a.tex))
    tex = open(a.tex, encoding="utf-8").read()
    body = block(tex, a.label)
    base = os.path.join(a.out, "draft_fig_" + re.sub(r"^fig:", "", a.label).replace(":", "_"))
    with tempfile.TemporaryDirectory() as t:
        open(os.path.join(t, "f.tex"), "w").write(HDR % d + body + "\n\\end{tabular}\\end{document}\n")
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "f.tex"], cwd=t,
                           capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stdout[-2000:])
        subprocess.run(["cp", os.path.join(t, "f.pdf"), base + ".pdf"], check=True)
        box = text_box(tex, d, t)
        if box:
            fig = re.search(r"\\begin\{figure\*?\}(?:(?!\\end\{figure).)*\\label\{%s\}" % re.escape(a.label), tex, re.S)
            cap = re.search(r"\\caption\{(.*)\}\s*\\label", fig.group(0), re.S) if fig else None
            ch = caption_height(cap.group(1), 0.9 * box[0], t) if cap else 0.0
            why = fits(pdf_size(os.path.join(t, "f.pdf")), ch, box)
            if why:
                sys.exit("draft_figure: %s runs off the page: %s" % (a.label, why))
    subprocess.run(["pdftoppm", "-png", "-singlefile", "-r", "150", base + ".pdf", base], check=True)
    me = os.path.abspath(__file__)
    blob = subprocess.run(["git", "-C", os.path.dirname(me), "hash-object", me], capture_output=True, text=True).stdout.strip()
    leg = re.search(r"includegraphics\{([^}]*legend[^}]*)\}", body)
    ents = []
    if leg:
        p = os.path.join(d, leg.group(1))
        txt = subprocess.run(["pdftotext", "-layout", p, "-"], capture_output=True, text=True).stdout
        ents = [e for e in re.split(r"\s{2,}|\n", txt) if e.strip()]
    with open(base + ".legend.txt", "w", encoding="utf-8") as f:
        f.write("# producer: %s %s\n" % (me, blob))
        f.writelines(e + "\n" for e in ents)
    print(base + ".png")


if __name__ == "__main__":
    main()
