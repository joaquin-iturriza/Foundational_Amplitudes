#!/usr/bin/env python3
"""The Overleaf zip of a paper draft: only the files its build reads (2026-12-15: a zip built from `git ls-files`
shipped 111 files of figs/loops, 60 json and a .sh among them, where the paper reads 38, and an unused figure).

  python3 tools/overleaf_pack.py <draft dir> [--main paper.tex] [--since <commit>] [--out <zip>] [--tex-bin <dir>]

It compiles a copy of the draft with pdflatex -recorder, bibtex and pdflatex twice (the toolchain of the draft's
build.sh: its T=<dir>, else --tex-bin, else PATH). Its INPUT files inside the draft go in the zip, with every .bib of
\\bibdata and the .bst of \\bibstyle in the .aux (bibtex reads them; the recorder does not list them), less the build's
own outputs (.aux, .bbl, .toc, ...). changed_files.txt lists those that differ from --since (git diff in the draft).
The zip is then compiled in an empty folder, and the tool fails (exit 1, zip removed) unless that build has 0 errors
and 0 undefined citations or references."""
import argparse, os, re, shutil, subprocess, sys, tempfile, zipfile

GENERATED = {".aux", ".bbl", ".blg", ".toc", ".out", ".lof", ".lot", ".fls", ".log", ".nav", ".snm", ".synctex", ".pdf"}


def toolchain(draft, tex_bin=None):
    if not tex_bin:
        try:
            m = re.search(r"^\s*(?:cd [^;\n]*;\s*)?T=(\S+)", open(os.path.join(draft, "build.sh")).read(), re.M)
            tex_bin = m.group(1) if m else None
        except OSError:
            pass
    def exe(n):
        for c in ([os.path.join(tex_bin, n + ".exe"), os.path.join(tex_bin, n)] if tex_bin else []):
            if os.path.exists(c):
                return c
        return shutil.which(n) or sys.exit("overleaf_pack: no %s (give --tex-bin)" % n)
    return exe("pdflatex"), exe("bibtex")


def build(d, main, tex):
    """Run the chain in d; (log text, aux text, fls text)."""
    pdf, bib = tex
    stem = main[:-4]
    run = lambda *c: subprocess.run(list(c), cwd=d, capture_output=True, timeout=900)
    run(pdf, "-interaction=nonstopmode", "-recorder", main)
    run(bib, stem)
    run(pdf, "-interaction=nonstopmode", "-recorder", main)
    run(pdf, "-interaction=nonstopmode", "-recorder", main)
    rd = lambda ext: open(os.path.join(d, stem + ext), errors="replace").read() if os.path.exists(os.path.join(d, stem + ext)) else ""
    return rd(".log"), rd(".aux"), rd(".fls")


def problems(log):
    """[errors, undefined citations/references] lines of a pdflatex log."""
    errs = [l for l in log.splitlines() if l.startswith("!")]
    undef = re.findall(r"(?:Citation|Reference) [`'][^']*' (?:on page \d+ )?undefined", log)
    return errs, undef


def files_read(d, fls, aux):
    """The draft-relative paths the build read: INPUT lines of the .fls inside d, plus the .bib/.bst named in the .aux."""
    have = set()
    for root, dirs, fs in os.walk(d):
        dirs[:] = [x for x in dirs if x != ".git"]
        have |= {os.path.relpath(os.path.join(root, f), d).replace(os.sep, "/") for f in fs}
    pwd = next((l[4:].strip().replace("\\", "/") for l in fls.splitlines() if l.startswith("PWD ")), "")
    out = set()
    for l in fls.splitlines():
        if not l.startswith("INPUT "):
            continue
        p = l[6:].strip().replace("\\", "/")
        if pwd and p.lower().startswith(pwd.lower().rstrip("/") + "/"):
            p = p[len(pwd.rstrip("/")) + 1:]
        p = re.sub(r"^(\./)+", "", p)
        if p in have:
            out.add(p)
    for names, ext in ((re.findall(r"\\bibdata\{([^}]*)\}", aux), ".bib"), (re.findall(r"\\bibstyle\{([^}]*)\}", aux), ".bst")):
        for n in ",".join(names).split(","):
            n = n.strip()
            f = n if n.endswith(ext) else n + ext
            if n and f in have:
                out.add(f)
    return sorted(p for p in out if os.path.splitext(p)[1].lower() not in GENERATED - {".pdf"})   # figures are .pdf


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("draft")
    ap.add_argument("--main", default="paper.tex")
    ap.add_argument("--since", help="commit of the draft repo: changed_files.txt lists the packed files changed since")
    ap.add_argument("--out", help="the zip (default <draft>_overleaf.zip beside the draft folder)")
    ap.add_argument("--tex-bin", help="directory of pdflatex and bibtex")
    a = ap.parse_args(argv)
    draft = os.path.realpath(os.path.expanduser(a.draft))
    out = os.path.realpath(a.out or draft.rstrip("/") + "_overleaf.zip")
    tex = toolchain(draft, a.tex_bin)
    stem = a.main[:-4]
    with tempfile.TemporaryDirectory() as w:
        cp = os.path.join(w, "src")
        shutil.copytree(draft, cp, ignore=shutil.ignore_patterns(".git"))
        log, aux, fls = build(cp, a.main, tex)
        if not fls:
            sys.exit("overleaf_pack: the build wrote no %s.fls (did pdflatex run?)" % stem)
        keep = [p for p in files_read(cp, fls, aux) if p != stem + ".pdf"]
        if a.main not in keep:
            keep.insert(0, a.main)
        changed = []
        if a.since:
            r = subprocess.run(["git", "-C", draft, "diff", "--name-only", a.since, "--"] + keep, capture_output=True, text=True)
            if r.returncode:
                sys.exit("overleaf_pack: git diff --since %s failed: %s" % (a.since, r.stderr.strip()))
            changed = r.stdout.split()
            changed += [p for p in keep if subprocess.run(["git", "-C", draft, "ls-files", "--error-unmatch", p],
                                                           capture_output=True).returncode and p not in changed]
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for p in keep:
                z.write(os.path.join(draft, p), p)
            if a.since:
                z.writestr("changed_files.txt", "".join(p + "\n" for p in sorted(changed)))
        chk = os.path.join(w, "check")
        os.mkdir(chk)
        zipfile.ZipFile(out).extractall(chk)
        log2, _, _ = build(chk, a.main, tex)
        errs, undef = problems(log2)
        if not log2 or errs or undef:
            os.remove(out)
            sys.exit("overleaf_pack: the zip does not build on its own (%d errors, %d undefined): %s"
                     % (len(errs), len(undef), "; ".join((errs + undef)[:5]) or "no log"))
        pages = re.search(r"Output written on \S+ \((\d+) pages", log2)
    print("overleaf_pack: %s: %d files%s, builds alone to %s pages, 0 errors, 0 undefined" % (
        out, len(keep), ", %d changed since %s (changed_files.txt)" % (len(changed), a.since) if a.since else "",
        pages.group(1) if pages else "?"))


if __name__ == "__main__":
    main()
