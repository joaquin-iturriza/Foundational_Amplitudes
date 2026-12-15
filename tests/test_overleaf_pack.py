"""tools/overleaf_pack.py zips only what the draft's build reads (2026-12-15: a `git ls-files` zip shipped 60 json, a
.sh and unused figures of figs/loops): an unused figure, a json and a .sh beside the used figure stay out; the used
figure, the .bib and the .bst bibtex reads go in, and the zip builds alone."""
import os, shutil, subprocess, sys, zipfile
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
import overleaf_pack  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("pdflatex") or not shutil.which("bibtex"), reason="no TeX")

TEX = r"""\documentclass{article}
\usepackage{graphicx}
\begin{document}
See~\cite{a}.
\includegraphics[width=2cm]{figs/used.pdf}
\bibliographystyle{mystyle}
\bibliography{refs}
\end{document}
"""


def pdf(path):
    d = os.path.dirname(path)
    open(os.path.join(d, "mk.tex"), "w").write(r"\documentclass{article}\pagestyle{empty}\begin{document}x\end{document}")
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "mk.tex"], cwd=d, capture_output=True, timeout=120)
    os.rename(os.path.join(d, "mk.pdf"), path)
    for f in os.listdir(d):
        if f.startswith("mk."):
            os.remove(os.path.join(d, f))


def test_pack_keeps_only_what_the_build_reads(tmp_path):
    dr = tmp_path / "draft"
    (dr / "figs").mkdir(parents=True)
    (dr / "paper.tex").write_text(TEX)
    (dr / "refs.bib").write_text("@article{a, author={A. Author}, title={T}, journal={J}, year={2026}}\n")
    plain = subprocess.run(["kpsewhich", "plain.bst"], capture_output=True, text=True).stdout.strip()
    shutil.copy(plain, dr / "mystyle.bst")
    shutil.copy(plain, dr / "unused_style.bst")
    pdf(str(dr / "figs" / "used.pdf"))
    shutil.copy(dr / "figs" / "used.pdf", dr / "figs" / "unused.pdf")
    (dr / "figs" / "data.json").write_text("{}")
    (dr / "figs" / "make.sh").write_text("#!/bin/sh\n")
    out = tmp_path / "o.zip"
    overleaf_pack.main([str(dr), "--out", str(out)])
    names = set(zipfile.ZipFile(out).namelist())
    assert names == {"paper.tex", "refs.bib", "mystyle.bst", "figs/used.pdf"}, names


def test_pack_refuses_a_zip_that_does_not_build(tmp_path):
    dr = tmp_path / "draft"
    dr.mkdir()
    (dr / "paper.tex").write_text(TEX.replace(r"\cite{a}", r"\cite{missing}").replace(
        r"\includegraphics[width=2cm]{figs/used.pdf}", ""))
    (dr / "refs.bib").write_text("@article{a, author={A}, title={T}, journal={J}, year={2026}}\n")
    shutil.copy(subprocess.run(["kpsewhich", "plain.bst"], capture_output=True, text=True).stdout.strip(),
                dr / "mystyle.bst")
    out = tmp_path / "o.zip"
    with pytest.raises(SystemExit) as x:
        overleaf_pack.main([str(dr), "--out", str(out)])
    assert "does not build on its own" in str(x.value) and not out.exists()
