"""docs/results.tex must compile: a LaTeX error other than a missing figure file fails (e.g. 'Too many unprocessed floats')."""
import re, shutil, subprocess, tempfile
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="no pdflatex")
def test_results_tex_compiles():
    with tempfile.TemporaryDirectory() as out:
        r = subprocess.run(["pdflatex", "-draftmode", "-interaction=nonstopmode", f"-output-directory={out}",
                           "results.tex"], cwd=DOCS, capture_output=True, text=True, errors="replace", timeout=500)
    # figures are gitignored and absent on a fresh checkout: those errors are not ours
    errs = [e for e in re.findall(r"^! .*", r.stdout, re.M) if not e.startswith("! Package pdftex.def Error: File")]
    assert not errs, errs[:5]
