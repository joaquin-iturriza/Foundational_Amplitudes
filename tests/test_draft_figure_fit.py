"""tools/draft_figure.py refuses a figure that runs off the page. Replays Fig. 37 of the 2026-12-08 draft
(fig:twoloop_kin: four rows of kinematic panels, 327 mm of panels and 57 mm of caption on a 242 mm text block) and an
over-wide row, both of which must fail; a two-row figure passes."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.draft_figure import MM, fits, text_box  # noqa: E402

CLS = (r"\ProvidesClass{SciPost}\LoadClass[11pt]{article}"
       r"\RequirePackage[top=12mm,bottom=12mm,left=30mm,right=30mm,head=12mm,includeheadfoot,a4paper]{geometry}")


def test_text_box(tmp_path):
    """the draft's geometry read from a compiled stub: 297 - 24 mm less head 12 mm, \\headsep 25 pt and footskip 30 pt
    = 241.7 mm (the re-derived 250.5 mm left out \\headsep, repo reviewer 2026-12-08)"""
    (tmp_path / "SciPost.cls").write_text(CLS + "\n")
    w, h = text_box(r"\documentclass[submission, Phys]{SciPost}", str(tmp_path), str(tmp_path))
    assert abs(w / MM - 150) < 0.5 and abs(h / MM - 241.7) < 0.5


def test_fig37_and_wide_row_fail_two_rows_pass():
    box = (150 * MM, 241.7 * MM)
    assert "split the figure" in fits((181 * MM, 327 * MM), 57 * MM, box)
    assert "fewer panels per row" in fits((240 * MM, 80 * MM), 20 * MM, box)
    assert fits((181 * MM, 163 * MM), 57 * MM, box) == ""


if __name__ == "__main__":
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as t:
        test_text_box(pathlib.Path(t))
    test_fig37_and_wide_row_fail_two_rows_pass(); print("ok")
