"""A figure made by tools/draft_figure.py has no .layout.json (it compiles panels ps.save already checked): no refusal for it."""
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks"))
import send_check  # noqa: E402


def test_draft_figure_without_layout_not_refused(tmp_path):
    p = tmp_path / "draft_fig_x.png"
    p.write_bytes(os.urandom(8))
    (tmp_path / "draft_fig_x.legend.txt").write_text("# producer: tools/draft_figure.py abc\nA\nB\n")
    send_check.NOTES.clear()
    bad, _ = send_check.legend_findings({"files": [str(p)]}, str(tmp_path))
    assert not any(".layout.json" in b for b in bad)
    assert any("layout checked on its panels at save" in n for n in send_check.NOTES)
