import json, os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks"))
import send_check  # noqa: E402

HOOK = os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks", "send_check.py")


def run(path, caption):
    ev = {"tool_name": "SendUserFile", "cwd": "/", "tool_input": {"file_path": path, "caption": caption}}
    root = path.split("/analysis/")[0] if "/analysis/" in path else os.environ.get("CLAUDE_PROJECT_DIR", "")
    env = {**os.environ, "CLAUDE_PROJECT_DIR": root} if root else dict(os.environ)   # the hook lints only the checkout's figure dirs
    env["SEND_SENT_STATE"] = os.path.join(os.path.dirname(path), ".sent_figs_test")   # never the live delivery record
    return subprocess.run([sys.executable, HOOK], input=json.dumps(ev), capture_output=True, text=True, env=env)


def small_pdf(path):
    """A one-page PDF with a line of text, made here (the repo's PDFs are gitignored build products)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(2, 1))
    fig.text(0.1, 0.5, "validation loss")
    fig.savefig(path)
    plt.close(fig)


def test_x_y_axis_passes(tmp_path):
    p = tmp_path / "analysis" / "f.svg"
    assert run(str(p), "x axis: energy, y axis: loss").returncode == 0


def test_plural_axes_passes(tmp_path):
    assert run(str(tmp_path / "analysis" / "f.svg"), "y axis: N_bin. x axes: mass, p_T.").returncode == 0


def test_against_passes(tmp_path):
    assert run(str(tmp_path / "analysis" / "f.svg"), "kept/quota against log10|M|^2").returncode == 0


def test_neither_is_a_note_never_a_refusal(tmp_path):
    """2026-12-04: whether a caption names the axes is read from its wording, a guess: a note, never a refusal"""
    r = run(str(tmp_path / "analysis" / "f.svg"), "loss curves of the arms")
    assert r.returncode == 0 and "may not name the axes" in r.stdout and "f.svg" in r.stdout


def test_panels_each_checked():
    assert send_check.axes_missing("(a) loss against step. (b) the arms")
    assert not send_check.axes_missing("(a) loss against step (b) error against energy")


def test_non_figure_not_checked(tmp_path):
    assert run(str(tmp_path / "d.json"), "nothing").returncode == 0


def test_deck_pdf_under_talks_exempt(tmp_path):
    d = tmp_path / "talks" / "progress_nov2026"
    d.mkdir(parents=True)
    small_pdf(d / "main.pdf")
    assert run(str(d / "main.pdf"), "the slide deck").returncode == 0


def test_figure_pdf_still_needs_axes(tmp_path):
    d = tmp_path / "analysis" / "x" / "figs"
    d.mkdir(parents=True)
    small_pdf(d / "f.pdf")
    r = run(str(d / "f.pdf"), "loss curves of the arms")
    assert r.returncode == 0 and "axes" in r.stdout      # a note, never a refusal


def test_draft_pages_are_documents(tmp_path):
    small_pdf(tmp_path / "draft_sec2_pages4-6.pdf")
    assert run(str(tmp_path / "draft_sec2_pages4-6.pdf"), "the ratio D1_scr / D1_ft").returncode == 0


def test_x_is_and_parenthesised_axes_pass(tmp_path):
    # the 2026-11-16 and 11-15 captions refused although they named both axes
    assert run(str(tmp_path / "analysis" / "f.svg"), "Four panels: x is log|M|^2, y the number of validation events").returncode == 0
    assert run(str(tmp_path / "analysis" / "f.svg"), "top, histograms of log10|M|^2 (x) for truth, events on a log scale (y)"
               ).returncode == 0
    assert send_check.axes_missing("x axis: beta. Top panel: sigma in pb")


def test_multipage_pdf_is_a_document(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    d = tmp_path / "analysis" / "x" / "figs"
    d.mkdir(parents=True)
    with PdfPages(d / "paper.pdf") as pp:
        for t in ("page one", "page two"):
            fig = plt.figure(figsize=(2, 1))
            fig.text(0.1, 0.5, t)
            pp.savefig(fig)
            plt.close(fig)
    sys.path.insert(0, os.path.dirname(HOOK))
    import send_check   # the legend rule refuses both first in main(): the axes rule is read on its own
    small_pdf(d / "one.pdf")
    assert send_check.axes_findings({"file_path": str(d / "paper.pdf"), "caption": "the whole paper"}, "/") == []
    assert send_check.axes_findings({"file_path": str(d / "one.pdf"), "caption": "the whole paper"}, "/") != []


def test_pdf_twin_of_sent_png_needs_no_caption(tmp_path, monkeypatch):
    # 2026-12-03: target_zgggg_{hist,ymin,shat}.pdf were refused after their pngs went with a full caption
    monkeypatch.setattr(send_check, "SENT_STATE", str(tmp_path / "sent"))
    (tmp_path / "t.png").write_text("x")
    (tmp_path / "t.pdf").write_text("x")
    (tmp_path / "t.legend.txt").write_text("# producer: s.py abc\n# data: h1\na\n")
    (tmp_path / "sent").write_text("sha t.png 1 lh h1 -\n")
    pdf = str(tmp_path / "t.pdf")
    assert send_check.twin_sent(pdf) and not send_check.axes_findings({"files": [pdf], "caption": ""}, str(tmp_path))
    (tmp_path / "t.legend.txt").write_text("# producer: s.py abc\n# data: h2\na\n")     # data changed: not a twin
    assert not send_check.twin_sent(pdf)
