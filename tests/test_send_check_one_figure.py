import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks"))
import send_check  # noqa: E402


def run(files, capsys):
    ev = {"tool_name": "SendUserFile", "tool_input": {"files": files, "caption": "one caption"}}
    return send_check.evaluate(ev, [], "/nonexistent"), capsys.readouterr().err


def test_three_pngs_one_caption_is_a_note(capsys):
    send_check.NOTES.clear()
    run(["a.png", "b.png", "c.png"], capsys)
    assert any("one figure per SendUserFile call" in n for n in send_check.NOTES)


def test_one_png_not_refused_for_count(capsys):
    send_check.NOTES.clear()
    assert "one figure per SendUserFile call" not in run(["a.png"], capsys)[1]


def test_pdf_and_text_not_counted(capsys):
    assert "one figure per SendUserFile call" not in run(["a.pdf", "b.pdf", "n.txt", "a.png"], capsys)[1]
