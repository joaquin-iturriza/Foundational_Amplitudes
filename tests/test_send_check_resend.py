import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks"))
import send_check  # noqa: E402


def fig(d, name, legend, producer="s.py abc"):
    (d / (name + ".png")).write_text("x")
    (d / (name + ".legend.txt")).write_text("# producer: %s\n%s\n" % (producer, legend))
    return str(d / (name + ".png"))


def test_resend_note_needs_both_hashes(tmp_path, monkeypatch):
    monkeypatch.setattr(send_check, "SENT_STATE", str(tmp_path / "sent"))
    monkeypatch.delenv("SEND_RESEND_OK", raising=False)
    kin = fig(tmp_path, "copy_kin_tth", "true\npred")
    shape = fig(tmp_path, "copy_shape_errors", "a\nb")
    send_check.record_sent([kin, shape], str(tmp_path))
    fig(tmp_path, "copy_kin_tth", "true\npred", producer="s.py def")      # only the producer line changed
    fig(tmp_path, "copy_shape_errors", "a\nb\nc")                          # new legend entry
    assert not send_check.resend_findings({"files": [kin]}, str(tmp_path))   # no data hash: cannot tell
    assert not send_check.resend_findings({"files": [shape]}, str(tmp_path))


def test_old_record_never_refuses(tmp_path, monkeypatch):
    monkeypatch.setattr(send_check, "SENT_STATE", str(tmp_path / "sent"))
    monkeypatch.delenv("SEND_RESEND_OK", raising=False)
    kin = fig(tmp_path, "copy_kin_tth", "true")
    (tmp_path / "sent").write_text("abc copy_kin_tth.png 1\n")
    assert not send_check.resend_findings({"files": [kin]}, str(tmp_path))


def test_changed_data_same_legend_passes(tmp_path, monkeypatch):
    monkeypatch.setattr(send_check, "SENT_STATE", str(tmp_path / "sent"))
    monkeypatch.delenv("SEND_RESEND_OK", raising=False)
    f = fig(tmp_path, "ltr", "a")
    lg = tmp_path / "ltr.legend.txt"
    body = lg.read_text()
    lg.write_text(body + "# data: h1\n")
    send_check.record_sent([f], str(tmp_path))
    assert send_check.resend_findings({"files": [f]}, str(tmp_path))      # same legend, same data: a note
    lg.write_text(body + "# data: h2\n")
    assert not send_check.resend_findings({"files": [f]}, str(tmp_path))  # 4 points added


def test_resent_unchanged_line_passes(tmp_path, monkeypatch):
    monkeypatch.setattr(send_check, "SENT_STATE", str(tmp_path / "sent"))
    f = fig(tmp_path, "corner", "a")
    lg = tmp_path / "corner.legend.txt"
    lg.write_text(lg.read_text() + "# data: h1\n")
    send_check.record_sent([f], str(tmp_path))
    assert send_check.resend_findings({"files": [f], "caption": "Corner plots."}, str(tmp_path))
    cap = "Corner plots.\nResent unchanged: asked for yesterday, never seen."
    assert not send_check.resend_findings({"files": [f], "caption": cap}, str(tmp_path))


def test_show_me_results_makes_resend_a_note(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(send_check, "SENT_STATE", str(tmp_path / "sent"))
    f = fig(tmp_path, "core_bulk", "a")
    lg = tmp_path / "core_bulk.legend.txt"
    lg.write_text(lg.read_text() + "# data: h1\n")
    send_check.record_sent([f], str(tmp_path))
    def ask(text):
        tr = tmp_path / "t.jsonl"
        tr.write_text(json.dumps({"type": "user", "message": {"content": text}}) + "\n")
        return {"transcript_path": str(tr)}
    line = send_check.resend_findings({"files": [f]}, str(tmp_path))[0]
    assert send_check.asked_in_last_message(ask("just show me the final version of each figure that is relevant"), f)
    assert not send_check.asked_in_last_message(ask("how is the sweep going?"), f)
    assert line


def test_ask_then_question_marks_then_resend(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(send_check, "SENT_STATE", str(tmp_path / "sent"))
    monkeypatch.setattr(send_check, "TYPED_CACHE", str(tmp_path / "typed.json"))
    monkeypatch.setattr(send_check, "said_minute", lambda q: None)
    f = fig(tmp_path, "core_bulk", "a")
    lg = tmp_path / "core_bulk.legend.txt"
    lg.write_text(lg.read_text() + "# data: h1\n")
    send_check.record_sent([f], str(tmp_path))
    tr = tmp_path / "t.jsonl"
    msgs = ["just show me the final version of each figure that is relevant", "????"]
    tr.write_text("".join(json.dumps({"type": "user", "message": {"content": m}}) + "\n" for m in msgs))
    ev = {"transcript_path": str(tr)}
    assert send_check.asked_in_last_message(ev, f)                      # "????" is the last message; the ask is two back
    cap = 'Final.\nAsked again: "show me the final version of each figure"'
    assert send_check._asked_again_ok({"files": [f], "caption": cap}, ev)   # quote found in his typed messages, no lookup
    assert not send_check._asked_again_ok({"files": [f], "caption": cap}, {})
