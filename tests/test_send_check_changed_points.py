import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks"))
import send_check  # noqa: E402


def test_family_resend_needs_changed_points(tmp_path, monkeypatch):
    monkeypatch.setattr(send_check, "SENT_STATE", str(tmp_path / "sent"))
    old = tmp_path / "ltr_vb_sofar.png"
    old.write_text("x")
    send_check.record_sent([str(old)], str(tmp_path))
    new = str(tmp_path / "ltr_vb_sofar_uubar_ZZ_nlo.png")
    other = str(tmp_path / "scaling_fit.png")
    cwd = str(tmp_path)
    assert send_check.changed_points_findings({"files": [new], "caption": "x axis: D"}, cwd)
    assert send_check.changed_points_findings({"files": [new], "caption": "Changed points:"}, cwd)
    assert not send_check.changed_points_findings({"files": [new], "caption": "a\nChanged points: scratch D=4 V/B 0.3 to 0.2"}, cwd)
    assert not send_check.changed_points_findings({"files": [other], "caption": "x"}, cwd)
