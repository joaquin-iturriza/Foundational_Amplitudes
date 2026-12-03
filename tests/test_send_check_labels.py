import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks"))
import send_check  # noqa: E402


def fig(d, name, legend):
    (d / (name + ".png")).write_text(name)
    (d / (name + ".legend.txt")).write_text("# producer: s.py abc\n%s\n" % legend)
    return str(d / (name + ".png"))


def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(send_check, "SENT_STATE", str(tmp_path / "sent"))
    monkeypatch.delenv("SEND_LABELS_OK", raising=False)


OLD = "no preprocessing\neikonal and couplings\\nremoved\n$R$ as in eq. 3\nmass dimension removed\nMaitre"


def test_incident_replay_refused(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    fig(tmp_path, "target_zgggg_v1", OLD)
    import hashlib
    (tmp_path / "sent").write_text("%s target_zgggg.png 1\n" % hashlib.sha1(b"target_zgggg_v1").hexdigest())  # old record
    h = fig(tmp_path, "target_zgggg_hist", "mass dimension\nno preprocessing\ndipole sum\nemission scales\nantenna")
    assert send_check.label_findings({"files": [h]}, str(tmp_path))
    monkeypatch.setenv("SEND_LABELS_OK", "he asked")
    assert not send_check.label_findings({"files": [h]}, str(tmp_path))


def test_same_labels_split_panel_passes(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    v1 = fig(tmp_path, "target_zgggg_v1", OLD)
    send_check.record_sent([v1], str(tmp_path))
    p = fig(tmp_path, "target_zgggg_hist", OLD)
    assert not send_check.label_findings({"files": [p]}, str(tmp_path))
    q = fig(tmp_path, "target_zgggg_v2", OLD + "\nextra arm")      # added arm refuses
    assert send_check.label_findings({"files": [q]}, str(tmp_path))


def test_no_sent_ancestor_passes(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    send_check.record_sent([fig(tmp_path, "other", "a\nb")], str(tmp_path))
    assert not send_check.label_findings({"files": [fig(tmp_path, "target_zgggg_hist", "x\ny")]}, str(tmp_path))


def test_overwritten_disk_legend_does_not_refuse(tmp_path, monkeypatch):
    import hashlib
    setup(tmp_path, monkeypatch)
    fig(tmp_path, "target_zgggg_v1", OLD)
    fig(tmp_path, "target_zgggg", "other\nlater redraw")           # never sent, overwrote the plain name
    (tmp_path / "sent").write_text("%s target_zgggg.png 1\n" % hashlib.sha1(b"target_zgggg_v1").hexdigest())
    assert not send_check.label_findings({"files": [fig(tmp_path, "target_zgggg_hist", OLD)]}, str(tmp_path))
    (tmp_path / "sent").write_text("deadbeef target_zgggg.png 1\n")   # no copy matches: no reliable ancestor
    assert not send_check.label_findings({"files": [fig(tmp_path, "target_zgggg_hist", "x")]}, str(tmp_path))
