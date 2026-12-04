"""The label guard (2026-12-03, Joaquin: "I didn't ask you to change the labels of the curves"), certain only
(2026-12-04): a redraw of the SAME figure (the send record's full path, or that path with _v<n> added or dropped)
whose legend is not the sent one or a subset of it in order is refused; a figure that shares only a name prefix, or an
old record without its path, never is."""
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks"))
import send_check  # noqa: E402


def fig(d, name, legend):
    (d / (name + ".png")).write_bytes(os.urandom(8))
    (d / (name + ".legend.txt")).write_text("# producer: s.py abc\n%s\n" % legend)
    return str(d / (name + ".png"))


def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(send_check, "SENT_STATE", str(tmp_path / "sent"))
    monkeypatch.setattr(send_check, "SENT_DATA", str(tmp_path / "sent_data"))
    monkeypatch.delenv("SEND_LABELS_OK", raising=False)


OLD = "no preprocessing\neikonal and couplings\\nremoved\n$R$ as in eq. 3\nmass dimension removed\nMaitre"


def test_same_figure_relabelled_refused(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    send_check.record_sent([fig(tmp_path, "target_zgggg", OLD)], str(tmp_path))
    h = fig(tmp_path, "target_zgggg", "mass dimension\nno preprocessing\ndipole sum")    # redrawn in place
    assert send_check.label_findings({"files": [h]}, str(tmp_path))
    v = fig(tmp_path, "target_zgggg_v2", "mass dimension\nno preprocessing\ndipole sum")  # the same, as _v2
    assert send_check.label_findings({"files": [v]}, str(tmp_path))
    monkeypatch.setenv("SEND_LABELS_OK", "he asked")
    assert not send_check.label_findings({"files": [h]}, str(tmp_path))


def test_prefix_sibling_and_old_record_pass(tmp_path, monkeypatch):
    """12-03 17:16 and 12-04 01:01: target_zgggg_hist against target_zgggg, ltr_sofar_uubar_ZZ_nlo against ltr_sofar"""
    setup(tmp_path, monkeypatch)
    send_check.record_sent([fig(tmp_path, "target_zgggg", OLD)], str(tmp_path))
    assert not send_check.label_findings({"files": [fig(tmp_path, "target_zgggg_hist", "x\ny")]}, str(tmp_path))
    import hashlib
    (tmp_path / "sent").write_text("%s other.png 1 - - %s\n" % (hashlib.sha1(b"x").hexdigest(), "a%0Ab"))  # no path column
    assert not send_check.label_findings({"files": [fig(tmp_path, "other", "c")]}, str(tmp_path))


def test_dropped_arm_passes_rename_and_reorder_refused(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    sent = "LLoCa, earlier\nLLoCa, current\nL-GATr slim, earlier\nL-GATr slim, current"
    send_check.record_sent([fig(tmp_path, "zng_collab_mse", sent)], str(tmp_path))
    ok = fig(tmp_path, "zng_collab_mse", "LLoCa, earlier\nLLoCa, current\nL-GATr slim, current")
    assert not send_check.label_findings({"files": [ok]}, str(tmp_path))
    r = fig(tmp_path, "zng_collab_mse", "LLoCa, earlier\nLLoCa, now\nL-GATr slim, current")
    assert send_check.label_findings({"files": [r]}, str(tmp_path))
    o = fig(tmp_path, "zng_collab_mse", "LLoCa, current\nLLoCa, earlier")
    assert send_check.label_findings({"files": [o]}, str(tmp_path))


def test_already_sent_bytes_pass(tmp_path, monkeypatch):
    """12-03 22:38: the v1 sent beside its redraw is the version he has"""
    setup(tmp_path, monkeypatch)
    v1 = fig(tmp_path, "zng_collab_lnratio_v1", "a\nb")
    send_check.record_sent([v1], str(tmp_path))
    fig(tmp_path, "zng_collab_lnratio", "c")
    send_check.record_sent([str(tmp_path / "zng_collab_lnratio.png")], str(tmp_path))
    assert send_check.already_sent(v1) and not send_check.label_findings({"files": [v1]}, str(tmp_path))


def test_two_line_legend_entry_defined_in_caption():
    cap = "$\\alpha$ is the coupling of the first arm and $\\beta$ the second."
    assert send_check.defined_in("$\\alpha$ is the\\ncoupling of the first arm", cap)
    assert not send_check.defined_in("$\\gamma$ is the\\nundefined arm", cap)


def test_caption_override_needs_his_real_words(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
    import plan
    real = "a preliminary version of the final figure for z+ng"
    monkeypatch.setattr(plan, "said_minute", lambda q: "2026-12-04T10:00" if q == real else None)
    send_check.record_sent([fig(tmp_path, "zng_collab_lnratio", "a\nb\nc")], str(tmp_path))
    h = fig(tmp_path, "zng_collab_lnratio", "x\ny")
    ti = lambda cap: {"files": [h], "caption": cap}
    assert not send_check.label_findings(ti('Labels changed: "%s"' % real), str(tmp_path))
    assert not send_check.label_findings(ti('Redrawn. Labels changed: "%s".' % real), str(tmp_path))   # mid-sentence
    assert send_check.label_findings(ti('Labels changed: "words he never typed at all"'), str(tmp_path))
    assert send_check.label_findings(ti("no line"), str(tmp_path))


def test_added_entry_passes_rename_refused(tmp_path, monkeypatch):
    """2026-12-04: the KIT redraws added "training range" and kept every sent entry"""
    setup(tmp_path, monkeypatch)
    sent = "L-GATr slim, target $R$\nLLoCa, asymptotic factor\nMLP, log invariants"
    send_check.record_sent([fig(tmp_path, "kit_zoom", sent)], str(tmp_path))
    ok = fig(tmp_path, "kit_zoom", "training range\n" + sent)
    assert not send_check.label_findings({"files": [ok]}, str(tmp_path))
    r = fig(tmp_path, "kit_zoom", "training range\nL-GATr slim, target $R$\nLLoCa, factor\nMLP, log invariants")
    assert send_check.label_findings({"files": [r]}, str(tmp_path))
