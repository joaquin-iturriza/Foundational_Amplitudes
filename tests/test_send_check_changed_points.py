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


# D778 (e): the points a redraw moved are computed against the sent version's stored data, by legend label. Replay:
# uubar -> ZZ, transfer_sofar.json at e55cba8c0 (sent) and 2cbe4d8b3 (redraw): the scratch V/B point at D_train 10^4
# fell 0.00225 -> 0.000879 with no explanation (Joaquin 2026-12-04 "the scratch V/B is lower in the new one").
SENT = {"scratch": [0.0071122789845492335, 0.005989331048289165, 0.0025547120557804963],
        "scratch, V/B": [0.002252580917551408, 0.0010065652247404947, 0.00018148169822420729]}
REDRAW = {"scratch": [0.0029872971758281106, 0.005989331048289165, 0.0008108010213481293],
          "scratch, V/B": [0.0008790249100422738, 0.0010065652247404947, 0.00018148169822420729]}


def draw(base, cells):
    import matplotlib
    matplotlib.use("Agg")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    import plot_style as ps
    fig, ax = ps.subplots() if hasattr(ps, "subplots") else __import__("matplotlib.pyplot").pyplot.subplots()
    for lab, ys in cells.items():
        ax.plot([4, 5, 6], ys, "o-", label=lab)
    ps.save(fig, base)


def test_moved_points_named_by_label(tmp_path, monkeypatch):
    monkeypatch.setattr(send_check, "SENT_STATE", str(tmp_path / "sent"))
    monkeypatch.setattr(send_check, "SENT_DATA", str(tmp_path / "sent_data"))
    d1, d2 = tmp_path / "v1", tmp_path / "v2"
    d1.mkdir(); d2.mkdir()
    draw(str(d1 / "ltr_vb_sofar_uubar_ZZ_nlo"), SENT)
    send_check.record_sent([str(d1 / "ltr_vb_sofar_uubar_ZZ_nlo.png")], str(tmp_path))
    draw(str(d2 / "ltr_vb_sofar_uubar_ZZ_nlo"), REDRAW)
    new = str(d2 / "ltr_vb_sofar_uubar_ZZ_nlo.png")
    bad = send_check.changed_points_findings({"files": [new], "caption": "x axis: D"}, str(tmp_path))
    assert bad and "scratch, V/B (panel 1): x=4: 0.002253 -> 0.000879" in bad[0] and "scratch (panel 1): x=4" in bad[0]
    bad = send_check.changed_points_findings({"files": [new], "caption": "a\nChanged points: scratch at D 10^4 and 10^6 "
                                              "(rerun chosen on validation)"}, str(tmp_path))
    assert bad and "scratch, V/B" in bad[0]                                  # the V/B arm moved and is not named
    assert not send_check.changed_points_findings({"files": [new], "caption": "a\nChanged points: scratch (10^4, 10^6) "
                                                   "and scratch, V/B (10^4): D774 reruns chosen on validation"}, str(tmp_path))
    unchanged = str(d1 / "ltr_vb_sofar_uubar_ZZ_nlo.png")                     # the sent data itself: nothing moved
    assert not send_check.changed_points_findings({"files": [unchanged], "caption": "x"}, str(tmp_path))


def test_first_send_of_a_process_variant_is_not_diffed_against_its_parent(tmp_path, monkeypatch):
    monkeypatch.setattr(send_check, "SENT_STATE", str(tmp_path / "sent"))
    monkeypatch.setattr(send_check, "SENT_DATA", str(tmp_path / "sent_data"))
    (tmp_path / "v1").mkdir()
    draw(str(tmp_path / "v1" / "ltr_vb_sofar"), SENT)
    send_check.record_sent([str(tmp_path / "v1" / "ltr_vb_sofar.png")], str(tmp_path))
    draw(str(tmp_path / "ltr_vb_sofar_uubar_ZZ_nlo"), REDRAW)
    new = str(tmp_path / "ltr_vb_sofar_uubar_ZZ_nlo.png")
    bad = send_check.changed_points_findings({"files": [new], "caption": "x"}, str(tmp_path))
    assert bad and "panel" not in bad[0]                       # the family rule: a Changed points line, no diff
    assert not send_check.changed_points_findings({"files": [new], "caption": "a\nChanged points: none, first per-process figure"}, str(tmp_path))
