"""fixed_batch_read: range verdicts, the binomial bar, and a y = x figure with [min, max] bars on both axes."""
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis", "kit_twoloop"))
import fixed_batch_read as f  # noqa: E402


def test_verdict_and_bar(tmp_path):
    assert f.verdict([1, 2, 3], [5 / 2, 4, 5]) == "SAME"
    assert f.verdict([1, 2, 3], [4, 5, 6]) == "LOWER"
    assert f.verdict([7, 8, 9], [4, 5, 6]) == "HIGHER"
    assert f.q95(100) == 9 and f.q95(20) == 3   # Bin(100, 1/20): P(<=8) below 19/20, P(<=9) above
    rows = [(("ggtt", "scr", 100), [1e-3, 2e-3, 3e-3], [4e-3, 5e-3, 6e-3], "HIGHER"),
            (("ggtt", "scr", 316), [1e-3, 2e-3, 3e-3], [1e-3, 2e-3, 25e-4], "SAME")]
    sm = f.summary(rows, "F")
    assert sm["HIGHER"] == 1 and sm["cells"] == 2 and sm["adopt"]
    f.FIG = str(tmp_path)
    png = f.figure("two_loop", "med_abs_ln", "F", rows)
    assert os.path.exists(png) and os.path.exists(png[:-4] + ".pdf")


def test_collect_curves_keeps_archived_runs(tmp_path, monkeypatch):
    """E29537: a re-collect after runs were archived to STORE read 96 of 372 runs and overwrote the file, so curvefig
    found no curve for an earlier cell; the collect now merges into the existing file."""
    import json
    import analysis.common.readers as rd
    f.CURVES = str(tmp_path / "curves.json")
    json.dump({"old__trial_0001_rerunkbs42": [[1], [2.0]], "new__trial_0002_rerunkbs42": [[1], [9.0]]}, open(f.CURVES, "w"))
    monkeypatch.setattr(rd, "site_python", lambda *a, **k: {"new__trial_0002_rerunkbs42": [[1], [3.0]]})
    f.collect_curves(["new"])
    cur = json.load(open(f.CURVES))
    assert cur["old__trial_0001_rerunkbs42"] == [[1], [2.0]] and cur["new__trial_0002_rerunkbs42"] == [[1], [3.0]]


def test_label_defs_only_drawn_and_legend_spot():
    """cold read 2026-12-15: the u u~ -> d d~ curve caption defined 1L, U, K_soft, K_L, prop. masks, MSE(mu) that no
    panel drew; its legend sat in a block outside the axes."""
    d = f.label_defs([("scratch", "$V/(BK)$", ["Maitre target"], f.NLL1), ("fine-tuned, tree+1L", "$V$", [], f.NLL1)])
    assert "tree+1L" in d and "K a loop factor" in d and "Maitre" in d
    for word in ("fine-tuned, 1L =", "U the", "K_soft", "K_L", "prop. masks", "MSE(mu)", "e+e-", "fine-tuned, tree ="):
        assert word not in d, word
    recs = [{"panel": 0, "x": x, "y": y} for x in range(10) for y in (1.0, 9.0)] + [{"panel": 1, "x": x, "y": 9.0 * (x < 5)} for x in range(10)]
    assert f.legend_spot(recs, [{"ylim": [0, 10]}, {"ylim": [0, 10]}]) == (1, "upper right")


if __name__ == "__main__":
    import tempfile, pathlib
    test_verdict_and_bar(pathlib.Path(tempfile.mkdtemp())); print("ok")
