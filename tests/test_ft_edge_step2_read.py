"""ft_edge step2_read: step 9's input-equality check gates the NatS/SP+all pair (step9_design.sh check field)."""
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis", "ft_edge"))
import step2_read as S  # noqa: E402

STATS = {"mom_div": 1.0, "mom_mean": [0.0], "mom_std": [1.0], "dimless_mass_stats": [[0, 1]],
         "offshell_stats": [[1.27, -0.65, 0.0]], "diagram_skip_loop_lines": False, "prepd_std": 5.47}


def rec(**kw):
    return {"stats": dict(STATS, **kw), "tok_md5": "abc"}


def test_equal_inputs():
    assert S.compare_inputs(rec(prepd_std=0.14), rec()) == {"equal": True, "diff": []}   # a non-input key may differ


def test_input_and_tokenizer_differences():
    assert S.compare_inputs(rec(mom_div=2.0), rec())["diff"] == ["mom_div"]
    b = rec(); b["tok_md5"] = "xyz"
    assert S.compare_inputs(rec(), b)["diff"] == ["particle_tokenizer.json"]
    missing = {"stats": None, "tok_md5": None}
    assert not S.compare_inputs(missing, rec())["equal"]


def test_one_style_per_arm():
    # the cold read of 2026-12-15 found one style on two arms across the set (green diamond, sky triangle, x, purple)
    arms = S.NAME9   # every arm, step 9's included
    marks = [mk for _, _, mk in arms.values()]
    assert len(set(marks)) == len(marks) and S.BLOWN_MK not in marks and "x" not in marks
    # an arm's first run of seed 42 shares only its arm's colour
    cols = [c for a, (_, c, _) in arms.items() if not a.endswith("own")]
    assert len(set(cols)) == len(cols)


if __name__ == "__main__":
    test_equal_inputs(); test_input_and_tokenizer_differences(); test_one_style_per_arm(); print("ok")
