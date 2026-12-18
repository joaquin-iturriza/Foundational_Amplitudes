"""analysis/loop_r/forward_cat.py closed_form (plan loop_r step 21): the verdict per side against C_x."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from analysis.loop_r.forward_cat import closed_form  # noqa: E402


def _side(a02, a01, s01, n01=400):
    return {"rdl_w0.2": [a02, 0, 0], "rdl_w0.2_err": [0.01, 0, 0], "rdl_w0.05": [a02, 0, 0], "rdl_w0.05_err": [0.01, 0, 0],
            "rdl_w0.01": [a01, 0, 0], "rdl_w0.01_err": [s01, 0, 0], "n_w0.2": 10000, "n_w0.05": 2000, "n_w0.01": n01,
            **{f"rdl_w{w}_hi": [a, 0, 0] for w, a in ((0.2, a02), (0.05, a02), (0.01, a01))},
            **{f"rdl_w{w}_hi_err": [0.01, 0, 0] for w in (0.2, 0.05, 0.01)},
            "rdl_pc": [3.0, 0, 0, 0, 0, 0], "rdl_pc_err": [0.05, 0, 0, 0, 0, 0]}


def test_closed_form_verdicts():
    d = {"gg": {"t": _side(2.75, 2.95, 0.03), "u": _side(2.75, 2.75, 0.03), "C_x": {"t": 3.0, "u": 3.0}},
         "noisy": {"t": _side(2.75, 2.0, 0.3), "u": _side(0.4, 0.4, 0.01), "C_x": {"t": 3.0, "u": 0.0}},
         "few": {"t": {"n_w0.2": 40, "n_w0.05": 5, "n_w0.01": 0}, "u": {}, "C_x": {"t": 4 / 3, "u": 0.0}}}
    v = closed_form(d)
    assert v["gg:t"]["verdict"] == "holds"      # moves to C_x as the window narrows
    assert v["gg:u"]["verdict"] == "fails"      # a constant deviation: an extra term, not a fit artefact
    assert v["noisy:t"]["verdict"] == "no verdict" and "noisy:u" not in v   # C_x = 0: outside the Regge form
    assert v["gg:t"]["pc_holds"]
    assert v["few:t"]["verdict"] == "no verdict" and v["few:t"]["n"][0.2] == 40   # too few events: listed, not dropped
