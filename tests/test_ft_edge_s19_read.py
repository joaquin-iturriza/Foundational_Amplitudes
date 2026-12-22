"""s19_read.one: each outcome of step 19's partition (analysis/ft_edge/step19_design.txt revision 3) on synthetic reads."""
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis", "ft_edge"))
import s19_read as S  # noqa: E402


def _rec(full, both, negg, minis=(1.4, 1.6), d1=1.68):
    L = lambda r: {"line": [{"alpha": 1.0, "mse": r, "nll": 0.0}]}
    d = {"d1": L(d1), "full": L(full), "full_both": L(both), "full_scaled": L(full), "full_both_scaled": L(both),
         "neg_g_scaled": L(negg), "rand0_scaled": L(1.5)}
    d.update({f"mini{i}_scaled": L(m) for i, m in enumerate(minis)})
    return {"mse_1": 1.0, "dirs": d, "exact": {"rel_err_muon": 1e-4, "rel_err_adamw": 1e-4}}


def test_outcomes():
    assert S.one(_rec(0.97, 0.96, 0.95))["outcome"] == "a"     # the noise-free steps descend below every draw
    assert S.one(_rec(1.5, 1.5, 0.95))["outcome"] == "b"       # inside the draws, the gradient direction descends
    assert S.one(_rec(1.5, 1.5, 1.2))["outcome"] == "c"        # nothing of that size descends
    assert S.one(_rec(0.97, 1.5, 0.95))["outcome"] == "b"      # one noise-free step not below: not (a)
    assert S.one({"error": "exact replay off"})["error"]


def test_failed_check_is_no_outcome():
    ok = S.one(_rec(1.5, 1.5, 0.95))
    assert S.outcome({"LPmu": {"t0": ok, "t1": ok}}) == "b"
    assert S.outcome({"LPmu": {"t0": ok, "t1": S.one(_rec(1.5, 1.5, 1.2))}}) == "d"
    bad = S.one({"error": "exact replay off", "exact": {"rel_err_muon": 0.3}})
    assert "check failed" in S.outcome({"LPmu": {"t0": ok}, "Cmu": {"t1": bad}})
    assert "check failed" in S.outcome({"LPmu": {"t0": ok, "t1": bad}})


def test_curv_recovers_a_quadratic():
    # L(a) - L0 = a s n + a^2 c n^2 / 2 along a direction of norm n = 5 (3, 4 per kind): s -2, c 8
    q = lambda s, c: {"norm_muon": 3.0, "norm_adamw": 4.0,
                      "line": [{"alpha": a, "mse": 1.0 + a * s * 5 + a * a * c * 25 / 2} for a in (0.25, 0.5, 1.0, 2.0)]}
    rec = {"mse_1": 1.0, "heterosc_mu_only": True,
           "dirs": {"d1": q(-0.5, 2.0), "neg_g_scaled": q(-2.0, 8.0), "rand0_scaled": q(0.0, 0.01)}}
    c = S.curv(rec, gnorm=7.0)
    assert abs(c["curv_u"] - 8.0) < 1e-9 and abs(c["curv_d1"] - 2.0) < 1e-9 and abs(c["curv_rand"][0] - 0.01) < 1e-9
    assert abs(c["step_over_opt_u"] - 5.0 / (2.0 / 8.0)) < 1e-9
    # |g| is the exact norm passed in, never the slope along the per-kind-rescaled -g (here 2, below the true 7)
    assert c["grad"] == 7.0 and "grad" not in S.curv(dict(rec, heterosc_mu_only=False), gnorm=7.0)
