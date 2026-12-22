"""s20_read.read: the outcome on lambda_1(G) alone, the TV read apart, and the check, on synthetic H20 records."""
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis", "ft_edge"))
import s20_read as S  # noqa: E402

GR = lambda h: [{"embedding_frames": 0.2, "block0": 0.8 - h, "head_mu": h, "muon": 0.5, "adamw": 0.5}] * 2


def rec(trial, lamG, head=0.1, rq=1.0, sd=1.0):
    op = {"lambda": [lamG, lamG / 2], "groups": GR(head), "res_est": [0.0] * 3, "resid": [1e-3] * 3}
    return {"run_dir": f"runs/x/trial_{trial}", "G": op, "H": dict(op),
            "rq": {k: {"rq_H": rq, "second_diff": sd} for k in ("g", "d1")}}


def test_norm_alone_is_outcome_a_with_tv_not_moved():
    runs = [rec(f"1151{i}", 13.0 * (1 + 0.01 * i)) for i in range(3)] + [rec(f"1152{i}", 1.0) for i in range(3)]
    r = S.read(runs)
    assert r["outcome"] == "a" and r["tv"] == "not moved"     # a pure norm change: shares equal (the review's case)


def test_parent_curvature_and_moved_direction():
    runs = [rec(f"1151{i}", 1.0, head=0.5) for i in range(3)] + [rec(f"1152{i}", 1.0, head=0.1 + 0.001 * i) for i in range(3)]
    r = S.read(runs)
    assert r["outcome"] == "b" and r["tv"] == "moved"


def test_failed_check_is_no_outcome():
    runs = [rec("11510", 13.0, rq=1.5)] + [rec(f"1151{i}", 13.0) for i in (1, 2)] + [rec(f"1152{i}", 1.0) for i in range(3)]
    assert "check failed" in S.read(runs)


def test_unconverged_is_no_outcome():
    runs = [rec(f"1151{i}", 13.0) for i in range(3)] + [rec(f"1152{i}", 1.0) for i in range(3)]
    runs[4]["G"] = dict(runs[4]["G"], resid=[0.05, 1e-3, 1e-3])
    assert "unconverged" in S.read(runs)
