"""ft_edge step 22 Part A's outcome rule (s22_probe_read, revision 6): incomplete, check, unresolved, A-i, A-ii, A-iii in
that order, and revision 5's check against the continuations' measured change."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis", "ft_edge"))
from s22_probe_read import outcome, check, R, PAIRS, CHECK_ARMS


def test_outcomes():
    b = [1.3] * 4
    assert outcome([R] * 4, b) == "A-i"                    # the output moves R x more per step at every read
    assert outcome([R / 1.3] * 4, b) == "A-i"              # at the band's edge
    assert outcome([1.0, 1.2, 0.8, 1.3], b) == "A-ii"      # within the band of 1 at every read
    assert outcome([R, R, 1.0, R], b) == "A-iii"           # one read off
    assert outcome([5.0] * 4, b) == "A-iii"
    wide = [1.3, 1.3, np.sqrt(R) * 1.01, 1.3]              # b > sqrt(R): A-i and A-ii both admitted at that read
    assert outcome([R] * 4, wide) == "unresolved" and outcome([1.0] * 4, wide) == "unresolved"
    assert outcome([R, R, float("nan"), R], b) == "incomplete"   # a read without its seeds (n < 2, a missing row)
    assert outcome([R] * 3, b[:3]) == "incomplete"
    assert outcome([R] * 4, b, "pending") == "check pending" and outcome([R] * 4, b, "failed") == "check failed"


def _check_data(scale):
    conts = {(a, s): {"run_dir": f"runs/c_{a}/t{s}"} for a in CHECK_ARMS for s in (42, 43, 44)}
    rng = np.random.default_rng(0)
    probe, meas = {}, {}
    for (a, s), r in conts.items():
        v = {k: float(np.exp(rng.normal(0, 0.3))) for k in PAIRS}   # the seeds' spread
        probe[r["run_dir"]] = {"reads": [{"step": k, "df_rms_each": [v[k] * (scale if a == "LP" else 1.0)]} for k in PAIRS]}
        meas[r["run_dir"]] = {str(k): v[k] * {42: 1.03, 43: 0.97, 44: 1.0}[s] for k in PAIRS}   # gm ratio 1
    return {"probe": probe, "measured": meas}, conts


def test_check():
    assert check(None, {})[0] == "pending"
    c, conts = _check_data(1.0)
    st, rows = check(c, conts)
    assert st == "ok" and len(rows) == 12 and all(r["agree"] for r in rows)
    c, conts = _check_data(3.0)                            # LP's probe 3x its measured change: the probe is refused
    assert check(c, conts)[0] == "failed"
    del c["measured"]["runs/c_C/t43"]["28660"]             # a missing pair: still pending, no label
    assert check(c, conts)[0] == "pending"
