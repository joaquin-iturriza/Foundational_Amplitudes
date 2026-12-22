"""ft_edge step 22 Part A's outcome rule (s22_probe_read, revision 7): incomplete, check, unresolved (full overlap only),
A-i, A-ii, A-iii in that order; the check of each arm's probe/measured against S's, scoped by code path."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis", "ft_edge"))
from s22_probe_read import outcome, check, refused, R, PAIRS


def test_outcomes():
    b = [1.3] * 4
    assert outcome([R] * 4, b) == "A-i"                    # the output moves R x more per step at every read
    assert outcome([R / 1.3] * 4, b) == "A-i"              # at the band's edge
    assert outcome([1.0, 1.2, 0.8, 1.3], b) == "A-ii"      # within the band of 1 at every read
    assert outcome([R, R, 1.0, R], b) == "A-iii"           # one read off
    assert outcome([5.0] * 4, b) == "A-iii"
    w = np.sqrt(R) * 1.01                                  # b > sqrt(R): that read admits both A-i and A-ii
    assert outcome([R, R, 7.0, R], [1.3, 1.3, w, 1.3]) == "A-i"      # the wide read admits both, the others decide: A-i
    assert outcome([R, 5.0, 1.0, R], [1.3, 1.3, w, 1.3]) == "A-iii"  # a read strictly between b and R/b: A-iii
    assert outcome([6.1] * 4, [w] * 4) == "unresolved"     # both labels at all 4 reads
    assert outcome([R, R, float("nan"), R], b) == "incomplete"
    assert outcome([R] * 3, b[:3]) == "incomplete"
    assert outcome([R] * 4, b, "pending") == "check pending" and outcome([R] * 4, b, "failed") == "check failed"


def _check_data(lp_scale=1.0, all_scale=1.0, floor=0.0):
    conts = {(a, s): {"run_dir": f"runs/c_{a}/t{s}"} for a in ("S", "SPatS", "LP", "C") for s in (42, 43, 44)}
    rng = np.random.default_rng(0)
    probe, outs, traj = {}, {}, {}
    for (a, s), r in conts.items():
        v = {k: float(np.exp(rng.normal(0, 0.3))) for k in PAIRS}
        rd = r["run_dir"]
        probe[rd] = {"reads": [{"step": k, "df_rms_each": [v[k] * all_scale * (lp_scale if a == "LP" else 1.0)],
                                "med_r0": 1e-3, "floor_rms": floor} for k in PAIRS]}
        outs[rd] = {"cpu_gpu_rel_max": 1e-4, "steps": [{"step": k + 1, "d_out_rms": v[k] * {42: 1.03, 43: 0.97, 44: 1.0}[s]} for k in PAIRS]}
        traj[rd] = {str(k): 1e-3 for k in PAIRS}
    return {"probe": probe, "outputs": outs, "traj": traj}, conts


def test_check():
    st, _ = check(None, {})
    assert set(st.values()) == {"pending"} and set(refused(st).values()) == {"pending"}
    c, conts = _check_data()
    st, rows = check(c, conts)
    assert set(st.values()) == {"ok"} and len(rows) == 9 and all(r["agree"] for r in rows)
    st, _ = check(*_check_data(all_scale=3.0))             # a bias in every arm cancels in X over S
    assert set(st.values()) == {"ok"}
    st, _ = check(*_check_data(lp_scale=3.0))              # LP's probe 3x its measured change: the fine-tune path refused
    r = refused(st)
    assert st["LP"] == "failed" and r["LP"] == r["C"] == "failed" and r["SP"] == r["SPatS"] == "ok"
    st, rows = check(*_check_data(floor=10.0))             # every pair below resolution: no resolved pair, refused
    assert all(x["below_resolution"] for x in rows) and st["SPatS"] == "failed"
    c, conts = _check_data(); c["traj"]["runs/c_S/t43"]["28660"] = 2e-3   # S's rebuild off its stored val: all refused
    st, _ = check(c, conts)
    assert st["S"] == "failed" and set(refused(st).values()) == {"failed"}
    c, conts = _check_data(); del c["outputs"]["runs/c_C/t43"]
    assert check(c, conts)[0]["C"] == "pending"


def test_check_without_floor():
    c, conts = _check_data()
    for v in c["probe"].values():
        for x in v["reads"]:
            x.pop("floor_rms")
    assert check(c, conts)[0]["LP"] == "pending"           # a probe without the floor (older code) settles nothing
