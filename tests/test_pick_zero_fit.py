"""site pick: a site whose probe says '0 fit 11G/4cpu' is not allotted on its past waits (lxplus 2026-12-06: two
kit_benchmark trials placed there waited 5 h). Code under test: ~/.local/bin/site.

    python3 tests/test_pick_zero_fit.py
"""
import _tmpdir  # noqa: F401
import tempfile
import test_run_done_waiter as T

m = T.load_site(tempfile.mkdtemp(prefix="zerofit_"))
REQ = {"mem": "11G", "mem_mb": 11264, "cpus": 4}


def row(site, fit, slots, wait):
    return dict(site=site, state="UP", fit=fit, fit_ever=None, est_wait=None, mine_run=0, mine_q=0, slots_now=slots,
                wait_now=wait, med_run=3600, cap=None, cap_left=None, req=REQ, project="FA")


def test_zero_fit_history_wait_not_chosen():
    lx = row("lxplus", 0, 0, 1800)          # "0 fit 11G/4cpu ... wait ~30 min" from history
    cc = row("ccin2p3", 3, 3, 0)
    plan, _ = m.plan_batch([lx, cc], 2, 1, 1.0)
    assert "lxplus" not in plan and plan == {"ccin2p3": 2}
    assert "0 GPUs fit" in lx["skip"]


def test_hours_over_site_max_time_not_allotted():
    """2026-12-14: `site pick --hours 21 --allow-jeanzay` allotted 5 jobs to Jean Zay, whose QOS maximum is 20 h."""
    jz = row("jeanzay", 8, 8, 0); jz["req"] = dict(REQ, hours=21.0)
    cc = row("ccin2p3", 3, 3, 0); cc["req"] = dict(REQ, hours=21.0)
    jz["project"] = cc["project"] = "FA"
    plan, _ = m.plan_batch([jz, cc], 5, 1, 21.0, True)
    assert "jeanzay" not in plan and "20:00:00" in jz["skip"]
    jz2 = row("jeanzay", 8, 8, 0); jz2["req"] = dict(REQ, hours=20.0)
    assert m.not_allotted_reason(jz2) is None


if __name__ == "__main__":
    test_zero_fit_history_wait_not_chosen(); test_hours_over_site_max_time_not_allotted(); print("ok")
