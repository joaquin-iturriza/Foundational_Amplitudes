"""site pick / site submit auto never pick a site whose verify timed out (lxplus 2026-12-08, events E22980, E22985:
`pick: lxplus` with 'verify timed out', then rc=2 on a stale checkout), nor one behind local trunk under --no-sync.
Code under test: ~/.local/bin/site.

    python3 tests/test_pick_unverified.py
"""
import _tmpdir  # noqa: F401
import argparse
import tempfile
import test_run_done_waiter as T

m = T.load_site(tempfile.mkdtemp(prefix="unverified_"))
REQ = {"mem": "32G", "mem_mb": 32768, "cpus": 4}


def row(site, fit, slots, wait, **kw):
    return dict(site=site, state="UP", fit=fit, fit_ever=None, est_wait=None, mine_run=0, mine_q=0, slots_now=slots,
                wait_now=wait, med_run=3600, cap=None, cap_left=None, req=REQ, project="FA", reason="r", **kw)


def rows():
    return [row("ccin2p3", 0, 0, 247000), row("lxplus", 1, 1, 0, verify_note="verify timed out (>180 s here)"),
            row("jeanzay", 124, 224, 500000)]


def test_verify_timeout_never_picked():
    assert [r["site"] for r in m.pickable(rows())] == ["jeanzay"]
    only_lx = [r for r in rows() if r["site"] == "lxplus"]
    assert m.pickable(only_lx) == []


def test_submit_auto_skips_stale_no_sync():
    seen = []
    m.rank_sites = lambda *a, **k: (rows()[:2] + [row("stale", 9, 9, 0), row("other", 5, 5, 10)], "lxplus")
    m.project_of = lambda p: {"local": "/x"}
    m.site_of = lambda s: {"name": s}
    def stale(a, pr, sc, sha=None):
        seen.append(sc["name"])
        if sc["name"] == "stale":
            m.die("stale")
    m.check_not_stale = stale
    m.ledger_on = lambda p: False
    a = argparse.Namespace(site="auto", project="FA", allow_jeanzay=True, timeout=1, no_sync=True, item="x",
                           interactive=False, job="j.sh", args=[], branch=None)
    try:
        m.cmd_submit(a)
    except BaseException:
        pass
    assert a.site == "other"
    assert "lxplus" not in seen


if __name__ == "__main__":
    test_verify_timeout_never_picked(); test_submit_auto_skips_stale_no_sync(); print("ok")
