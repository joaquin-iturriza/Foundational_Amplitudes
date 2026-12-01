"""drive.py collect: a COMPLETED trial whose RESULT_JSON is not in its log yet is read again on the next passes
(FA-ccin2p3-c9a1a4db, 2026-12-01), and called lost only after 3 such reads."""
import sys, types, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sweep import drive


def test_unread_completed_waits_three_reads(monkeypatch):
    t = dict(idx=0, hp_idx=1, t_steps=10, status="submitted", rid="FA-x-aaa", site="x")
    smp = types.SimpleNamespace(observe=lambda *a: None, report_failure=lambda hp: None)
    s = types.SimpleNamespace(sampler=smp, name="t", save=lambda: None, cfg={}, in_flight=lambda: [t] if t["status"] == "submitted" else [],
                              result_of=lambda t: None)
    monkeypatch.setattr(drive, "site", lambda *a, **k: "  FA-x-aaa RUNNING -> COMPLETED")
    import sweep.run_trial as rt
    monkeypatch.setattr(rt, "_failure_penalty", lambda *a: None)
    a = types.SimpleNamespace(fetch=False)
    for k in range(3):
        drive.Sweep.collect(s, a)
        assert t["status"] == "submitted" and t["unread"] == k + 1
    drive.Sweep.collect(s, a)
    assert t["status"] == "lost"
