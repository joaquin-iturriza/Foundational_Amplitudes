"""drive.py re-pick: a trial queued on one site moves only when another allowed site ends it > MOVE_H hours sooner and
in under 1/MOVE_X of the time, by site pick's model."""
import sys, os, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sweep import drive


def row(site, wait_h=0.0, slots=0, mine_q=0, mine_run=0, med_run_h=None, state="UP", **kw):
    return dict(site=site, state=state, wait_now=wait_h * 3600, slots_now=slots, mine_q=mine_q, mine_run=mine_run,
                med_run=med_run_h * 3600 if med_run_h else None, **kw)


def test_moves_to_free_site():
    # CC queue full (Slurm says 10 h), lxplus has a free GPU: 12 h stay vs 2 h there
    rows = [row("ccin2p3", wait_h=10, mine_q=5), row("lxplus", slots=3)]
    assert drive.repick_dest("ccin2p3", rows, 2.0) == "lxplus"


def test_keeps_when_margin_small():
    # 3 h stay vs 2 h elsewhere: 1 h sooner but not 2x
    rows = [row("ccin2p3", wait_h=1), row("lxplus", slots=1)]
    assert drive.repick_dest("ccin2p3", rows, 2.0) is None
    # 2x but under 1 h sooner: 0.8 h vs 0.3 h
    rows = [row("ccin2p3", wait_h=0.5), row("lxplus", slots=1)]
    assert drive.repick_dest("ccin2p3", rows, 0.3) is None


def test_keeps_when_free_slot_at_home():
    rows = [row("ccin2p3", slots=1, mine_q=4), row("lxplus", slots=8)]
    assert drive.repick_dest("ccin2p3", rows, 2.0) is None


def test_destination_queue_counts():
    # lxplus free of slots, 6 of mine queued, 1 running at 2 h each: 0.5 + 6*2 + 2 = 14.5 h, worse than staying (6 h)
    rows = [row("ccin2p3", wait_h=4, mine_q=10), row("lxplus", wait_h=0.5, mine_q=6, mine_run=1, med_run_h=2)]
    assert drive.repick_dest("ccin2p3", rows, 2.0) is None


def test_dead_home_and_closed_destinations():
    # home takes no work (cap 0, CC's MaxJobs=0): any site that does wins
    rows = [row("ccin2p3", wait_h=0, cap=0), row("lxplus", wait_h=1)]
    assert drive.repick_dest("ccin2p3", rows, 2.0) == "lxplus"
    # destinations that take no work: kept (held Jean Zay without --allow-jeanzay, a down site, a skipped site)
    rows = [row("ccin2p3", wait_h=20), row("jeanzay", slots=9, state="HELD"), row("lxplus", slots=9, state="DOWN"),
            row("x", slots=9, skip="0 GPUs fit 48G/4cpu")]
    assert drive.repick_dest("ccin2p3", rows, 2.0) is None
    # home not probed (outside --sites): kept
    assert drive.repick_dest("jeanzay", [row("lxplus", slots=9)], 2.0) is None
    # no node can ever hold the request at home: moves
    assert drive.repick_dest("ccin2p3", [row("ccin2p3", fit_ever=0), row("lxplus", wait_h=5)], 2.0) == "lxplus"


def test_temporary_home_states_keep():
    # reviewer case: 48G trials pending on CC with no GPU free now (pick's skip "0 GPUs fit"), lxplus ends in 20 h:
    # stay by the queue model (1 + 2 = 3 h), kept; a down or held home probe keeps its trial too
    far = row("lxplus", wait_h=18)
    assert drive.repick_dest("ccin2p3", [row("ccin2p3", wait_h=1, skip="0 GPUs fit 48G/4cpu"), far], 2.0) is None
    assert drive.repick_dest("ccin2p3", [row("ccin2p3", state="DOWN"), row("lxplus", slots=9)], 2.0) is None
    assert drive.repick_dest("ccin2p3", [row("ccin2p3", state="HELD"), row("lxplus", slots=9)], 2.0) is None


def test_repick_moves_queued_only_and_fills_destination():
    moved = []
    t = lambda i, st: dict(idx=i, rid="FA-ccin2p3-%d" % i, site="ccin2p3", status="submitted", sched_state=st)
    trials = [t(0, "PENDING"), t(1, "RUNNING"), t(2, "PENDING")]
    sw = types.SimpleNamespace(hours=2.0, in_flight=lambda: trials,
                               move=lambda tr, dest, a: moved.append((tr["idx"], dest)) or True)
    # lxplus has one free GPU and nothing queued: the first queued trial takes it, the second then sees 1 queued there
    # ahead of it at 2 h (0 + 1*2 + 2 = 4 h vs 12 h stay: still moves); the running one never moves
    rows = [row("ccin2p3", wait_h=10), row("lxplus", slots=1)]
    drive.repick([sw], None, rows)
    assert moved == [(0, "lxplus"), (2, "lxplus")]
    assert rows[1]["mine_q"] == 2 and rows[1]["slots_now"] == 0


def test_recently_moved_stays():
    moved = []
    tr = dict(idx=0, rid="FA-lxplus-0", site="lxplus", status="submitted", sched_state="IDLE", moved=1000)
    sw = types.SimpleNamespace(hours=2.0, in_flight=lambda: [tr],
                               move=lambda t, dest, a: moved.append(dest) or True)
    rows = [row("lxplus", wait_h=10), row("ccin2p3", slots=1)]
    drive.repick([sw], None, rows, now=1000 + drive.STAY_S - 1)
    assert moved == []
    drive.repick([sw], None, rows, now=1000 + drive.STAY_S)
    assert moved == ["ccin2p3"]


def test_retry_submit_without_run_id_keeps_hp_healthy(monkeypatch):
    # a moved trial (cancelled, now "retry") whose resubmission prints no run id: still retry, hp not diverged
    smp = types.SimpleNamespace(_in_flight={7}, algorithm=types.SimpleNamespace(diverged_configs=set()))
    smp.report_failure = lambda h: smp.algorithm.diverged_configs.add(h)
    t = dict(idx=3, hp_idx=7, hp={}, t_steps=10, status="retry", rid="FA-ccin2p3-x", lost_runs=["FA-ccin2p3-x"])
    sw = types.SimpleNamespace(sampler=smp, st={"trials": {"3": t}}, name="t", mem="8G", time="01:00:00", cpus=4,
                               gpu_min_mem=None, hours=1.0, config_rel="c.yaml", issued=lambda: 4,
                               trials=lambda *st: [t], cpus_on=lambda s: 4, mem_on=lambda s: "8G")
    monkeypatch.setattr(drive, "site", lambda *a, **k: "submitted nothing")
    a = types.SimpleNamespace(item="x", dry_run=False, disk_gb=0.1, yes=False)
    try:
        drive.Sweep.submit(sw, "lxplus", a, t)
        raise AssertionError("no error")
    except RuntimeError:
        pass
    assert t["status"] == "retry" and 7 not in smp.algorithm.diverged_configs and 7 not in smp._in_flight


def test_took_counts_new_submissions():
    rows = [row("lxplus", slots=3)]
    for _ in range(3):
        drive.took(rows, "lxplus")
    assert rows[0]["slots_now"] == 0 and rows[0]["mine_q"] == 3
    # a CC trial (12 h stay) now sees lxplus at 0 + 3*2 + 2 = 8 h: not 2x sooner, kept
    assert drive.repick_dest("ccin2p3", [row("ccin2p3", wait_h=10)] + rows, 2.0) is None


def test_move_cancels_through_site_cancel(monkeypatch):
    # agent_redesign step 48: the move cancels with `site cancel` (registry recorded), never a raw scancel/condor_rm
    calls = []
    t = dict(idx=0, rid="FA-ccin2p3-x", site="ccin2p3", status="submitted")
    sw = types.SimpleNamespace(name="t", data_ready=lambda d, a: True, save=lambda: None,
                               submit=lambda d, a, tr: calls.append(("submit", d)))
    a = types.SimpleNamespace(item="x", dry_run=False)
    answers = {"poll": "  FA-ccin2p3-x  PENDING -> PENDING\n",
               "cancel": "  FA-ccin2p3-x  PENDING -> cancelled on ccin2p3 (1)\n"}
    monkeypatch.setattr(drive, "site", lambda *ar, **k: calls.append(ar) or answers[ar[0]])
    assert drive.Sweep.move(sw, t, "lxplus", a) is True
    assert ("cancel", "FA-ccin2p3-x", "--item", "x", "--trial") in calls and ("submit", "lxplus") in calls
    assert not any("run" == c[0] for c in calls if isinstance(c, tuple))
    # ended meanwhile: `site cancel` records it ended, not cancelled; the trial stays
    calls.clear(); t["status"] = "submitted"
    answers["cancel"] = "  FA-ccin2p3-x  PENDING -> already ended on ccin2p3: COMPLETED, recorded\n"
    assert drive.Sweep.move(sw, t, "lxplus", a) is False and ("submit", "lxplus") not in calls


def test_stall_inflated_wait_moves():
    # lxplus 2026-12-04: pick's wait (5.9 h) learned from the stuck trials themselves; idle 5.1 h, no slot, none running
    rows = [row("lxplus", wait_h=5.9, mine_q=18), row("jeanzay", slots=78)]
    assert drive.repick_dest("lxplus", rows, 0.33, queued_h=5.1, stalled_only=True) == "jeanzay"
    assert drive.repick_dest("lxplus", rows, 0.33, queued_h=1.0, stalled_only=True) is None
    rows[0]["mine_run"] = 1                        # one of mine runs there: the queue moves, the pick stands
    assert drive.repick_dest("lxplus", rows, 0.33, queued_h=5.1, stalled_only=True) is None


def test_never_queued_unknown_requeued(monkeypatch):
    # FA-jeanzay-a9bc353c: registered with sched_id 'gzip: ...' and UNKNOWN forever; a real job id stays in flight
    ts = [dict(idx=5, rid="FA-jeanzay-a", status="submitted"), dict(idx=6, rid="FA-lxplus-b", status="submitted"),
          dict(idx=7, rid="FA-cc-c", status="submitted")]
    ids = {"FA-jeanzay-a": "gzip: stdin: not in gzip format", "FA-lxplus-b": "13284574.0",
           "FA-cc-c": "sbatch: WARNING: due to an incident affecting SPS storage, jobs may remain pending..."}
    monkeypatch.setattr(drive, "site", lambda *a, **k: "  FA-jeanzay-a  UNKNOWN -> UNKNOWN\n  FA-lxplus-b  UNKNOWN -> UNKNOWN\n  FA-cc-c  UNKNOWN -> UNKNOWN\n")
    monkeypatch.setattr(drive, "sched_id", ids.get)
    sw = types.SimpleNamespace(in_flight=lambda: ts, name="t")
    drive.Sweep.collect(sw, types.SimpleNamespace(fetch=False))
    assert ts[0]["status"] == "retry" and ts[0]["lost_runs"] == ["FA-jeanzay-a"]
    assert ts[1]["status"] == "submitted" and ts[1]["sched_state"] == "UNKNOWN"
    assert ts[2]["status"] == "submitted" and ts[2]["sched_state"] == "UNKNOWN"  # warning text: queued, not requeued


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))


def test_stalled_home_moves():
    # lxplus says ~30 min but the trial has sat 1.2 h with none of mine running: stay >= 1.2 + 0.3 h vs 0.3 h on JZ
    rows = [row("lxplus", wait_h=0.5, mine_q=67), row("jeanzay", slots=100)]
    assert drive.repick_dest("lxplus", rows, 0.3) is None
    assert drive.repick_dest("lxplus", rows, 0.3, queued_h=1.2) == "jeanzay"
    # with jobs of mine running there the queue is moving: the pick's estimate stands
    rows[0]["mine_run"] = 3
    assert drive.repick_dest("lxplus", rows, 0.3, queued_h=1.2) is None


def test_recently_moved_moves_only_when_stalled():
    rows = [row("lxplus", wait_h=0.5, mine_q=41), row("jeanzay", slots=100)]
    assert drive.repick_dest("lxplus", rows, 0.3, queued_h=0.5, stalled_only=True) is None
    assert drive.repick_dest("lxplus", rows, 0.3, queued_h=1.8, stalled_only=True) == "jeanzay"
    rows = [row("ccin2p3", wait_h=10, mine_q=5), row("lxplus", slots=3)]   # clearly sooner, but not stalled
    assert drive.repick_dest("ccin2p3", rows, 2.0, stalled_only=True) is None


def test_unprobed_home_moves_when_its_queue_age_says_stalled():
    # Jean Zay probe timed out (DOWN) while 13 trials sat 10-12 h on Priority; CC had a 40G GPU free (2026-12-04)
    rows = [row("jeanzay", state="DOWN"), row("ccin2p3", slots=2)]
    assert drive.repick_dest("jeanzay", rows, 8.7, queued_h=10.5, stalled_only=True) == "ccin2p3"
    assert drive.repick_dest("jeanzay", rows, 8.7, queued_h=5.0) is None        # young trial: keeps its place
    rows = [row("jeanzay", state="DOWN"), row("ccin2p3", wait_h=20)]
    assert drive.repick_dest("jeanzay", rows, 8.7, queued_h=10.5) is None       # nowhere clearly sooner


def test_priority_held_home_moves():
    # Jean Zay 2026-12-04: 51 GPUs fit 40G, Slurm's wait 20.7 h, 4 of mine running, the trial queued 12 h; CC 2 fit now
    rows = [row("jeanzay", wait_h=20.7, slots=51, mine_run=4, mine_q=12), row("ccin2p3", wait_h=10.9, slots=2)]
    assert drive.repick_dest("jeanzay", rows, 8.7, queued_h=12.0, stalled_only=True) == "ccin2p3"
    assert drive.repick_dest("jeanzay", rows, 8.7, queued_h=2.0) is None          # young: the free slot stands


def _submit_ok(monkeypatch, t, t0):
    smp = types.SimpleNamespace(_in_flight=set(), algorithm=types.SimpleNamespace(diverged_configs=set()))
    st = {"trials": {"3": t}}
    sw = types.SimpleNamespace(sampler=smp, st=st, name="t", mem="8G", time="01:00:00", cpus=4,
                               gpu_min_mem=None, hours=1.0, config_rel="c.yaml", issued=lambda: 4,
                               trials=lambda *s: [x for x in st["trials"].values() if x["status"] in s],
                               cpus_on=lambda s: 4, mem_on=lambda s: "8G", save=lambda: None)
    monkeypatch.setattr(drive, "site", lambda *a, **k: "submitted run FA-ccin2p3-new0001")
    drive.Sweep.submit(sw, "ccin2p3", types.SimpleNamespace(item="x", dry_run=False, disk_gb=0.1, yes=False), t0)
    return st["trials"]["3"]


def test_plain_retry_drops_an_old_move_hold(monkeypatch):
    # catcase 2026-12-04: retried trials kept an earlier move's stamp and STAY_S held them queued on Jean Zay
    t = dict(idx=3, hp_idx=7, hp={}, t_steps=10, status="retry", rid="FA-jeanzay-x", moved=123)
    assert "moved" not in _submit_ok(monkeypatch, t, None)
    t = dict(idx=3, hp_idx=7, hp={}, t_steps=10, status="retry", rid="FA-jeanzay-x", moved=123)
    assert _submit_ok(monkeypatch, t, t)["moved"] == 123      # a move keeps its own stamp
