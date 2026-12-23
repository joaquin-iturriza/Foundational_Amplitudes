"""`site wait` (design C3, 2026-12-18): a worker's one wait on its batch exits only on what needs the worker.
Replays on a scratch registry with a fake clock; the code under test is ~/.local/bin/site (wait_verdict, cmd_wait).

  W1  one failure among 57 runs (after the first completions): no exit until all 57 have ended (exit 0)
  W2  2 failures in 57: no exit until all end; 15 failures in 57 (max(3, ceil(57/4))): exit 4 at the 15th; a
      batch of 4 where three fail after one completes: exit 4
  W2b the first run to end fails, the rest complete: no exit until all end (a single failure wakes no one)
  W2c the first three to end fail: setup failure, exit 3 at the third
  W2d a batch of two, both fail: setup failure, exit 3 (min(3, n) = 2)
  W3  the 2026-12-04 Jean Zay queue (13 trials pending ~15 h at 64 GB while CC had GPUs): exit 5 just after 6 h;
      with no free GPUs elsewhere it waits the 15 h out and exits 0 when they end
  W4  a stale supervisor heartbeat: the wait polls the schedulers itself, never more often than every 300 s; with a
      fresh heartbeat it never polls
  W5  stuck: running past its requested time; running 15 min with an empty log; pending over 2x its queue_s (the
      site's queue estimate from the pick before submission plus its wall time); with none recorded: 72 h on slurm
  W6  a site alert naming the batch's site (opened during the wait) exits 6; one about another site does not
  W7  --sweep: a driver with no change for 2 h exits 5; its done-file rc=0 exits 0, rc=1 exits 7; three new failed trials
      exit 4; failures already there when the wait began do not count
  W8  on exit the wait prints the "his words" field of its runs' item's STUDIES.md section (design H10 item 17);
      an item with no section prints none; a --sweep with no run in flight prints the words of the active or held
      item whose globs name the sweep (finding 7, H review), never of a `*` item
  W9  the 2026-12-18 finetune_mechanism replay: 18 CC runs of 0.5-4 h wall, pending on Priority, CC's planned queue
      ~136 h: no exit at 1 h (the old 2x-wall rule's exit) nor through 90 h; they run and end, exit 0; past 2x the
      plan (~272 h) the verdict is overdue
  W10 a later wave: queued behind the batch's own runs on the site, its overdue clock restarts at their last start
      or end: no exit
  W11 blocked by the scheduler, the same line read again over 30 min: held (JobHeld*, "launch failed requeued held",
      "user env retrieval failed requeued held"), PartitionTimeLimit, per-job QOS limits, QOSNotAllowed, QOSMin*,
      a used-up allocation (AssocGrpGRESMinutes), BadConstraints, DependencyNeverSatisfied, a parent that FAILED:
      exit 5 at 30 min; condor HELD at once; a blocked line read once and then never again (site silent): no exit
  W12 ordinary queuing never blocks: Priority, Resources, Dependency on a live parent, per-user and group caps,
      *RunMinutes, ReqNodeNotAvail (drained nodes or maintenance); a flapping reason never reaches 30 min; the CC
      feeder's ordinary words are ordinary here too
  W13 told: a nonzero exit is not given again for the same run and reason within 24 h (overdue, overtime, a site alert, an idle
      sweep, exits 3 and 4 under one key); a new reason or a new alert is; after 24 h it is again (a dead worker's
      orphan wait took it), or at once with --fresh; rows past 24 h are pruned, the failures key of an ended run
      held its 24 h (exit 4, exit 5, restart: no exit 4)
  W14 the reasons' source: the supervisor's squeue read records pend_reason/pend_since/pend_read; an ssh error is
      no reason; with a stale heartbeat the wait reads the reason of its PENDING slurm runs itself
  W15 planned_queue: max(the site's wait_now rows, its plan wait0) + wall from a fresh placement file of the project
      (never another batch's finish_h); stale or missing: None. The 2026-12-18 Jean Zay file (free GPUs, plan wait0
      0, slurm 33.2 h): 5 h pending on Priority is no exit
  W16 no estimate recorded: condor IDLE 1 h, slurm 72 h
Run:  .venv-cpu/bin/python -m pytest tests/test_site_wait_exits.py
"""
import _tmpdir  # noqa: F401
import argparse, json, os, re, sys, tempfile
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_run_done_waiter import load_site      # noqa: E402

H = 3600
T0 = 1_800_000_000


class World:
    """A scratch registry, a clock, and a timeline {offset s: [(run, state)]} applied as the clock passes."""

    def __init__(self, tmp, fresh=True):
        tmp = tempfile.mkdtemp(dir=tmp)         # one registry per world
        self.m = m = load_site(tmp)
        self.tmp, self.t, self.fresh, self.timeline, self.polls = tmp, float(T0), fresh, [], []
        self.reads = True       # the supervisor re-reads each pending run's reason every pass (pend_read)
        m._now = lambda: self.t
        m._sleep = self.sleep
        m._log_empty = lambda rid: False            # a test replaces it; nothing here reaches a site
        m.run_ssh = m.rank_sites = self.no_site
        # the scheduler agrees with the registry (a stuck verdict is confirmed against it); a test replaces it
        m._never_started = lambda sc, sid: False
        m._sched_state = lambda sc, sid: self.c.execute("SELECT state FROM runs WHERE sched_id=?", (sid,)).fetchone()[0]
        self.c = m.ldb()
        self.beat()

    @staticmethod
    def no_site(*a, **k):
        raise AssertionError("a test reached for a site")

    def beat(self):
        with open(self.m.heartbeat_file("FA"), "w") as f:
            f.write(str(int(self.t if self.fresh else T0 - 10 * H)))

    def add(self, rid, site="ccin2p3", state="PENDING", wall_h=2.0, sub=0, seen=None, queue_h=None, reason=None,
            since=0, sched=None):
        sched = sched or str(self.c.execute("SELECT COUNT(*) FROM runs").fetchone()[0] + 100)
        self.c.execute("INSERT INTO runs (id,project,site,state,submitted,wall_s,running_seen,sched_id,queue_s,"
                       "pend_reason,pend_since,pend_read) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                       (rid, "FA", site, state, int(T0 + sub), int(wall_h * H) if wall_h else None, seen, sched,
                        int(queue_h * H) if queue_h else None, reason, int(T0 + since) if reason else None,
                        int(T0 + since) if reason else None))
        self.c.commit()

    def at(self, off, rid, state):
        self.timeline.append((T0 + off, rid, state))

    def sleep(self, s):
        self.t += s
        for when, rid, st in sorted(self.timeline):
            if when <= self.t:
                fin = int(when) if st in self.m.TERMINAL else None
                seen = int(when) if st == "RUNNING" else None
                self.c.execute("UPDATE runs SET state=?, finished=COALESCE(?,finished), "
                               "running_seen=COALESCE(running_seen,?) WHERE id=?", (st, fin, seen, rid))
        self.timeline = [x for x in self.timeline if x[0] > self.t]
        if self.reads:
            self.c.execute("UPDATE runs SET pend_read=? WHERE pend_reason IS NOT NULL AND state='PENDING'",
                           (int(self.t),))
        self.c.commit()
        self.beat()
        if self.t > T0 + 100 * H:
            raise AssertionError("the wait never exited")

    def wait(self, runs=(), sweep=(), every=60):
        with pytest.raises(SystemExit) as e:
            self.m.cmd_wait(argparse.Namespace(runs=list(runs), sweep=list(sweep), every=every))
        return e.value.code, (self.t - T0) / H


@pytest.fixture
def world():
    with tempfile.TemporaryDirectory() as tmp:
        yield lambda **k: World(tmp, **k)


def ids(n, site="ccin2p3"):
    return ["FA-%s-%08x" % (site, i) for i in range(n)]


def test_w1_one_failure_in_57_no_exit(world):
    w = world()
    rs = ids(57)
    for i, r in enumerate(rs):
        w.add(r, state="RUNNING", seen=T0)
        w.at(600 + 60 * i, r, "FAILED" if i == 10 else "COMPLETED")
    code, h = w.wait(rs)
    assert code == 0 and h >= (600 + 60 * 56) / H, (code, h)


def test_w2_two_failures_in_57_no_exit(world):
    w = world()
    rs = ids(57)
    for i, r in enumerate(rs):
        w.add(r, state="RUNNING", seen=T0)
        w.at(600 + 60 * i, r, "FAILED" if i in (5, 30) else "COMPLETED")
    code, h = w.wait(rs)
    assert code == 0 and h >= (600 + 60 * 56) / H, (code, h)


def test_w2_fifteen_failures_in_57(world):
    # max(3, ceil(57/4)) = 15: exit 4 at the 15th failure, not before
    w = world()
    rs = ids(57)
    for i, r in enumerate(rs):
        w.add(r, state="RUNNING", seen=T0)
        w.at(600 + 60 * i, r, "COMPLETED" if i % 2 == 0 else "FAILED")    # the 15th failure is run 29
    code, h = w.wait(rs)
    assert code == 4 and (600 + 60 * 29) / H <= h < (600 + 60 * 30) / H, (code, h)


def test_w2_batch_of_four_three_fail_after_one_completes(world):
    w = world()
    rs = ids(4)
    for i, r in enumerate(rs):
        w.add(r, state="RUNNING", seen=T0)
        w.at(600 * (i + 1), r, "COMPLETED" if i == 0 else "FAILED")
    code, h = w.wait(rs)
    assert code == 4 and 2400 / H <= h < 2500 / H, (code, h)


def test_w2b_first_failure_alone_no_exit(world):
    w = world()
    rs = ids(5)
    for i, r in enumerate(rs):
        w.add(r, state="RUNNING", seen=T0)
        w.at(600 * (i + 1), r, "FAILED" if i == 0 else "COMPLETED")
    code, h = w.wait(rs)
    assert code == 0 and h >= 3000 / H, (code, h)


def test_w2c_setup_failure_first_three(world):
    w = world()
    rs = ids(5)
    for i, r in enumerate(rs):
        w.add(r, state="RUNNING", seen=T0)
        w.at(600 * (i + 1), r, "FAILED" if i < 3 else "COMPLETED")
    code, h = w.wait(rs)
    assert code == 3 and 1800 / H <= h < 1900 / H, (code, h)   # at the third failure, not the second


def test_w2d_batch_of_two_both_fail(world):
    w = world()
    rs = ids(2)
    for i, r in enumerate(rs):
        w.add(r, state="RUNNING", seen=T0)
        w.at(600 * (i + 1), r, "FAILED")
    code, h = w.wait(rs)
    assert code == 3 and 1200 / H <= h < 1300 / H, (code, h)


def test_w3_jean_zay_queue_15h(world, monkeypatch):
    # 2026-12-04T13:36: 13 catalog trials queued about 15 h on Jean Zay at 64 GB; wall time 20 h (JZ's cap)
    for free, want in ((["ccin2p3"], 5), ([], 0)):
        w = world()
        probes = []
        monkeypatch.setattr(w.m, "rank_sites", lambda *a, **k: (probes.append(w.t) or (
            [{"site": s, "state": "UP", "wait_now": 0, "slots_now": 4} for s in free], None)))
        monkeypatch.setattr(w.m, "not_allotted_reason", lambda r: None)
        rs = ids(13, "jeanzay")
        for r in rs:
            w.add(r, site="jeanzay", state="PENDING", wall_h=20)
            w.at(15 * H, r, "RUNNING")
            w.at(15 * H + 1800, r, "COMPLETED")
        code, h = w.wait(rs, every=300)
        assert code == want, (free, code, h)
        if want == 5:
            assert 6 <= h < 6.2, h
        else:
            assert h >= 15.5 and all(b - a >= w.m.WAIT_PICK_EVERY for a, b in zip(probes, probes[1:])), probes


def test_w4_stale_heartbeat_polls(world, monkeypatch):
    for fresh in (False, True):
        w = world(fresh=fresh)
        calls = []

        def state(sc, sid):
            calls.append(w.t)
            return "COMPLETED" if w.t - T0 > 1200 else "RUNNING"
        monkeypatch.setattr(w.m, "_sched_state", state)
        monkeypatch.setattr(w.m, "_log_empty", lambda rid: False)
        rs = ids(2)
        for r in rs:
            w.add(r, state="RUNNING", seen=T0)
        if fresh:
            for r in rs:
                w.at(1500, r, "COMPLETED")
        code, h = w.wait(rs, every=60)
        assert code == 0
        if fresh:
            assert not calls
        else:
            polls = sorted(set(calls))
            assert polls and all(b - a >= 300 for a, b in zip(polls, polls[1:])), polls


def test_w5_stuck(world, monkeypatch):
    w = world()
    monkeypatch.setattr(w.m, "_log_empty", lambda rid: False)
    w.add("FA-ccin2p3-aaaaaaaa", state="RUNNING", wall_h=1, seen=T0)
    code, h = w.wait(["FA-ccin2p3-aaaaaaaa"])
    assert code == 5 and 1 <= h < 1.05
    w = world()
    monkeypatch.setattr(w.m, "_log_empty", lambda rid: True)
    w.add("FA-ccin2p3-bbbbbbbb", state="RUNNING", wall_h=5, seen=T0)
    code, h = w.wait(["FA-ccin2p3-bbbbbbbb"])
    assert code == 5 and 0.25 <= h < 0.3
    w = world()
    w.add("FA-ccin2p3-cccccccc", state="PENDING", wall_h=1, queue_h=3)
    code, h = w.wait(["FA-ccin2p3-cccccccc"])
    assert code == 5 and 6 <= h < 6.05, h                      # 2x the planned 3 h, not 2x the 1 h wall
    w = world()
    w.add("FA-ccin2p3-cccccccd", state="PENDING", wall_h=1)
    code, h = w.wait(["FA-ccin2p3-cccccccd"])
    assert code == 5 and 72 <= h < 72.05, h                    # no planned queue time: the backstop


def test_w6_site_alert(world, monkeypatch):
    w = world()
    monkeypatch.setattr(w.m, "_log_empty", lambda rid: False)
    w.add("FA-jeanzay-dddddddd", site="jeanzay", state="RUNNING", wall_h=10, seen=T0)
    w.c.execute("INSERT INTO events (ts,project,kind,key,msg) VALUES (?,?,?,?,?)",
                (T0 - 60, "FA", "ALERT", "DISK x jeanzay", "old: open before the wait"))
    w.c.execute("INSERT INTO events (ts,project,kind,key,msg) VALUES (?,?,?,?,?)",
                (T0 + 600, "FA", "ALERT", "DISK site run ccin2p3 FA", "ccin2p3: 99% full"))
    w.c.commit()
    w.at(1800, "FA-jeanzay-dddddddd", "RUNNING")
    w.timeline.append((T0 + 1200, None, None))
    orig = w.sleep

    def sleep(s):
        orig(s)
        if w.t >= T0 + 1200 and not getattr(w, "_alerted", False):
            w._alerted = True
            w.c.execute("INSERT INTO events (ts,project,kind,key,msg) VALUES (?,?,?,?,?)",
                        (int(w.t), "FA", "ALERT", "DISK timeout 300 site run --recurring jeanzay FA -- disk_watch",
                         "jeanzay file quota 99.6% full"))
            w.c.commit()
    w.m._sleep = sleep
    code, h = w.wait(["FA-jeanzay-dddddddd"])
    assert code == 6 and 1200 / H <= h < 1300 / H, (code, h)


def sweep_dir(tmp, trials):
    d = os.path.join(tmp, "sweeps_local", "s1")
    os.makedirs(d, exist_ok=True)
    json.dump({"trials": trials, "prebuild": {}}, open(os.path.join(d, "driver_state.json"), "w"))
    return d


def test_w7_sweep(world, monkeypatch):
    w = world()
    old = {"0": {"rid": "FA-lxplus-00000001", "status": "retry", "lost_runs": ["FA-lxplus-0000000a",
                                                                               "FA-lxplus-0000000b"]}}
    d = sweep_dir(w.tmp, old)
    os.utime(os.path.join(d, "driver_state.json"), (T0, T0))
    code, h = w.wait(sweep=[d])
    assert code == 5 and 2 <= h < 2.05, (code, h)          # the two old lost runs do not count; no change for 2 h

    for rc, want in ((0, 0), (1, 7)):
        w = world()
        d = sweep_dir(w.tmp, old)
        os.utime(os.path.join(d, "driver_state.json"), (T0, T0))
        orig = w.sleep

        def sleep(s, rc=rc, d=d, orig=orig):
            orig(s)
            if w.t >= T0 + 1800:
                json.dump({"rc": rc, "log": "x.log"}, open(os.path.join(d, "detach.done"), "w"))
        w.m._sleep = sleep
        code, h = w.wait(sweep=[d])
        assert code == want and 0.5 <= h < 0.55, (rc, code, h)
        os.remove(os.path.join(d, "detach.done"))

    w = world()
    d = sweep_dir(w.tmp, {"0": {"rid": "r0", "status": "observed"}})
    os.utime(os.path.join(d, "driver_state.json"), (T0, T0))
    orig = w.sleep

    def sleep(s):
        orig(s)
        if w.t >= T0 + 600 and not os.path.exists(d + "/x"):
            open(d + "/x", "w").close()
            sweep_dir(w.tmp, {"0": {"rid": "r0", "status": "observed"},
                              "1": {"rid": "r1", "status": "failed"}, "2": {"rid": "r2", "status": "lost"},
                              "3": {"rid": "r3", "status": "failed"}})
            os.utime(os.path.join(d, "driver_state.json"), (w.t, w.t))
    w.m._sleep = sleep
    code, h = w.wait(sweep=[d])
    assert code == 4 and 600 / H <= h < 700 / H, (code, h)


def test_w8_exit_prints_his_words(world, monkeypatch, capsys, tmp_path):
    w = world()
    (tmp_path / "STUDIES.md").write_text(
        "# Studies\n\n## ft_x: a study\n\n- status: running\n- his words:\n  - \"look into anything and everything\" "
        "(2026-12-01)\n  - \"and the weights too\"\n- decisions: D1\n\n## other: x\n\n- his words: \"not this one\"\n")
    monkeypatch.setattr(w.m, "cfg_projects", lambda: {"FA": {"local": str(tmp_path)}})
    rs = ids(2)
    for i, r in enumerate(rs):
        w.add(r, state="RUNNING", seen=T0)
        w.at(600 * (i + 1), r, "COMPLETED")
    w.c.execute("UPDATE runs SET item='ft_x'")
    w.c.commit()
    code, _ = w.wait(rs)
    out = capsys.readouterr().out
    assert code == 0 and "his words (STUDIES.md, ft_x)" in out and "look into anything and everything" in out \
        and "and the weights too" in out and "D1" not in out.split("his words")[-1] and "not this one" not in out, out
    w2 = world()
    w2.add("FA-ccin2p3-000000ff", state="RUNNING", seen=T0)
    w2.at(600, "FA-ccin2p3-000000ff", "COMPLETED")
    w2.c.execute("UPDATE runs SET item='no_section'")
    w2.c.commit()
    monkeypatch.setattr(w2.m, "cfg_projects", lambda: {"FA": {"local": str(tmp_path)}})
    code, _ = w2.wait(["FA-ccin2p3-000000ff"])
    assert code == 0 and "his words" not in capsys.readouterr().out


def test_w8_sweep_prints_its_items_words(world, monkeypatch, capsys, tmp_path):
    """repo-reviewer finding 7 (H review): a `site wait --sweep` with no run in flight prints the words of the item
    whose --match names the sweep (active or held), not those of an item matching every name (`*`) or of a done one"""
    w = world()
    (tmp_path / "STUDIES.md").write_text(
        "# Studies\n\n## sw_study: s\n\n- status: running\n- his words:\n  - \"drive that sweep\" (2026-12-02)\n"
        "\n## every: e\n\n- his words: \"every run\"\n\n## gone: g\n\n- his words: \"done item\"\n")
    monkeypatch.setattr(w.m, "cfg_projects", lambda: {"FA": {"local": str(tmp_path)}})
    for iid, match, st in (("sw_study", "zz_other_*,s1*", "held"), ("every", "*", "active"), ("gone", "s1", "done")):
        w.c.execute("INSERT INTO items (project,id,title,decision,match,status,created,updated) VALUES (?,?,?,?,?,?,?,?)",
                    ("FA", iid, iid, "D1", match, st, 1, 1))
    w.c.commit()
    d = sweep_dir(w.tmp, {"0": {"rid": "r0", "status": "observed"}})
    os.utime(os.path.join(d, "driver_state.json"), (T0, T0))
    code, _ = w.wait(sweep=[d])
    out = capsys.readouterr().out
    assert code == 5 and "his words (STUDIES.md, sw_study)" in out and "drive that sweep" in out, out
    assert "every run" not in out and "done item" not in out, out


def test_w9_finetune_mechanism_cc_queue(world):
    # 2026-12-18 ~19:00: 18 runs on ccin2p3 (wall 0.5, 1.5, 2.25, 4 h), `site pick` planned CC's queue at ~136 h;
    # the old rule exited 1 h after submission (pending > 2x the 0.5 h wall)
    w = world()
    walls = [0.5] * 3 + [1.5] * 3 + [4] * 6 + [2.25] * 6
    rs = ids(18)
    for r, wh in zip(rs, walls):
        w.add(r, state="PENDING", wall_h=wh, queue_h=136, reason="Priority|(null)", since=60)
        w.at(90 * H, r, "RUNNING")
        w.at(90 * H + wh * H, r, "COMPLETED")
    code, h = w.wait(rs, every=300)
    assert code == 0 and h >= 94, (code, h)
    runs = [{"id": r, "site": "ccin2p3", "state": "PENDING", "submitted": T0, "finished": None, "wall_s": int(wh * H),
             "queue_s": 136 * H, "pend_reason": "Priority|(null)", "pend_since": T0} for r, wh in zip(rs, walls)]
    assert w.m.wait_verdict(runs, T0 + 1 * H) is None
    assert w.m.wait_verdict(runs, T0 + 271 * H) is None
    code, why, keys = w.m.wait_verdict(runs, T0 + 273 * H)
    assert code == 5 and "2x the 136.0 h queue" in why and keys == [(rs[0], "overdue")], why


def test_w10_later_wave(world):
    # 18 jobs, 4 at a time, 4 h each, the site's estimate 0.5 h (queue_s 4.5 h): the last wave starts at ~16 h, past
    # 2x 4.5 h from submission, but the batch moved on the site every 4 h
    w = world()
    rs = ids(18)
    for i, r in enumerate(rs):
        w.add(r, state="PENDING", wall_h=4, queue_h=4.5)
        start = 4 * H * (i // 4)
        w.at(start, r, "RUNNING")
        w.at(start + 4 * H - 600, r, "COMPLETED")
    code, h = w.wait(rs, every=300)
    assert code == 0 and h >= 19.8, (code, h)


@pytest.mark.parametrize("line", ["JobHeldAdmin|", "JobHeldUser|", "launch failed requeued held|",
                                  "PartitionTimeLimit|", "QOSMaxWallDurationPerJobLimit|", "BadConstraints|",
                                  "DependencyNeverSatisfied|afterok:7", "AssocGrpGRESMinutes|", "QOSNotAllowed|",
                                  "QOSMinGRES|", "user env retrieval failed requeued held|"])
def test_w11_blocked_reason(world, line):
    w = world()
    w.add("FA-ccin2p3-0000000b", state="PENDING", wall_h=2, queue_h=136, reason=line, since=600)
    code, h = w.wait(["FA-ccin2p3-0000000b"])
    assert code == 5 and 2400 / H <= h < 2460 / H, (line, code, h)   # 30 min after the line was first read (10 min)


def test_w11_dead_parent_and_condor_held(world, capsys):
    w = world()
    w.add("FA-ccin2p3-000000a0", state="FAILED", sched="7")
    w.add("FA-ccin2p3-000000a1", state="PENDING", wall_h=2, queue_h=136, reason="Dependency|afterok:7(failed)",
          sched="8")
    code, h = w.wait(["FA-ccin2p3-000000a1"])
    assert code == 5 and h < 0.55 and "ended FAILED" in capsys.readouterr().out, (code, h)
    w = world()
    w.add("FA-lxplus-000000b0", site="lxplus", state="HELD", wall_h=2, queue_h=10)
    code, h = w.wait(["FA-lxplus-000000b0"])
    assert code == 5 and h < 0.05, (code, h)


@pytest.mark.parametrize("line", ["Priority|(null)", "Resources|", "Dependency|afterok:7", "QOSMaxJobsPerUserLimit|",
                                  "AssocGrpGRES|", "AssocMaxJobsLimit|", "ReqNodeNotAvail, Reserved for maintenance|",
                                  "ReqNodeNotAvail, UnavailableNodes:jzxh[1-3]|", "AssocGrpGRESRunMinutes|"])
def test_w12_ordinary_queuing(world, line):
    w = world()
    w.add("FA-ccin2p3-000000c0", state="RUNNING", sched="7", seen=T0, wall_h=50)     # the parent, alive
    w.add("FA-ccin2p3-000000c1", state="PENDING", wall_h=2, queue_h=40, reason=line, sched="8")
    w.at(30 * H, "FA-ccin2p3-000000c0", "COMPLETED")
    w.at(30 * H, "FA-ccin2p3-000000c1", "RUNNING")
    w.at(31 * H, "FA-ccin2p3-000000c1", "COMPLETED")
    code, h = w.wait(["FA-ccin2p3-000000c1"], every=300)
    assert code == 0 and h >= 31, (line, code, h)


def test_w12_flapping_reason(world):
    w = world()
    rid = "FA-ccin2p3-000000d0"
    w.add(rid, state="PENDING", wall_h=2, queue_h=40, reason="Priority|", since=0)
    orig = w.sleep

    def sleep(s):          # the supervisor reads a blocked line at 10 and 40 min, Priority in between
        orig(s)
        line = "BadConstraints|" if (w.t - T0) // (20 * 60) % 2 else "Priority|"
        w.c.execute("UPDATE runs SET pend_since=CASE WHEN pend_reason IS ? THEN pend_since ELSE ? END, pend_reason=? "
                    "WHERE id=?", (line, int(w.t), line, rid))
        w.c.commit()
        if w.t - T0 > 5 * H:
            w.c.execute("UPDATE runs SET state='COMPLETED', finished=? WHERE id=?", (int(w.t), rid))
            w.c.commit()
    w.m._sleep = sleep
    code, h = w.wait([rid])
    assert code == 0, (code, h)        # 20-min stretches of BadConstraints never reach 30 min


def test_w13_told_once(world, monkeypatch, tmp_path):
    w = world()
    w.add("FA-ccin2p3-000000e0", state="PENDING", wall_h=1, queue_h=2)
    code, h = w.wait(["FA-ccin2p3-000000e0"])
    assert code == 5 and 4 <= h < 4.05
    # the worker reads it and waits on: the restart does not exit on "overdue" again; a blocked reason later does
    w.c.execute("UPDATE runs SET pend_reason='JobHeldAdmin|', pend_since=? WHERE id='FA-ccin2p3-000000e0'",
                (int(w.t + 3 * H),))
    w.c.commit()
    code, h2 = w.wait(["FA-ccin2p3-000000e0"])
    assert code == 5 and 7.5 <= h2 < 7.55, h2
    # running past its time, once
    w = world()
    monkeypatch.setattr(w.m, "_log_empty", lambda rid: False)
    w.add("FA-ccin2p3-000000e1", state="RUNNING", wall_h=1, seen=T0)
    w.at(3 * H, "FA-ccin2p3-000000e1", "COMPLETED")
    assert w.wait(["FA-ccin2p3-000000e1"])[0] == 5
    code, h = w.wait(["FA-ccin2p3-000000e1"])
    assert code == 0 and h >= 3, (code, h)
    # a site-down alert: once per run and alert; a new alert wakes it again
    w = world()
    w.add("FA-jeanzay-000000e2", site="jeanzay", state="RUNNING", wall_h=20, seen=T0)
    w.at(10 * H, "FA-jeanzay-000000e2", "COMPLETED")
    w.c.execute("INSERT INTO events (ts,project,kind,key,msg) VALUES (?,?,?,?,?)",
                (T0 - 60, "FA", "ALERT", "site-down:jeanzay", "jeanzay did not answer"))
    w.c.commit()
    assert w.wait(["FA-jeanzay-000000e2"])[0] == 6
    orig = w.sleep

    def sleep(s):
        orig(s)
        if w.t >= T0 + 2 * H and not getattr(w, "_again", False):
            w._again = True
            w.c.execute("INSERT INTO events (ts,project,kind,key,msg) VALUES (?,?,?,?,?)",
                        (int(w.t), "FA", "ALERT", "site-down:jeanzay", "jeanzay did not answer (again)"))
            w.c.commit()
    w.m._sleep = sleep
    code, h = w.wait(["FA-jeanzay-000000e2"])
    assert code == 6 and 2 <= h < 2.05, (code, h)
    # an idle sweep driver: once per driver_state mtime
    w = world()
    d = sweep_dir(w.tmp, {"0": {"rid": "r0", "status": "observed"}})
    os.utime(os.path.join(d, "driver_state.json"), (T0, T0))
    assert w.wait(sweep=[d])[0] == 5
    t_idle = w.t
    orig = w.sleep

    def sleep2(s):
        orig(s)
        if w.t >= t_idle + H and not getattr(w, "_moved", False):
            w._moved = True
            os.utime(os.path.join(d, "driver_state.json"), (w.t, w.t))
    w.m._sleep = sleep2
    code, h = w.wait(sweep=[d])
    assert code == 5 and (t_idle + 3 * H - T0) / H <= h < (t_idle + 3.05 * H - T0) / H, (code, h)


def test_w14_reason_source(world, monkeypatch):
    w = world()
    w.add("FA-ccin2p3-000000f0", state="PENDING", wall_h=2, queue_h=50, sched="9")
    sc = w.m.site_of("ccin2p3")
    monkeypatch.setattr(w.m, "run_ssh", lambda sc, cmd, timeout=60: (0, "Priority|(null)\n"))
    assert w.m._dead_chain(w.c, sc, "ccin2p3", "9", "FA-ccin2p3-000000f0") is None
    r1 = w.c.execute("SELECT pend_reason, pend_since FROM runs WHERE id='FA-ccin2p3-000000f0'").fetchone()
    assert r1[0] == "Priority|(null)" and r1[1]
    w.c.execute("UPDATE runs SET pend_since=5 WHERE id='FA-ccin2p3-000000f0'")
    w.m._dead_chain(w.c, sc, "ccin2p3", "9", "FA-ccin2p3-000000f0")
    assert w.c.execute("SELECT pend_since FROM runs WHERE id='FA-ccin2p3-000000f0'").fetchone()[0] == 5
    monkeypatch.setattr(w.m, "run_ssh", lambda sc, cmd, timeout=60: (0, "JobHeldAdmin|\n"))
    w.m._dead_chain(w.c, sc, "ccin2p3", "9", "FA-ccin2p3-000000f0")
    assert w.c.execute("SELECT pend_reason, pend_since > 5 FROM runs WHERE id='FA-ccin2p3-000000f0'").fetchone() == \
        ("JobHeldAdmin|", 1)
    # supervisor down: the wait reads the reason itself (squeue only, and only for its PENDING slurm runs)
    w = world(fresh=False)
    w.add("FA-ccin2p3-000000f1", state="PENDING", wall_h=2, queue_h=50, sched="9")
    cmds = []
    monkeypatch.setattr(w.m, "_sched_state", lambda sc, sid: "PENDING")
    monkeypatch.setattr(w.m, "run_ssh", lambda sc, cmd, timeout=60: (cmds.append(cmd) or (0, "JobHeldUser|\n")))
    code, h = w.wait(["FA-ccin2p3-000000f1"], every=300)
    assert code == 5 and 0.5 <= h < 0.6 and all(c.startswith("squeue -h -j 9 ") for c in cmds), (code, h, cmds)


def test_w15_planned_queue(world):
    w = world()
    m, f = w.m, os.path.join(w.m.HOME, "placement", "FA.json")
    os.makedirs(os.path.dirname(f), exist_ok=True)
    assert m.planned_queue("FA", "ccin2p3", 3600, now=T0) is None
    # the live file of 2026-12-18 19:33: a 10-job Jean Zay batch (finish_h 2.0, wait0 0) while slurm said 33.2 h
    json.dump({"project": "FA", "ts": T0 - 1800, "detail": {"jeanzay": {"finish_h": 2.0, "wait0_s": 0}},
               "rows": [{"site": "ccin2p3", "wait_now": 532560}, {"site": "jeanzay", "wait_now": 119460},
                        {"site": "jeanzay", "wait_now": 365040}, {"site": "lxplus", "wait_now": 1800}]}, open(f, "w"))
    assert m.planned_queue("FA", "jeanzay", 7200, now=T0) == 365040 + 7200      # never the 2 h finish_h
    assert m.planned_queue("FA", "ccin2p3", 3600, now=T0) == 532560 + 3600
    assert m.planned_queue("FA", "lxplus", 3600, now=T0) == 1800 + 3600
    assert m.planned_queue("FA", "nowhere", 3600, now=T0) is None
    assert m.planned_queue("FA", "ccin2p3", 3600, now=T0 + 2 * H) is None       # stale: older than 60 min
    assert m.planned_queue("likelihoods", "ccin2p3", 3600, now=T0) is None      # no file of that project


def test_w15_jean_zay_free_gpus_slurm_says_33h(world):
    # reviewer A1: with GPUs free the plan's wait0 is 0; the run's queue_s is the site's 33.2 h estimate + 2 h wall
    w = world()
    w.add("FA-jeanzay-00000010", site="jeanzay", state="PENDING", wall_h=2, queue_h=119460 / H + 2,
          reason="Priority|(null)")
    w.at(5 * H, "FA-jeanzay-00000010", "RUNNING")
    w.at(7 * H, "FA-jeanzay-00000010", "COMPLETED")
    code, h = w.wait(["FA-jeanzay-00000010"], every=300)
    assert code == 0 and h >= 7, (code, h)


def test_w16_no_estimate_backstops(world):
    w = world()
    w.add("FA-lxplus-00000020", site="lxplus", state="IDLE", wall_h=2)
    code, h = w.wait(["FA-lxplus-00000020"])
    assert code == 5 and 1 <= h < 1.05, (code, h)               # condor IDLE, no reason to read: 1 h
    w = world()
    w.add("FA-ccin2p3-00000021", state="PENDING", wall_h=2)
    code, h = w.wait(["FA-ccin2p3-00000021"], every=600)
    assert code == 5 and 72 <= h < 72.2, (code, h)               # slurm: 72 h


def test_w12_feeder_reasons_are_ordinary(world):
    m = world().m
    src = open(os.path.expanduser("~/.local/bin/site")).read()
    feeder = re.search(r"\$0 !~ /([A-Za-z|]+)/", src).group(1).split("|")
    assert feeder == ["Priority", "Resources", "Dependency", "Reserv", "Maint"], feeder
    for word in feeder:
        assert m._pend_blocked(word + "ation|" if word == "Reserv" else word + "|", lambda j: "") is None, word


def test_w11_one_read_then_silence(world):
    # reviewer B3: a blocked line read once, then the site stops answering: no exit on stale data
    w = world()
    w.reads = False
    w.add("FA-ccin2p3-00000030", state="PENDING", wall_h=2, queue_h=10, reason="JobHeldAdmin|", since=0)
    w.at(3 * H, "FA-ccin2p3-00000030", "RUNNING")
    w.at(4 * H, "FA-ccin2p3-00000030", "COMPLETED")
    code, h = w.wait(["FA-ccin2p3-00000030"], every=300)
    assert code == 0 and h >= 4, (code, h)


def test_w13_expiry_orphan_and_failures(world):
    # reviewer B1: a told key may fire again after 24 h (an orphan wait got it, its worker died)
    w = world()
    w.reads = True
    w.add("FA-ccin2p3-00000040", state="PENDING", wall_h=2, queue_h=200, reason="JobHeldAdmin|", since=0)
    assert w.wait(["FA-ccin2p3-00000040"])[0] == 5                    # the orphan's wait
    t1 = w.t
    code, h = w.wait(["FA-ccin2p3-00000040"], every=600)              # the fresh worker's wait
    assert code == 5 and (t1 - T0) / H + 24 <= h < (t1 - T0) / H + 24.2, (code, h)
    # reviewer B2: after exit 4 a restart on the same runs does not exit 4 again at once; it ends with 0
    w = world()
    rs = ids(8)
    for i, r in enumerate(rs):
        w.add(r, state="RUNNING", seen=T0, wall_h=10)
        w.at(600 * (i + 1), r, "COMPLETED" if i in (0, 2, 4) else "FAILED")
    code, h = w.wait(rs)
    assert code == 4, code
    code, h = w.wait(rs)
    assert code == 0 and h >= 8 * 600 / H, (code, h)
    # exit 3, the same
    w = world()
    rs = ids(5)
    for i, r in enumerate(rs):
        w.add(r, state="RUNNING", seen=T0, wall_h=10)
        w.at(600 * (i + 1), r, "FAILED" if i < 3 else "COMPLETED")
    assert w.wait(rs)[0] == 3
    code, h = w.wait(rs)
    assert code == 0 and h >= 3000 / H, (code, h)
    # reviewer B5: told rows past 24 h are pruned when a wait records its own; an ended run's (the failures key) stays
    w = world()
    w.add("FA-ccin2p3-00000041", state="COMPLETED")
    w.add("FA-ccin2p3-00000042", state="PENDING", wall_h=1, queue_h=1)
    w.c.executemany("INSERT INTO wait_told VALUES (?,?,?)", [("FA-ccin2p3-00000041", "failures", T0),
                                                            ("FA-ccin2p3-00000042", "old", T0 - 30 * H)])
    w.c.commit()
    assert w.wait(["FA-ccin2p3-00000042"])[0] == 5
    assert sorted(w.c.execute("SELECT run, key FROM wait_told").fetchall()) == [
        ("FA-ccin2p3-00000041", "failures"), ("FA-ccin2p3-00000042", "overdue")]


def test_w13_failures_then_stuck_then_restart(world):
    # claudemd-keeper: exit 4, then exit 5 on another run, then a restart: no exit 4 again within 24 h
    w = world()
    rs = ids(8)
    for i, r in enumerate(rs[:7]):
        w.add(r, state="RUNNING", seen=T0, wall_h=10)
        w.at(600 * (i + 1), r, "COMPLETED" if i in (0, 2, 4) else "FAILED")
    w.add(rs[7], state="PENDING", wall_h=1, queue_h=1)
    assert w.wait(rs)[0] == 4
    code, h = w.wait(rs)
    assert code == 5 and "pending" in w.c.execute("SELECT key FROM wait_told WHERE key='overdue'").fetchone()[0] \
        .replace("overdue", "pending"), (code, h)
    w.at(int(w.t - T0) + 600, rs[7], "COMPLETED")
    code, h = w.wait(rs)
    assert code == 0, (code, h)
    # --fresh: a fresh worker's first wait is given what the dead one's waits were
    w2 = world()
    w2.add("FA-ccin2p3-00000060", state="PENDING", wall_h=1, queue_h=1)
    assert w2.wait(["FA-ccin2p3-00000060"])[0] == 5
    with pytest.raises(SystemExit) as e:
        w2.m.cmd_wait(argparse.Namespace(runs=["FA-ccin2p3-00000060"], sweep=[], every=60, fresh=True))
    assert e.value.code == 5 and w2.t - T0 < 4.1 * H


def test_w14_ssh_error_is_no_reason(world, monkeypatch):
    w = world()
    w.add("FA-ccin2p3-00000050", state="PENDING", wall_h=2, queue_h=50, sched="9")
    monkeypatch.setattr(w.m, "run_ssh", lambda sc, cmd, timeout=60: (255, "client_loop: send disconnect: Broken pipe"))
    w.m._dead_chain(w.c, w.m.site_of("ccin2p3"), "ccin2p3", "9", "FA-ccin2p3-00000050")
    assert w.c.execute("SELECT pend_reason FROM runs WHERE id='FA-ccin2p3-00000050'").fetchone()[0] is None


def _queued_sweep(w, with_log=True, pid=None):
    """2026-12-20 fgft_full: driver_state.json written once, two trials queue/run for 3 h, the driver ends at 3.5 h."""
    d = sweep_dir(w.tmp, {"0": {"rid": "FA-ccin2p3-000000a0", "status": "submitted"},
                          "1": {"rid": "FA-ccin2p3-000000a1", "status": "submitted"}})
    os.utime(os.path.join(d, "driver_state.json"), (T0, T0))
    log = os.path.join(w.tmp, "driver.log")
    open(log, "w").write("x")
    os.utime(log, (T0, T0))
    if with_log:
        open(os.path.join(d, "detach.log"), "w").write(log + ("\n%d\n" % pid if pid else ""))
    w.add("FA-ccin2p3-000000a0", state="RUNNING", wall_h=40, seen=T0)
    w.add("FA-ccin2p3-000000a1", state="PENDING", wall_h=40, queue_h=57)
    w.at(3 * H, "FA-ccin2p3-000000a0", "COMPLETED")
    w.at(3 * H, "FA-ccin2p3-000000a1", "COMPLETED")
    orig = w.sleep

    def sleep(s):
        orig(s)
        if w.t >= T0 + 3.5 * H and not os.path.exists(os.path.join(d, "detach.done")):
            json.dump({"rc": 0, "log": log}, open(os.path.join(d, "detach.done"), "w"))
    w.m._sleep = sleep
    return d


def _live_wrapper(w):
    """A live process whose argv carries the driver log path, as the detach wrapper's does."""
    import subprocess, sys
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", os.path.join(w.tmp, "driver.log")])


def test_w7b_quiet_live_driver_is_not_stuck(world):
    # drive.py logs only on events: nothing moves for 3.5 h, but the wrapper is alive (or, no pid known, trials fly)
    for with_log in (True, False):
        w = world()
        pr = _live_wrapper(w) if with_log else None
        try:
            d = _queued_sweep(w, with_log=with_log, pid=pr.pid if pr else None)
            code, h = w.wait(sweep=[d])
        finally:
            pr and pr.kill()
        assert code == 0 and h >= 3.5, (with_log, code, h)


def test_w7c_nothing_moving_anywhere_is_stuck(world):
    w = world()
    d = _queued_sweep(w)       # no pid known; log, driver_state and trial states all still
    w.timeline = []
    code, h = w.wait(sweep=[d])
    assert code == 5 and 2 <= h < 2.05, (code, h)


def test_w7d_driver_end_from_its_log_done(world):
    """2026-12-21 fgft_full: the sweep dirs had no detach.done; the driver's <log>.done (rc 0) was its end."""
    w = world()
    d = _queued_sweep(w)
    w.timeline = []
    log = os.path.join(w.tmp, "driver.log")
    json.dump({"rc": 0, "log": log}, open(log + ".done", "w"))
    assert w.wait(sweep=[d])[0] == 0
    # an earlier driver's detach.done (another log) and no <log>.done yet: no end reported
    w = world()
    d = _queued_sweep(w)
    w.timeline = []
    json.dump({"rc": 0, "log": "/other/x.log"}, open(os.path.join(d, "detach.done"), "w"))
    assert w.wait(sweep=[d])[0] == 5


def test_w7e_driver_pid_dead_without_done_file(world):
    import subprocess
    pr = subprocess.Popen(["true"]); pr.wait()      # a pid that is gone
    w = world()
    d = _queued_sweep(w, pid=pr.pid)
    w.timeline = []
    code, h = w.wait(sweep=[d])
    assert code == 7 and h < 0.1, (code, h)


def test_w7f_second_quiet_stretch_is_told_again(world):
    """The idle told key follows what last moved: a trial transition (driver_state.json untouched) then quiet again
    gives a second stuck exit, not the first one's suppression."""
    w = world()
    d = _queued_sweep(w)        # no pid known
    w.timeline = []
    code, h = w.wait(sweep=[d])
    assert code == 5 and 2 <= h < 2.05, (code, h)
    # the trial was seen running 0.5 h in: last moves, driver_state.json does not
    w.c.execute("UPDATE runs SET running_seen=? WHERE id='FA-ccin2p3-000000a0'", (int(T0 + 1800),))
    w.c.commit()
    code, h = w.wait(sweep=[d])
    assert code == 5 and 2.5 <= h < 2.55, (code, h)


def test_w7e_live_pid_of_another_process_is_dead(world):
    w = world()
    d = _queued_sweep(w, pid=os.getpid())       # alive, but its argv does not carry the driver log (a reused pid)
    w.timeline = []
    code, h = w.wait(sweep=[d])
    assert code == 7 and h < 0.1, (code, h)


def test_w7g_done_written_between_the_reads_is_an_end(world, monkeypatch):
    w = world()
    d = _queued_sweep(w, pid=os.getpid())
    w.timeline = []
    log = os.path.join(w.tmp, "driver.log")

    def gone(pid, lp):      # the wrapper writes <log>.done and exits just after the first read
        json.dump({"rc": 0, "log": log}, open(log + ".done", "w"))
        return False
    monkeypatch.setattr(w.m, "_driver_alive", gone)
    code, h = w.wait(sweep=[d])
    assert code == 0 and h < 0.1, (code, h)


def test_w17_stuck_verdict_confirmed_by_the_scheduler(world):
    """2026-12-21 (kit_benchmark): finished runs were reported "past their requested time" because the registry,
    read while the supervisor's heartbeat is fresh, still said RUNNING. The scheduler is asked first."""
    w = world()
    w.add("FA-ccin2p3-aaaaaaa1", state="RUNNING", wall_h=1, seen=T0)
    w.m._sched_state = lambda sc, sid: "COMPLETED"          # the job ended; the supervisor has not polled yet
    code, h = w.wait(["FA-ccin2p3-aaaaaaa1"])
    assert code == 0 and h < 1.1, (code, h)
    assert w.c.execute("SELECT state FROM runs").fetchone()[0] == "COMPLETED"
    w = world()                                             # still running: the verdict stands
    w.add("FA-ccin2p3-aaaaaaa2", state="RUNNING", wall_h=1, seen=T0)
    w.m._sched_state = lambda sc, sid: "RUNNING"
    code, h = w.wait(["FA-ccin2p3-aaaaaaa2"])
    assert code == 5 and 1 <= h < 1.1, (code, h)


def test_w18_cpu_job_pending_is_not_stuck_for_free_gpus_elsewhere(world, monkeypatch):
    """2026-12-21: a CPU job (`site run --job`, reading CC's run directories) was flagged because lxplus had free GPUs."""
    for job, want in (("ccj_abc123", 0), ("scripts/x.sh", 5)):
        w = world()
        monkeypatch.setattr(w.m, "rank_sites", lambda *a, **k: ([{"site": "lxplus", "state": "UP", "wait_now": 0,
                                                                  "slots_now": 4}], None))
        monkeypatch.setattr(w.m, "not_allotted_reason", lambda r: None)
        w.add("FA-ccin2p3-bbbbbbb1", state="PENDING", wall_h=1)
        w.c.execute("UPDATE runs SET job=?", (job,)); w.c.commit()
        w.at(8 * H, "FA-ccin2p3-bbbbbbb1", "COMPLETED")
        code, h = w.wait(["FA-ccin2p3-bbbbbbb1"], every=300)
        assert code == want, (job, code, h)


def test_w19_unknown_or_silent_scheduler_confirms_nothing(world, capsys):
    """review 2026-12-23 item 4: `sacct` with no record (UNKNOWN) must not turn a RUNNING row into a pending one and
    drop the overtime verdict; the verdict stands, said to be unconfirmed, and the registry is as it was."""
    w = world()
    w.add("FA-ccin2p3-ccccccc1", state="RUNNING", wall_h=1, seen=T0)
    w.m._sched_state = lambda sc, sid: "UNKNOWN"
    code, h = w.wait(["FA-ccin2p3-ccccccc1"])
    assert code == 5 and 1 <= h < 1.1, (code, h)
    assert w.c.execute("SELECT state FROM runs").fetchone()[0] == "RUNNING"
    assert "not confirmed" in capsys.readouterr().out
    w = world()

    def down(sc, sid):
        raise RuntimeError("no answer")
    w.add("FA-ccin2p3-ccccccc2", state="RUNNING", wall_h=1, seen=T0)
    w.m._sched_state = down
    code, h = w.wait(["FA-ccin2p3-ccccccc2"])
    assert code == 5 and "not confirmed" in capsys.readouterr().out


def test_w20_confirming_poll_keeps_a_cancelled_pending_job_cancelled(world):
    """review item 5: a pending job cancelled outside `site` reads COMPLETED on Jean Zay (no start time): CANCELLED
    as in the supervisor's pass; and a CANCELLED written by `site cancel` during the poll is not overwritten."""
    w = world()
    w.add("FA-ccin2p3-ddddddd1", state="PENDING", wall_h=1, queue_h=1)
    w.m._sched_state = lambda sc, sid: "COMPLETED"
    w.m._never_started = lambda sc, sid: True
    code, h = w.wait(["FA-ccin2p3-ddddddd1"])
    assert w.c.execute("SELECT state FROM runs").fetchone()[0] == "CANCELLED", (code, h)
    w = world()
    w.add("FA-ccin2p3-ddddddd2", state="RUNNING", wall_h=1, seen=T0)

    def raced(sc, sid):
        w.c.execute("UPDATE runs SET state='CANCELLED' WHERE sched_id=?", (sid,)); w.c.commit()
        return "COMPLETED"
    w.m._sched_state = raced
    code, h = w.wait(["FA-ccin2p3-ddddddd2"])
    assert w.c.execute("SELECT state FROM runs").fetchone()[0] == "CANCELLED"
    assert code == 0 and h < 1.1, (code, h)       # re-judged from the registry: ended, not "past its requested time"
    assert not w.c.execute("SELECT * FROM wait_told").fetchall()


def test_w21_row_completed_by_the_supervisor_during_the_poll_is_rejudged(world):
    """re-check A: the supervisor writes COMPLETED between the wait's read and its guarded UPDATE: the wait reads the
    row again and exits 0, never 5 on the old RUNNING."""
    w = world()
    w.add("FA-ccin2p3-eeeeeee1", state="RUNNING", wall_h=1, seen=T0)

    def raced(sc, sid):
        w.c.execute("UPDATE runs SET state='COMPLETED', finished=? WHERE sched_id=?", (int(w.t), sid)); w.c.commit()
        return "RUNNING"
    w.m._sched_state = raced
    code, h = w.wait(["FA-ccin2p3-eeeeeee1"])
    assert code == 0 and h < 1.1, (code, h)
