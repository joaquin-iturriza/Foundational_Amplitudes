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
  W5  stuck: running past its requested time; running 15 min with an empty log; pending over 2x its wall time
  W6  a site alert naming the batch's site (opened during the wait) exits 6; one about another site does not
  W7  --sweep: a driver with no change for 2 h exits 5; its done-file rc=0 exits 0, rc=1 exits 7; three new failed trials
      exit 4; failures already there when the wait began do not count
  W8  on exit the wait prints the "his words" field of its runs' item's STUDIES.md section (design H10 item 17);
      an item with no section prints none; a --sweep with no run in flight prints the words of the active or held
      item whose globs name the sweep (finding 7, H review), never of a `*` item

Run:  .venv-cpu/bin/python -m pytest tests/test_site_wait_exits.py
"""
import _tmpdir  # noqa: F401
import argparse, json, os, sys, tempfile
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
        m._now = lambda: self.t
        m._sleep = self.sleep
        m._log_empty = lambda rid: False            # a test replaces it; nothing here reaches a site
        m.run_ssh = m.rank_sites = self.no_site
        self.c = m.ldb()
        self.beat()

    @staticmethod
    def no_site(*a, **k):
        raise AssertionError("a test reached for a site")

    def beat(self):
        with open(self.m.heartbeat_file("FA"), "w") as f:
            f.write(str(int(self.t if self.fresh else T0 - 10 * H)))

    def add(self, rid, site="ccin2p3", state="PENDING", wall_h=2.0, sub=0, seen=None):
        self.c.execute("INSERT INTO runs (id,project,site,state,submitted,wall_s,running_seen,sched_id) "
                       "VALUES (?,?,?,?,?,?,?,?)", (rid, "FA", site, state, int(T0 + sub),
                                                    int(wall_h * H) if wall_h else None, seen, "1"))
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
    w.add("FA-ccin2p3-cccccccc", state="PENDING", wall_h=1)
    code, h = w.wait(["FA-ccin2p3-cccccccc"])
    assert code == 5 and 2 <= h < 2.05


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
