"""drive.py start-up sync: a failed site is left out; with none synced the driver waits for one, submitting nothing."""
import sys, os, types, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sweep import drive


def test_no_site_synced_waits_and_rejoins(monkeypatch):
    """replays detach s4bft_drive14_nojz3 (2026-12-15): every site's start-up sync failed (CC locked, lxplus refusing)
    and the 14 drivers exited; now the driver keeps running, places nothing while no site is synced (an empty site
    list would mean "any site"), and the left-out site rejoins at the next retry"""
    state = {"ok": False, "now": 0.0}
    calls, seen = [], []

    def fake_site(*a, **k):
        calls.append(a[0])
        if a[0] == "sync":
            if not state["ok"]:
                raise RuntimeError("site sync failed (2): cd: Not a directory")
            return ""
        raise AssertionError("nothing but sync before a site is synced: %r" % (a,))

    def collect(a_):
        seen.append(list(a_.sites))
        if len(seen) == 2:
            raise SystemExit("done")
        state["ok"], state["now"] = True, drive.NOSITE_RETRY_S + 1.0   # the site is back, the retry is due
    sw = _sw(collect)
    sw.may_issue = lambda p: (_ for _ in ()).throw(AssertionError("asked to issue with no site"))
    monkeypatch.setattr(drive, "site", fake_site)
    monkeypatch.setattr(drive, "Sweep", lambda c, a: sw)
    monkeypatch.setattr(drive.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=""))
    monkeypatch.setattr(drive.time, "time", lambda: state["now"])
    monkeypatch.setattr(drive.time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["drive.py", "--config", "x.yaml", "--item", "i", "--sites", "ccin2p3", "--disk-gb", "0.1"])
    with pytest.raises(SystemExit) as e:
        drive.main()
    assert str(e.value) == "done" and seen == [[], ["ccin2p3"]]


def _setup(monkeypatch, calls, porcelain):
    sw = types.SimpleNamespace(name="t", n_trials=1, n_startup=1, sampler=types.SimpleNamespace(surrogate="s", objective_scale=1),
                               waves=None, collect=lambda a: (_ for _ in ()).throw(SystemExit("past sync")))

    def fake_site(*a, **k):
        calls.append(a)
        raise RuntimeError("stop after sync")
    monkeypatch.setattr(drive, "site", fake_site)
    monkeypatch.setattr(drive, "Sweep", lambda c, a: sw)
    monkeypatch.setattr(drive.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=porcelain))
    monkeypatch.setattr(sys, "argv", ["drive.py", "--config", "x.yaml", "--item", "i", "--sites", "ccin2p3", "--disk-gb", "0.1"])


def test_own_config_uncommitted_refused(monkeypatch):
    calls = []
    _setup(monkeypatch, calls, "?? x.yaml\n")
    with pytest.raises(SystemExit) as e:
        drive.main()
    assert "commit the configs" in str(e.value) and calls == []


def test_foreign_dirty_files_do_not_stop_the_sync(monkeypatch):
    calls = []
    _setup(monkeypatch, calls, "")
    with pytest.raises(SystemExit):
        drive.main()
    assert calls == [("sync", "ccin2p3", drive.PROJECT, "--allow-dirty")]


def test_site_down_at_sync_is_left_out(monkeypatch):
    """a site whose sync times out (Jean Zay down) is dropped from placement, the others go on"""
    calls = []

    def fake_site(*a, **k):
        calls.append(a)
        if a[0] == "sync" and a[1] == "jeanzay":
            raise drive.subprocess.TimeoutExpired("site sync jeanzay", 660)
        if a[0] == "sync":
            return ""
        raise RuntimeError("stop after sync")
    sw = types.SimpleNamespace(name="t", n_trials=1, n_startup=1, sampler=types.SimpleNamespace(surrogate="s", objective_scale=1),
                               waves=None, collect=lambda a: (_ for _ in ()).throw(SystemExit("past sync")))
    monkeypatch.setattr(drive, "site", fake_site)
    monkeypatch.setattr(drive, "Sweep", lambda c, a: sw)
    monkeypatch.setattr(drive.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=""))
    monkeypatch.setattr(sys, "argv", ["drive.py", "--config", "x.yaml", "--item", "i", "--allow-jeanzay", "--disk-gb", "0.1"])
    monkeypatch.setattr(drive.time, "sleep", lambda s: None)
    with pytest.raises(SystemExit) as e:
        drive.main()
    assert str(e.value) == "past sync"
    # a timeout is transient: tried four times (3 retries), then the site is left out
    assert [c[1] for c in calls if c[0] == "sync"] == ["ccin2p3"] + ["jeanzay"] * 4 + ["lxplus"]


class _NS(types.SimpleNamespace):
    __hash__ = object.__hash__


def _sw(collect):
    return _NS(name="t", n_trials=1, n_startup=1, sampler=types.SimpleNamespace(surrogate="s", objective_scale=1),
                                 waves=None, collect=collect, trials=lambda *a: [], done=lambda: False, may_issue=lambda p: 0,
               in_flight=lambda: [])


def test_hung_up_then_success_rejoins_at_startup(monkeypatch):
    tries, waits = [], []

    def fake_site(*a, **k):
        if a[0] == "sync":
            tries.append(a[1])
            if len(tries) == 1:
                raise RuntimeError("fatal: the remote end hung up unexpectedly")
            return ""
        raise RuntimeError("stop")
    seen = {}
    monkeypatch.setattr(drive, "site", fake_site)
    monkeypatch.setattr(drive, "Sweep", lambda c, a: _sw(lambda a_: (seen.update(sites=list(a_.sites)), (_ for _ in ()).throw(SystemExit("past sync")))))
    monkeypatch.setattr(drive.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=""))
    monkeypatch.setattr(drive.time, "sleep", waits.append)
    monkeypatch.setattr(sys, "argv", ["drive.py", "--config", "x.yaml", "--item", "i", "--sites", "jeanzay", "--allow-jeanzay", "--disk-gb", "0.1"])
    with pytest.raises(SystemExit) as e:
        drive.main()
    assert str(e.value) == "past sync" and seen["sites"] == ["jeanzay"] and waits == [30] and tries == ["jeanzay"] * 2


def test_left_out_site_rejoins_after_trunk_moves(monkeypatch):
    state = {"lx_ok": False, "now": 0.0, "heads": iter(["a" * 40] + ["b" * 40] * 10)}
    synced = []

    def fake_site(*a, **k):
        if a[0] == "sync":
            if a[1] == "lxplus" and not state["lx_ok"]:
                raise RuntimeError("refused: diverged")       # not transient: left out at once
            synced.append(a[1])
            return ""
        raise RuntimeError("stop")
    seen = []

    def collect(a_):
        seen.append(list(a_.sites))
        if len(seen) == 2:
            raise SystemExit("done")
        state["lx_ok"], state["now"] = True, 2000.0            # lxplus is back, trunk moved, 30 min passed
    monkeypatch.setattr(drive, "site", fake_site)
    monkeypatch.setattr(drive, "Sweep", lambda c, a: _sw(collect))
    monkeypatch.setattr(drive.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=next(state["heads"]) if "rev-parse" in a[0] else ""))
    monkeypatch.setattr(drive.time, "time", lambda: state["now"])
    monkeypatch.setattr(drive.time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["drive.py", "--config", "x.yaml", "--item", "i", "--sites", "ccin2p3", "lxplus", "--disk-gb", "0.1"])
    with pytest.raises(SystemExit):
        drive.main()
    assert seen[0] == ["ccin2p3"] and seen[1] == ["ccin2p3", "lxplus"]
