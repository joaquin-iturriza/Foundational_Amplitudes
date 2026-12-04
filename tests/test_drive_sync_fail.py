"""drive.py stops with an error when its start-up sync fails, before any submission."""
import sys, os, types, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sweep import drive


def test_failed_sync_exits_before_submit(monkeypatch):
    calls = []

    def fake_site(*a, **k):
        calls.append(a[0])
        if a[0] == "sync":
            raise RuntimeError("site sync failed (1): untracked files")
        return ""

    sw = types.SimpleNamespace(name="t", n_trials=1, n_startup=1, sampler=types.SimpleNamespace(surrogate="s", objective_scale=1),
                               waves=None)
    monkeypatch.setattr(drive, "site", fake_site)
    monkeypatch.setattr(drive, "Sweep", lambda c, a: sw)
    monkeypatch.setattr(sys, "argv", ["drive.py", "--config", "x.yaml", "--item", "i", "--sites", "ccin2p3", "--disk-gb", "0.1"])
    with pytest.raises(SystemExit) as e:
        drive.main()
    assert "sync of ccin2p3 failed" in str(e.value)
    assert calls == ["sync"]


def _setup(monkeypatch, calls, porcelain):
    sw = types.SimpleNamespace(name="t", n_trials=1, n_startup=1, sampler=types.SimpleNamespace(surrogate="s", objective_scale=1),
                               waves=None)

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
