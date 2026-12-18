#!/usr/bin/env python3
"""The supervisor's RUN_DONE events and the quiet waiter (plan entry agent_redesign, 2026-10-31), on a scratch registry
and event table; the code under test is ~/.local/bin/site_runends.py and its glue in ~/.local/bin/site.

  R1  a 32-job batch recorded on an entry, one step waiting on all of it (plan wait), ends clean in one pass: one
      RUN_DONE event naming the owner to resume, and the same pass again adds none
  R2  the same batch while the entry's owner is working: no event
  W1  an open RUN_DONE of an entry whose owner is working: the waiter does not return
  W2  the owner stops: the waiter returns with that event
  W3  an ALERT returns at once, whoever owns the entry

Run:  python3 tests/test_run_done_waiter.py
"""
import _tmpdir  # noqa: F401  (temp files under one dir removed at exit)
import importlib.machinery
import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
import types

BIN = os.path.expanduser("~/.local/bin")
sys.path.insert(0, BIN)


def load_site(tmp, work_events=None):
    """the site tool on a scratch registry; work_events=True: every project opens its work events (the default of
    projects.toml `work_events`), for the tests of that machinery since FA's is off (design H1)"""
    loader = importlib.machinery.SourceFileLoader("site_tool", os.path.join(BIN, "site"))
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader("site_tool", loader))
    sys.modules["site_tool"] = m
    loader.exec_module(m)
    m.HOME, m.DB = tmp, os.path.join(tmp, "runs.db")
    if work_events is not None:
        m.work_events_on = lambda p: work_events
    return m


def world(owner_state):
    runs = ["FA-ccin2p3-%08x" % i for i in range(32)]
    owners = {"catalog_coverage": {"entry": "catalog_coverage", "status": "running", "owner": "a0000000000000001",
                                   "owner_state": owner_state, "runs": runs + ["FA-ccin2p3-ffffffff"],
                                   "waits": [{"step": "1", "runs": runs}]},
              "agent_redesign": {"entry": "agent_redesign", "status": "running", "owner": None, "owner_state": None,
                                 "runs": []}}
    return runs, owners


def test_run_done_one_event_per_entry():
    with tempfile.TemporaryDirectory() as tmp:
        m = load_site(tmp, work_events=True)
        rx = m._rx()
        c = m.ldb()
        runs, owners = world("stopped")
        for r in runs:
            c.execute("INSERT INTO runs (id, project, state) VALUES (?,?,?)", (r, "FA", "COMPLETED"))
        n = rx.run_done_events(m, c, "FA", runs, owners, log=lambda *a: None)
        rows = c.execute("SELECT item, kind, msg FROM events WHERE acked IS NULL").fetchall()
        assert n == 1 and len(rows) == 1, rows
        assert rows[0][:2] == ("catalog_coverage", "RUN_DONE") and "32 run(s)" in rows[0][2] \
            and "RESUME a0000000000000001" in rows[0][2], rows
        assert rx.run_done_events(m, c, "FA", runs, owners, log=lambda *a: None) == 0      # same pass again
        print("R1 ok:", rows[0][2][:120])
        runs, owners = world("working")
        c.execute("DELETE FROM events")
        assert rx.run_done_events(m, c, "FA", runs, owners, log=lambda *a: None) == 0
        assert c.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0
        print("R2 ok: owner working, no event")


_POLL = os.environ.get("SITE_WAIT_POLL_S")


def teardown_module(module=None):
    """Restore SITE_WAIT_POLL_S, which the waiter tests set to 1."""
    if _POLL is None:
        os.environ.pop("SITE_WAIT_POLL_S", None)
    else:
        os.environ["SITE_WAIT_POLL_S"] = _POLL


def run_waiter(m, out, debounce=0):
    # debounce 0: these cases test the quiet rule; the 10-minute batch (D324, default 600 s) is test_batch_window's
    a = types.SimpleNamespace(wait=True, project="FA", new_only=False, all=False, limit=20, debounce=debounce)
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        m.cmd_events(a)
    out.append(buf.getvalue())


def test_quiet_waiter():
    os.environ["SITE_WAIT_POLL_S"] = "1"   # restored by the module fixture below
    with tempfile.TemporaryDirectory() as tmp:
        m = load_site(tmp, work_events=True)
        rx = m._rx()
        state = {"owners": world("working")[1]}
        rx.read_owners = lambda mm, pr, rules=None: state["owners"]
        c = m.ldb()
        m.add_event(c, "FA", "catalog_coverage", "RUN_DONE", "runs:x", "32 run(s) recorded on catalog_coverage finished")
        c.close()
        out = []
        t = threading.Thread(target=run_waiter, args=(m, out), daemon=True)
        t.start()
        t.join(4)
        assert t.is_alive() and not out, out
        print("W1 ok: owner working, the waiter stays armed")
        state["owners"] = world("stopped")[1]
        t.join(5)
        assert not t.is_alive() and "RUN_DONE" in out[0], out
        print("W2 ok: owner stopped, the waiter returns:", out[0].strip()[:100])
    with tempfile.TemporaryDirectory() as tmp:
        m = load_site(tmp, work_events=True)
        rx = m._rx()
        rx.read_owners = lambda mm, pr, rules=None: world("working")[1]
        c = m.ldb()
        m.add_event(c, "FA", "catalog_coverage", "ALERT", "a", "a batch past 2x its target")
        c.close()
        out = []
        t = threading.Thread(target=run_waiter, args=(m, out), daemon=True)
        t.start()
        t.join(4)
        assert not t.is_alive() and "ALERT" in out[0], out
        print("W3 ok: an ALERT returns whoever owns the entry")



def test_batch_window():
    """D324: a routine event (RUN_DONE, HANDBACK) is held for the debounce window, then returned with what came in."""
    os.environ["SITE_WAIT_POLL_S"] = "1"
    with tempfile.TemporaryDirectory() as tmp:
        m = load_site(tmp, work_events=True)
        m._rx().read_owners = lambda mm, pr, rules=None: world("stopped")[1]
        c = m.ldb()
        m.add_event(c, "FA", "catalog_coverage", "RUN_DONE", "runs:y", "3 run(s) recorded on catalog_coverage finished")
        c.close()
        out = []
        t = threading.Thread(target=run_waiter, args=(m, out, 4), daemon=True)
        t.start()
        t.join(2)
        assert t.is_alive() and not out, out
        t.join(8)
        assert not t.is_alive() and "RUN_DONE" in out[0], out


def test_batch_holds_non_urgent():
    """2026-11-12: a HANDBACK is held for the whole window even when a non-urgent event (STALLED) arrives in it; a RUN
    (urgent: GAP, ALERT; 2026-11-19 RUN and OVERRUN are held too) ends the window at once."""
    os.environ["SITE_WAIT_POLL_S"] = "1"
    for late, held in (("STALLED", True), ("RUN", True), ("OVERRUN", True), ("ALERT", False)):
        with tempfile.TemporaryDirectory() as tmp:
            m = load_site(tmp, work_events=True)
            m._rx().read_owners = lambda mm, pr, rules=None: world("stopped")[1]
            c = m.ldb()
            m.add_event(c, "FA", None, "HANDBACK", "hb:1", "hand-back of a0 | report: /nonexistent")
            c.close()
            out = []
            t = threading.Thread(target=run_waiter, args=(m, out, 6), daemon=True)
            t.start()
            t.join(1.5)
            c = m.ldb()
            m.add_event(c, "FA", "catalog_coverage", late, "late:1", "a %s event" % late)
            c.close()
            t.join(2.5)
            assert t.is_alive() == held, (late, out)
            t.join(8)
            assert not t.is_alive() and "HANDBACK" in out[0] and late in out[0], out
            print("B ok: %s mid-window %s" % (late, "held to the window's end" if held else "ends it at once"))


def test_empty_window_keeps_waiting():
    """2026-11-12 00:21 UTC: every event of a window acked before it ended made the waiter return 'no open events' and
    wake the main session for nothing; it now keeps waiting."""
    os.environ["SITE_WAIT_POLL_S"] = "1"
    with tempfile.TemporaryDirectory() as tmp:
        m = load_site(tmp, work_events=True)
        m._rx().read_owners = lambda mm, pr, rules=None: world("stopped")[1]
        c = m.ldb()
        m.add_event(c, "FA", "catalog_coverage", "RUN_DONE", "runs:z", "3 run(s) finished")
        c.close()
        out = []
        t = threading.Thread(target=run_waiter, args=(m, out, 3), daemon=True)
        t.start()
        t.join(1.2)
        c = m.ldb()
        c.execute("UPDATE events SET acked=? WHERE key='runs:z'", (int(time.time()),))
        c.commit()
        c.close()
        t.join(5)
        assert t.is_alive() and not out, out
        c = m.ldb()
        m.add_event(c, "FA", None, "ALERT", "a:1", "an alert")
        c.close()
        t.join(4)
        assert not t.is_alive() and "ALERT" in out[0] and "no open events" not in out[0], out
        print("E ok: an emptied window keeps waiting, returns on the next event")


def test_supervisor_reloads():
    """2026-11-12: the supervise loop re-executes itself when ~/.local/bin/site (or site_runends.py) changes."""
    with tempfile.TemporaryDirectory() as tmp:
        m = load_site(tmp, work_events=True)
        fake = os.path.join(tmp, "site")
        open(fake, "w").close()
        m.__file__ = fake
        passes = []

        def one(*a, **k):
            passes.append(1)
            os.utime(fake, (time.time() + 10, time.time() + 10))
            return 0
        m.supervise_pass = one
        m.time = types.SimpleNamespace(**{k: getattr(time, k) for k in ("strftime", "time")}, sleep=lambda s: None)

        class Exec(Exception):
            pass

        def ex(*a):
            raise Exec(a)
        m.os = types.SimpleNamespace(**{k: getattr(os, k) for k in dir(os) if not k.startswith("__")})
        m.os.execv = ex
        a = types.SimpleNamespace(launches_only=False, quick=False, project="FA", once=False, interval=0)
        try:
            m.cmd_supervise(a)
            raise AssertionError("no reload")
        except Exec as e:
            assert passes == [1] and e.args[0][1][1] == fake, (passes, e.args)
        print("S ok: one pass, then re-exec of", os.path.basename(fake))


if __name__ == "__main__":
    test_run_done_one_event_per_entry()
    test_quiet_waiter()
    test_batch_window()
    test_batch_holds_non_urgent()
    test_empty_window_keeps_waiting()
    test_supervisor_reloads()
    teardown_module()
