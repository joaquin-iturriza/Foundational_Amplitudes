"""A long supervisor pass (thousands of run ends) keeps the heartbeat fresh: the stop check read a live supervisor as dead."""
import importlib.machinery, importlib.util, os, sys, tempfile, time

BIN = os.path.expanduser("~/.local/bin")


def test_heartbeat_written_during_pass():
    loader = importlib.machinery.SourceFileLoader("site_tool_hb", os.path.join(BIN, "site"))
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader("site_tool_hb", loader))
    loader.exec_module(m)
    with tempfile.TemporaryDirectory() as tmp:
        m.HOME, m.DB = tmp, os.path.join(tmp, "runs.db")
        c = m.ldb()
        item = {"id": "it", "check_cmd": None}
        beats = []
        m._beat = lambda p, served=None: beats.append(1)
        for n in range(50):
            c.execute("INSERT INTO runs (id,project,site,sched_id,state,item) VALUES (?,?,?,?,?,?)",
                      ("r%d" % n, "P", "s", str(n), "RUNNING", "it"))
        c.commit()
        m.selftest = lambda p: []
        m.cfg_projects = lambda: {"P": {"local": tmp}}
        m.launch_pass = lambda *a: 0
        m.ledger_on = lambda n: False
        m._items = lambda c, n, st=None: [item]
        m.site_of = lambda s: {"ssh": "s"}
        m._sched_state = lambda sc, sid: "RUNNING"
        m.summary_pass = lambda *a: 0
        m._overrun_groups = lambda *a: 0
        m._runends_on = lambda pr: False
        m.supervise_pass("P", log=lambda *a: None)
        assert len(beats) >= 50 + 2, len(beats)
        beats.clear()
        m.supervise_pass("P", log=lambda *a: None, beat=False)
        assert not beats
