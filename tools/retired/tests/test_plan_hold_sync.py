"""ledger_sync releases a held entry whose item is active and that no hold in force covers by its bare id."""
import os, sqlite3, sys, tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import plan  # noqa: E402


def sync(monkeypatch, item, holds, hd=None):
    db = os.path.join(tempfile.mkdtemp(), "runs.db")
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE items (project TEXT, id TEXT, status TEXT)")
    c.execute("CREATE TABLE decisions (id TEXT, project TEXT, kind TEXT, covers TEXT, in_force INTEGER, recorded INTEGER, note TEXT)")
    c.execute("INSERT INTO items VALUES (?,?,?)", (plan.PROJECT, "x", item))
    c.executemany("INSERT INTO decisions VALUES (?,?,?,?,1,1,NULL)", [(i, plan.PROJECT, k, cov) for i, k, cov in holds])
    c.commit()
    monkeypatch.setattr(plan, "RUNS_DB", db)
    e = {"id": "x", "status": "held"}
    if hd:
        e["hold_decision"] = hd
    plan.ledger_sync({"entries": [e]})
    return e


def test_no_hold_item_active_runs(monkeypatch):
    assert sync(monkeypatch, "active", [])["status"] == "running"


def test_item_held_stays_held(monkeypatch):
    assert sync(monkeypatch, "held", [("D1", "hold", "x")])["status"] == "held"


def test_part_hold_only_runs(monkeypatch):
    assert sync(monkeypatch, "active", [("D950", "hold", "x:part")], hd="D949")["status"] == "running"


def test_forbid_alone_runs(monkeypatch):
    assert sync(monkeypatch, "active", [("D827", "forbid", "x")], hd="D827")["status"] == "running"
