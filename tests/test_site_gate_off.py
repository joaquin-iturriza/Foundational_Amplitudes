"""site: ack of a HOOK INCIDENT refuses while its hook is disabled. (The gate-off ALERT pass went with plan_check, design H1.)"""
import _tmpdir  # noqa: F401
import importlib.machinery, importlib.util, json, os, sqlite3, time, types
import pytest

SITE = os.path.expanduser("~/.local/bin/site")
_ld = importlib.machinery.SourceFileLoader("site_tool", SITE)
S = importlib.util.module_from_spec(importlib.util.spec_from_loader("site_tool", _ld))
_ld.exec_module(S)


def _proj(tmp_path, disabled_at=None):
    h = tmp_path / ".claude" / "hooks"
    h.mkdir(parents=True)
    if disabled_at is not None:
        t = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(disabled_at))
        (h / "disabled.json").write_text(json.dumps({"plan_check.py": {"incident": "I-x", "time": t}}))
    return {"local": str(tmp_path)}


def _db():
    c = sqlite3.connect(":memory:")
    c.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, ts, project, item, kind, key, msg, acked, mute_until, ack_note, tell)")
    return c


def test_ack_refused_until_resolved(tmp_path, monkeypatch):
    p = _proj(tmp_path, time.time() - 5000)
    c = _db()
    c.execute("INSERT INTO events (id,ts,project,kind,key,msg) VALUES (7,1,'FA','ALERT','k',"
              "'HOOK INCIDENT I-x, for a worker: plan_check.py [Stop], disabled')")
    monkeypatch.setattr(S, "ldb", lambda: c)
    monkeypatch.setattr(S, "cfg_projects", lambda: {"FA": p})
    monkeypatch.setattr(S, "project_of", lambda n: p)
    a = types.SimpleNamespace(events=["E7"], note="n", no_writeup=None, needs_user=None, mute_hours=None, override=None)
    with pytest.raises(SystemExit):
        S.cmd_ack(a)
    os.remove(tmp_path / ".claude" / "hooks" / "disabled.json")                              # --resolve
    S.cmd_ack(a)
    assert c.execute("SELECT acked FROM events WHERE id=7").fetchone()[0]
