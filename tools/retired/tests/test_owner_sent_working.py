"""An owner sent its events (SendMessage recorded as working) that answered in plain text and idles on its own
mechanical-worker counts as working until it calls SubagentHandback (2026-12-15 ~03:10 local: loop_transfer_uudd's
owner a78f70cd772e3b0f8 was sent E28357/E28359; plan_check refused 'resume its owner' on every stop, and
`site events --wait` returned at once on those events, so 'no waiter is armed' refused too)."""
import _tmpdir  # noqa: F401
import datetime as dt, importlib.machinery, importlib.util, json, os, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
import plan  # noqa: E402

A = "a78f70cd772e3b0f8"
SENT = dt.datetime(2026, 12, 15, 2, 4, 26, tzinfo=dt.timezone.utc)


def rec(kind, ts, content, stop=None):
    m = {"role": kind, "content": content}
    if stop:
        m["stop_reason"] = stop
    return {"type": kind, "timestamp": ts, "message": m}


def world(monkeypatch, tmp_path, extra=()):
    lines = [rec("user", "2026-12-15T02:04:29Z", "The coordinator sent a message: ack E28357 and E28359"),
             rec("assistant", "2026-12-15T02:04:31Z", [{"type": "text", "text": "Holding the acks until the triage."}],
                 "end_turn")] + list(extra)
    (tmp_path / ("agent-%s.jsonl" % A)).write_text("\n".join(json.dumps(r) for r in lines) + "\n")
    monkeypatch.setitem(plan.ENV, "PLAN_AGENTS", str(tmp_path))
    return {"id": "loop_transfer_uudd", "status": "running",
            "owner": {"agent": A, "state": "working", "since": "2026-12-15T01:12:03+00:00",
                      "state_at": SENT.isoformat()}}


def test_sent_owner_idling_after_text_is_working(monkeypatch, tmp_path):
    e = world(monkeypatch, tmp_path)
    assert plan.owner_state(e, SENT + dt.timedelta(minutes=65)) == "working"      # the 03:10 local stop


def test_handback_after_the_send_stops_it(monkeypatch, tmp_path):
    e = world(monkeypatch, tmp_path, [rec("assistant", "2026-12-15T02:30:00Z", [
        {"type": "tool_use", "name": "SubagentHandback", "input": {"message": "ROUTINE: acked"}}])])
    assert plan.owner_state(e, SENT + dt.timedelta(minutes=65)) == "stopped"


def test_stop_notification_or_lapse_stops_it(monkeypatch, tmp_path):
    e = world(monkeypatch, tmp_path)
    assert plan.owner_state(e, SENT + dt.timedelta(hours=plan.SENT_WORKING_H, minutes=1)) == "stopped"
    e["owner"]["state"] = "stopped"                                                # bookkeeping saw its notification
    assert plan.owner_state(e, SENT + dt.timedelta(minutes=65)) == "stopped"


def test_waiter_skips_the_owned_events():
    l = importlib.machinery.SourceFileLoader("site_runends_t", os.path.expanduser("~/.local/bin/site_runends.py"))
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(l.name, l))
    l.exec_module(m)
    owners = {"loop_transfer_uudd": {"owner": A, "owner_state": "working"}}
    assert m.waiter_wants("RUN", "loop_transfer_uudd", owners) is False           # the waiter stays armed
    owners["loop_transfer_uudd"]["owner_state"] = "stopped"
    assert m.waiter_wants("RUN", "loop_transfer_uudd", owners) is True
