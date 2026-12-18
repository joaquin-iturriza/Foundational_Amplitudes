import _tmpdir  # noqa: F401
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import plan  # noqa: E402

D904 = {"covers": ["kit_twoloop_data"], "quote": "stay towards the lower end of those ranges, second smallest, fixed batch size"}


def test_questions_numbered_full(monkeypatch, capsys):
    es = [{"id": "a", "status": "running", "ask": "Q one " * 60, "waiting_since": "2026-12-14T10:00:00",
           "asks": [{"ask": "Q one " * 60, "at": "2026-12-14T10:00:00"}]},
          {"id": "b", "status": "running"}, {"id": "c", "status": "waiting_user", "ask": "Q two", "waiting_since": "2026-12-14T11:00:00",
           "asks": [{"ask": "Q two", "at": "2026-12-14T11:00:00"}]},
          {"id": "d", "status": "done", "asks": [{"ask": "stale", "at": "2026-11-01T00:00:00"}]},
          {"id": "h", "status": "held", "ask": "stale", "asks": [{"ask": "stale", "at": "2026-11-01T00:00:00"}]}]
    monkeypatch.setattr(plan, "load", lambda: ({"entries": es}, {}))
    plan.cmd_questions(None)
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("1. a") and ("Q one " * 60) in out[0] and out[1].startswith("2. c")
