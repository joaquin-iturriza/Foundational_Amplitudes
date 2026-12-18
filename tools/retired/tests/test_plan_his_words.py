"""plan ask / plan questions list his own recent messages sharing >= 3 content words with the question (2026-12-14:
the GPU budget-gate question was asked again after his 2026-11-25T01:10 'Didn't you already say this was fixed??')."""
import _tmpdir  # noqa: F401
import datetime as dt, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import plan  # noqa: E402

ASK = "Should the GPU budget gate refuse a submission whose estimated GPU budget exceeds the budget, or only warn?"
SAID = "Didn't you already say the GPU budget gate was fixed??"
T = dt.datetime(2026, 11, 25, 1, 10, tzinfo=dt.timezone.utc)
MSGS = [(T, "user", SAID), (T, "assistant", ASK), (T, "user", "ok go")]


def test_ask_and_questions_list_his_words(monkeypatch, capsys):
    monkeypatch.setattr(plan, "messages", lambda since=None: [m for m in MSGS if not since or m[0] >= since])
    monkeypatch.setattr(plan, "now", lambda: T + dt.timedelta(days=19))
    assert plan.his_words_on(ASK) == [(T, SAID)]
    e = {"id": "x", "status": "waiting_user", "asks": [{"ask": ASK, "at": "2026-11-24T10:00:00+00:00"}]}
    monkeypatch.setattr(plan, "load", lambda: ({"entries": [e]}, {}))
    plan.cmd_questions(None)
    out = capsys.readouterr().out
    assert "he may have answered this, 2026-11-25T01:10: " + SAID in out
    e["asks"][0]["at"] = "2026-11-26T10:00:00+00:00"
    plan.cmd_questions(None)
    assert "may have answered" not in capsys.readouterr().out
