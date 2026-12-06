"""Guardrails (Joaquin 2026-12-06): a ready "Main session:" step refuses the end of the turn; a ready step carrying his
quoted request older than 12 h refuses a turn ending "nothing new". Replays preproc_settle step 28 and kit_twoloop_data
step 2 of 2026-12-04/05."""
import datetime as dt, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S28 = ("Joaquin 2026-12-04 ~15:20 'Can you send me the plots for the lr optimization, training curves and a "
       "preliminary version of the final figure for z+ng?': (1) lr figure done; (2) training curves")
S2 = "Main session: the two-loop u u~ g g histograms (kit_twoloop_data)"


def run(tmp, monkeypatch, steps, now, msg):
    os.environ.update(PLAN_TEST="1", PLAN_ROOT=str(tmp), PLAN_OWNER_MODE="1")
    sys.path.insert(0, os.path.join(ROOT, "tools")); sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
    import importlib, plan, plan_check
    plan = importlib.reload(plan)
    e = {"id": "ent", "status": "running", "next": dict(steps)}
    monkeypatch.setattr(plan, "load", lambda: ({"entries": [e]}, {}))
    monkeypatch.setattr(plan, "next_steps_keyed", lambda d, st: [(e, "ready", False, k) for k in steps])
    return importlib.reload(plan_check).guardrail_problems({"last_assistant_message": msg}, t=now)


def at(s):
    return dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc)


def test_old_request_nothing_new_refused(tmp_path, monkeypatch):
    out = run(tmp_path, monkeypatch, {28: S28}, at("2026-12-05T04:00:00"), "Joaquin, nothing new.")
    assert len(out) == 1 and "ent step 28" in out[0] and "z+ng" in out[0] and "13 h old" in out[0], out


def test_ready_main_session_step_refused(tmp_path, monkeypatch):
    out = run(tmp_path, monkeypatch, {2: S2}, at("2026-12-06T10:00:00"), "Joaquin, a finding.")
    assert out == ["main-session step ent 2 is ready: do it now"]


def test_fresh_request_not_refused(tmp_path, monkeypatch):
    assert run(tmp_path, monkeypatch, {28: S28}, at("2026-12-04T20:00:00"), "Joaquin, nothing new.") == []


def test_old_request_with_real_message_not_refused(tmp_path, monkeypatch):
    assert run(tmp_path, monkeypatch, {28: S28}, at("2026-12-06T10:00:00"), "Joaquin, the lr figure exists.") == []
