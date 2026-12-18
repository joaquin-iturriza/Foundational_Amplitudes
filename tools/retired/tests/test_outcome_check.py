"""Stale approval in entry_status (guardrails step 6), replaying 2026-12-08: approvals of 16:24-19:20 UTC with nothing submitted by 21:40 refuse;
one with a run or a finding after it passes; a closing owner is no MOVING either."""
import os, sys, sqlite3, tempfile, datetime as dt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
sys.path.insert(0, os.path.join(ROOT, "tools"))


def _world(tmp, runs=(), findings=(), state="working", handbacks=(), commit=None):
    import plan
    db = os.path.join(tmp, "runs.db")
    if os.path.exists(db):
        os.remove(db)
    c = sqlite3.connect(db)
    c.execute("create table decisions (id, project, kind, quote, said_at, covers, note, recorded, in_force)")
    c.execute("create table runs (id, project, item, submitted)")
    c.execute("create table events (id, ts, project, item, kind, key, msg)")
    for did, at, cov in [("D908", "2026-12-08T16:24:11.734Z", "kit_twoloop_data"), ("D913", "2026-12-08T17:40:28.352Z", "kit_twoloop_data"),
                         ("D915", "2026-12-08T18:16:53.539Z", "fg_preproc"), ("D914", "2026-12-08T19:20:00.000Z", "fg_preproc")]:
        c.execute("insert into decisions values (?,?,?,?,?,?,?,?,1)", (did, plan.PROJECT, "approve", "words " + did, at, cov, "", 0))
    for item, ts in runs:
        c.execute("insert into runs values ('r', ?, ?, ?)", (plan.PROJECT, item, ts))
    for ts in handbacks:
        c.execute("insert into events values (1, ?, ?, null, 'HANDBACK', 'handback:a:abc', 'hand-back from a: x')", (ts, plan.PROJECT))
    c.commit()
    plan.RUNS_DB = db
    t = dt.datetime(2026, 12, 8, 21, 40, tzinfo=dt.timezone.utc)
    plan.now = lambda: t
    plan.runs_of = lambda e, st: []
    plan.owner_state = lambda e, t_=None: state
    d = {"entries": [{"id": i, "status": "running", "owner": {"agent": "a", "state": state}, "next": {1: "x"},
                      "findings": [f for it, f in findings if it == i], "evidence": {"commit": commit}} for i in ("kit_twoloop_data", "fg_preproc")]}
    return d


def _status(d):
    import plan
    return {eid: (s, t) for eid, s, t in plan.entry_status(d, {}, events={})}


def test_replay_stalls_both_entries():
    with tempfile.TemporaryDirectory() as tmp:
        got = _status(_world(tmp))
        assert got["kit_twoloop_data"][0] == got["fg_preproc"][0] == "STALLED"
        assert "D908" in got["kit_twoloop_data"][1] and "D915" in got["fg_preproc"][1] and "min old" in got["fg_preproc"][1]


def test_run_or_finding_after_keeps_moving():
    with tempfile.TemporaryDirectory() as tmp:
        t = dt.datetime(2026, 12, 8, 20, 0, tzinfo=dt.timezone.utc).timestamp()
        got = _status(_world(tmp, runs=[("kit_twoloop_data", t)], findings=[("fg_preproc", {"at": "2026-12-08T20:00:00+00:00"})]))
        assert got["kit_twoloop_data"][0] == got["fg_preproc"][0] == "MOVING"
        assert _status(_world(tmp, runs=[("kit_twoloop_data", t - 6 * 3600)]))["kit_twoloop_data"][0] == "STALLED"


def test_closing_owner_is_not_moving():
    with tempfile.TemporaryDirectory() as tmp:
        assert _status(_world(tmp, state="closing"))["fg_preproc"][0] == "STALLED"


def test_handback_or_evidence_after_decision_counts():
    """2026-12-08: fg_preproc had hand-backs with results after D910 (17:46-18:04; D915 is the later one counted here at 18:30) and was refused: only the decision with
    nothing after it (D914, 19:20) stays open."""
    import plan
    with tempfile.TemporaryDirectory() as tmp:
        hb = dt.datetime(2026, 12, 8, 18, 30, tzinfo=dt.timezone.utc).timestamp()
        got = _status(_world(tmp, handbacks=[hb]))
        assert got["fg_preproc"][0] == "STALLED" and "D914" in got["fg_preproc"][1] and "D915" not in got["fg_preproc"][1]
        later = dt.datetime(2026, 12, 8, 19, 30, tzinfo=dt.timezone.utc).timestamp()
        assert _status(_world(tmp, handbacks=[later]))["fg_preproc"][0] == "MOVING"
        plan._commit_time = lambda sha: later if sha == "abc" else None
        assert _status(_world(tmp, commit="abc"))["fg_preproc"][0] == "MOVING"
