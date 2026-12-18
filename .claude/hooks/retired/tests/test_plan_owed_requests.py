"""plan next lists a request of Joaquin's with nothing sent back (OWED), and the main session's Stop notes a ROUTINE
hand-back from that entry's owner (2026-12-15: fg_preproc step 5, his 2026-12-14T17:34 fine-tune comparison request,
went silent behind ROUTINE hand-backs until he asked)."""
import _tmpdir  # noqa: F401
import datetime as dt, os, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
sys.path.insert(0, os.path.join(HERE, ".claude", "hooks"))
import plan  # noqa: E402
import stop_conditions as sc  # noqa: E402

WORDS = ("compare how they fine tune on a few representative cases, F_g vs F_R and daniel's catalog vs our catalog "
         "with quantum numbers, that's the comparison that actually matters")
STEP5 = "Fine-tune comparison Joaquin asked for 2026-12-14 ('%s'), D944 '1. (a)' two separate comparisons" % WORDS
NOW = dt.datetime(2026, 12, 15, 2, 0, tzinfo=dt.timezone.utc)


def world(monkeypatch, findings, heard=None):
    monkeypatch.setattr(plan, "said_minute", lambda q: "2026-12-14T17:34" if q == WORDS else None)
    monkeypatch.setattr(plan, "ROOT", "/nonexistent")          # no .sent_figs
    e = {"id": "fg_preproc", "status": "running", "next": {"5": STEP5, "4": "Loop-flag reads"},
         "step_waits": {"5": "FA-jeanzay-x"}, "findings": findings, "owner": {"agent": "a43016684beb0376f"}}
    return {"entries": [e]}, {"_heard": heard or {}}


def test_fg_preproc_step5_is_owed(monkeypatch):
    d, st = world(monkeypatch, [{"at": "2026-12-15T00:36:00+00:00", "text": "ROUTINE: 18 searches ended"}])
    rows = plan.owed_requests(d, st, NOW)
    assert [(r[0], r[1], r[3]) for r in rows] == [("fg_preproc", 5, "2026-12-14T17:34")]
    line = plan.owed_lines(d, st, NOW)[0]
    assert line.startswith("OWED fg_preproc step 5: '%s' (2026-12-14T17:34), nothing sent for 8 h, waits on FA-jeanzay-x"
                           % WORDS), line


def test_sent_after_request_is_not_owed(monkeypatch):
    d, st = world(monkeypatch, [{"at": "2026-12-14T20:00:00+00:00", "text": "x", "sent": "2026-12-14T20:05"}])
    assert plan.owed_requests(d, st, NOW) == []


def test_sent_before_request_still_owed(monkeypatch):
    d, st = world(monkeypatch, [{"at": "2026-12-14T10:00:00+00:00", "text": "x", "sent": "2026-12-14T10:05"}])
    assert len(plan.owed_requests(d, st, NOW)) == 1


def test_heard_step_mapping_counts(monkeypatch):
    d, st = world(monkeypatch, [], heard={"2026-12-14T20:03": {"how": "step", "entry": "fg_preproc", "step": 4}})
    assert sorted(r[1] for r in plan.owed_requests(d, st, NOW)) == [4, 5]


def _rec(kind, text):
    return {"type": kind, "message": {"content": [{"type": "text", "text": text}]}}


def test_stop_notes_routine_handback(monkeypatch):
    d, st = world(monkeypatch, [])
    owed = plan.owed_requests(d, st, NOW)
    own = {"a43016684beb0376f": "fg_preproc"}
    hb = 'Another Claude session sent a message: <agent-message from="a43016684beb0376f"> ROUTINE: searches done'
    recs = [_rec("user", "Joaquin's message"), _rec("user", hb), _rec("assistant", "Joaquin, nothing new.")]
    notes = sc.routine_owed({}, owed, own, records=recs)
    assert len(notes) == 1 and "fg_preproc" in notes[0] and "where that request stands" in notes[0]
    recs[-1] = _rec("assistant", "Joaquin, fg_preproc: the 18 searches ended; the figure waits on the reruns.")
    assert sc.routine_owed({}, owed, own, records=recs) == []
    recs[-1] = _rec("assistant", "Joaquin, the fine tune comparison on representative cases, F_g vs F_R and catalog against catalog, waits on the reruns.")
    assert sc.routine_owed({}, owed, own, records=recs) == []
    assert sc.routine_owed({"agent_id": "x"}, owed, own, records=recs[:-1] + [_rec("assistant", "Joaquin, nothing new.")]) == []


def test_figure_sent_counts_only_under_a_path_the_step_names(monkeypatch, tmp_path):
    d, st = world(monkeypatch, [])
    monkeypatch.setattr(plan, "ROOT", str(tmp_path))
    (tmp_path / ".claude").mkdir()
    t = dt.datetime(2026, 12, 14, 18, 33, tzinfo=dt.timezone.utc).timestamp()
    sf = tmp_path / ".claude" / ".sent_figs"
    sf.write_text("sha zzz_delta.png %d - - - %s/analysis/fg_preproc/figs/zzz_delta.png\n" % (t, tmp_path))
    assert len(plan.owed_requests(d, st, NOW)) == 1            # the live case: a ZZZ figure answers another request
    d["entries"][0]["next"]["5"] = STEP5 + ", figures in analysis/fg_preproc/figs"
    assert plan.owed_requests(d, st, NOW) == []
