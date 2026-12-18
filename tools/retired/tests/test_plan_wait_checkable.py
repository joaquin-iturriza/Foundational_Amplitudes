"""guardrails E1: `plan wait` names something a tool can read, and a wait whose condition has moved is reported over
(backups/review_2026-12-03.txt, mechanism E)."""
import argparse, os, sys
import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(tmp):
    os.environ.update(PLAN_TEST="1", PLAN_ROOT=str(tmp), PLAN_OWNER_MODE="1")
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import importlib, plan
    return importlib.reload(plan)


def put(tmp, *extra, **kw):
    e = {"id": "ent", "status": "running", "next": {1: "A", 2: "B"}}
    e.update(kw)
    os.makedirs(os.path.join(str(tmp), "plan"), exist_ok=True)
    with open(os.path.join(str(tmp), "plan", "plan.yaml"), "w") as f:
        yaml.safe_dump({"entries": [e] + list(extra), "migrated_at": "2026-10-01T00:00:00+00:00"}, f)


def wait(plan, n, on):
    plan.cmd_wait(argparse.Namespace(id="ent", n=n, on=on))


@pytest.mark.parametrize("on", ["waits for room on lxplus, until 5 December",     # cc_disk, 11-30 22:37
                                "Jean Zay sync",                                  # meeting plan, 12-01 00:36
                                "the w3 and old generation workers ending"])
def test_free_text_refused(tmp_path, on):
    plan = load(tmp_path); put(tmp_path)
    with pytest.raises(SystemExit) as x:
        wait(plan, 1, on)
    assert "names nothing a tool can read" in str(x.value)


@pytest.mark.parametrize("on", ["FA-ccin2p3-12cb7292", "on or after 2026-12-15",
                                "2026-12-13T20:10: the supervisor's next pass sorts the CPU job's end"])  # a datetime
def test_checkable_passes(tmp_path, on):
    plan = load(tmp_path); put(tmp_path, {"id": "other", "status": "running"})
    wait(plan, 1, on)


# readable, but nothing at their end wakes the owner (2026-12-13 liveness): refused unless the detach is live or the
# agent is working (tests/test_liveness.py)
@pytest.mark.parametrize("on", ["detach zngarch_prod6", "repo-reviewer aa2f7de38f319a5b0", "step 2 (its figures)",
                                "other's adopted target", "E13191 acked", "repo-reviewer pass over fe50d1b28..b9f39e9f2"])
def test_readable_but_wakes_no_one_refused(tmp_path, on):
    plan = load(tmp_path); put(tmp_path, {"id": "other", "status": "running"})
    with pytest.raises(SystemExit) as x:
        wait(plan, 1, on)
    assert "wakes no one" in str(x.value)


def test_stale_decision_wait_over(tmp_path, monkeypatch):
    # qn_embedding waited on "preproc_settle's adopted target (D624)" after D706 (12-01 17:26) adopted R
    plan = load(tmp_path)
    put(tmp_path, {"id": "preproc_settle", "status": "running"})
    d = plan.load()[0]
    e = d["entries"][0]
    dec = {"D624": plan.parse("2026-11-28T19:09:00+00:00")}

    class C:
        def execute(self, *a):
            class R:
                def fetchall(_):
                    return [("D706", "target preprocessing for all new runs (preproc_settle arm A2 keys)",
                             "2026-12-01T17:26:00+00:00")]
            return R()
    monkeypatch.setattr(plan, "db", lambda: C())
    monkeypatch.setattr(plan, "decision", lambda did: {"said_at": dec[did]} if did in dec else None)
    w = "preproc_settle's adopted target (D624; 'the best preprocessing')"
    e["step_waits"] = {"1": w}
    assert plan.wait_over(w, e, d) == ""                          # recorded before its time was kept: never judged
    e["step_waits_at"] = {"1": "2026-11-30T00:00:00+00:00"}
    plan.NOTES.clear()
    assert plan.wait_over(w, e, d) == ""                          # a note since 2026-12-04, never a resume demand
    assert any("D706" in n for n in plan.NOTES)
    e["step_waits_at"] = {"1": "2026-12-02T00:00:00+00:00"}       # no decision after the wait: no note
    plan.NOTES.clear()
    assert plan.wait_over(w, e, d) == "" and not plan.NOTES


def test_decision_on_a_mentioned_entry_never_ends_another_entrys_wait(tmp_path, monkeypatch):
    """2026-12-04 16:42 and 16:55: preproc_settle step 29 waited on "repo-reviewer backlog: loop_transfer_uudd owner's
    fixes for points 2-4"; D795, then D799, recorded on loop_transfer_uudd, each demanded that preproc_settle's owner be
    resumed ("D795, recorded after it, decides on loop_transfer_uudd (plan unwait it once read)")."""
    plan = load(tmp_path)
    put(tmp_path, {"id": "loop_transfer_uudd", "status": "running"})
    d = plan.load()[0]
    e = d["entries"][0]
    w = "repo-reviewer backlog: loop_transfer_uudd owner's fixes for points 2-4"
    e["step_waits"] = {"29": w}
    e["step_waits_at"] = {"29": "2026-12-04T14:00:00+00:00"}
    for did, at in (("D795", "2026-12-04T15:30:00+00:00"), ("D799", "2026-12-04T15:50:00+00:00")):
        class C:
            def execute(self, *a, did=did, at=at):
                class R:
                    def fetchall(_):
                        return [(did, "loop_transfer_uudd", at)]
                return R()
        monkeypatch.setattr(plan, "db", lambda C=C: C())
        assert plan.wait_over(w, e, d) == ""


def test_unrelated_older_decision_leaves_legacy_wait(tmp_path, monkeypatch):
    # transfer_relmeasure step 4 waits on ladder_data_check's D111 correction; D622 (the 11-28 meeting-plan approval)
    # covers ladder_data_check but is not what it waits for: a wait without its recorded time is not judged
    plan = load(tmp_path)
    put(tmp_path, {"id": "ladder_data_check", "status": "running"})
    d = plan.load()[0]
    e = d["entries"][0]
    w = "ladder_data_check's Jean Zay D111 correction of the ee_bb_nlo pools"
    e["step_waits"] = {"4": w}

    class C:
        def execute(self, *a):
            class R:
                def fetchall(_):
                    return [("D622", "meeting_plan,ladder_data_check", "2026-11-28T19:09:00+00:00")]
            return R()
    monkeypatch.setattr(plan, "db", lambda: C())
    assert plan.wait_over(w, e, d) == ""
