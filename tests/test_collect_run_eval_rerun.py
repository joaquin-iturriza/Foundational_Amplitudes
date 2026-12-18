"""tools/collect_run.py: a run whose training finished and only its in-job eval failed is collected with the eval run
that redid it (found by the run dirs that run read, or --eval-run); a run that failed in training never is."""
import json, os, sys, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import collect_run as cr

RD = "/x/runs/cat/trial_a"
TB = ["Traceback (most recent call last):", '  File "/x/tools/eval_delta.py", line 262, in main', "AssertionError: boom"]
TRAIN_FAIL = "\n".join(["EVAL_DELTA_FAIL " + json.dumps({"run_dir": RD}), "EVAL_DELTA_DONE 0/1"] + TB)
EVAL_OK = "EVAL_DELTA " + json.dumps({"run_dir": RD, "out_dir": "/x/zz_delta/a"}) + "\nEVAL_DELTA_DONE 1/1"
ROWS = {"T1": "T1 FA ccin2p3 FAILED 2026-12-17 10:00 scripts/job_rerun_trial.sh", "T2": "T2 FA ccin2p3 FAILED 2026-12-17 10:00 scripts/job_rerun_trial.sh",
        "E1": "E1 FA ccin2p3 COMPLETED 2026-12-18 10:00 scripts/job_eval_delta.sh", "E2": "E2 FA ccin2p3 FAILED 2026-12-18 10:00 scripts/job_eval_delta.sh"}
LOGS = {"T1": TRAIN_FAIL, "T2": "Training diverged at step 5\n" + TRAIN_FAIL, "E1": EVAL_OK, "E2": EVAL_OK}


def fake_sh(cmd, check=False):
    assert cmd[0] == "site" and cmd[1] in ("runs", "logs"), "reached a site: %s" % cmd   # no run/ssh
    out = ""
    if cmd[1] == "runs":
        out = ROWS[cmd[-1]] if "--id" in cmd else "\n".join(r for r in ROWS.values() if " COMPLETED " in r)
    else:
        out = LOGS[cmd[-1]]
    return types.SimpleNamespace(returncode=0, stdout=out + "\n", stderr="")


def run(rid, eval_run=None, monkeypatch=None):
    cr._EVAL_READS.clear()
    monkeypatch.setattr(cr, "sh", fake_sh)
    monkeypatch.setattr(cr, "SITE", ["site"])
    monkeypatch.setattr(cr, "fetch", lambda *a, **k: (None, b"", ""))
    a = types.SimpleNamespace(arm=None, axes=None, prefix_filter="auto", dest=None, dry_run=True, entry="e",
                              allow_physics_unchecked=None, eval_run=eval_run)
    return cr.collect(rid, a)


def test_eval_redone_covers_failed_run(monkeypatch):
    off, summary, _ = run("T1", monkeypatch=monkeypatch)
    assert off == [] and "eval redone by E1 (/x/zz_delta/a)" in summary


def test_explicit_eval_run(monkeypatch):
    assert run("T1", ["E1"], monkeypatch)[0] == []


def test_failed_eval_run_does_not_cover(monkeypatch):
    off = run("T1", ["E2"], monkeypatch)[0]
    assert "state FAILED" in off and any("EVAL_DELTA_FAIL" in o for o in off)


def test_run_that_failed_in_training_is_never_covered(monkeypatch):
    LOGS["T3"] = "Traceback (most recent call last):\n  File \"run.py\", line 1\nRuntimeError: oom"
    ROWS["T3"] = ROWS["T1"].replace("T1", "T3")
    off = run("T3", monkeypatch=monkeypatch)[0]
    assert "state FAILED" in off and any("oom" in o for o in off)


def test_diverged_run_is_never_covered(monkeypatch):
    assert "state FAILED" in run("T2", monkeypatch=monkeypatch)[0]


def test_eval_older_than_training_run_does_not_cover(monkeypatch):
    ROWS["E0"] = "E0 FA ccin2p3 COMPLETED 2026-12-16 10:00 scripts/job_eval_delta.sh"
    LOGS["E0"] = EVAL_OK
    try:
        off = run("T1", ["E0"], monkeypatch)[0]
        assert "state FAILED" in off
        assert "E0" not in run("T1", monkeypatch=monkeypatch)[1]
    finally:
        del ROWS["E0"]
