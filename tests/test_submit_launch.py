"""submit_guard's launch check (Joaquin 2026-12-04: "do you not know how to send a job?"): a GPU submission of a job
script that changed in a commit after its last completed CPU check is refused. Replay: job_step_profile.sh at c90b4c05e
went to GPU as FA-ccin2p3-fb3d734e (23:35 UTC) with no CPU run of it."""
import os, sqlite3, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
import cmdparse  # noqa: E402
import submit_guard as g  # noqa: E402

CMD = ("cd %s && site submit auto FA scripts/job_step_profile.sh --item preproc_settle --est-gpu-hours 1.5 "
       "--env STEP_PROFILE_SET=zng_slim_speed" % ROOT)
SCRIPT = "scripts/job_step_profile.sh"


def run(tmp_path, rows, cmd=CMD):
    db = str(tmp_path / ("runs%d.db" % len(os.listdir(tmp_path))))
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE runs (id TEXT, job TEXT, state TEXT, commit_sha TEXT, est_gpu_hours REAL)")
    c.executemany("INSERT INTO runs VALUES (?,?,?,?,?)", rows)
    c.commit(); c.close()
    g.RUNS_DB = db
    return g.launch_check(cmd, cmdparse.commands(cmd), rev="c90b4c05e")


def test_replay_refused(tmp_path):
    out = run(tmp_path, [("a", SCRIPT, "FAILED", "2d09d8e8b7", 1.5),         # the GPU run itself failed
                         ("b", SCRIPT, "COMPLETED", "2b483631b", 0.0)])      # a CPU check before the last change
    assert len(out) == 1 and "c90b4c05e"[:9] in out[0] and "completed" in out[0], out


def test_cpu_check_after_last_change_allowed(tmp_path):
    assert run(tmp_path, [("c", SCRIPT, "COMPLETED", "c90b4c05e", 0.0)]) == []
    assert run(tmp_path, [("d", SCRIPT, "COMPLETED", "145b73dd3", None)]) == []     # a later commit contains the change


def test_completed_gpu_run_on_descendant_allowed(tmp_path):
    assert run(tmp_path, [("g", SCRIPT, "COMPLETED", "c90b4c05e", 1.5)]) == []
    assert len(run(tmp_path, [("h", SCRIPT, "COMPLETED", "2b483631b", 1.5)])) == 1   # GPU run before the last change


def test_failed_check_or_cpu_script_or_check_flag(tmp_path):
    assert len(run(tmp_path, [("e", SCRIPT, "FAILED", "c90b4c05e", 0.0)])) == 1
    cpu = CMD.replace("job_step_profile.sh", "job_config_smoke_cpu.sh")              # asks no GPU: not this check
    assert run(tmp_path, [], cpu) == []
    assert run(tmp_path, [], CMD.replace("submit auto", "submit --check auto")) == []
    assert run(tmp_path, [], CMD.replace("--est-gpu-hours 1.5", "--est-gpu-hours 0")) == []   # the CPU check itself


def test_passed_site_run_job_check_counts(tmp_path):
    import json
    rec = {"project": "FA", "exit": 0, "commit": "c90b4c05e", "command": "bash %s runs/zz - cpucheck" % SCRIPT}
    (tmp_path / "ccj_checks.jsonl").write_text(json.dumps(rec) + "\n" + json.dumps(dict(rec, exit=1, commit="")) + "\n")
    assert run(tmp_path, []) == []                                       # recorded, exit 0, descends from the change
    (tmp_path / "ccj_checks.jsonl").write_text(json.dumps(dict(rec, exit=1)) + "\n")
    assert len(run(tmp_path, [])) == 1                                   # a failed check does not count
