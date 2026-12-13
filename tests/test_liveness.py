"""Liveness (agent_redesign 2026-12-13): work waits only on something whose end wakes its owner. Replays the four
recorded cases through the real code paths, each of which must now refuse or wake, and one healthy wait that must stay
WAITING:
  1 kit_twoloop_data step 29 waited on "the 825 redo runs of step 32 (scratchpad redo825_*p*.out ...)": refused by
    plan wait and by leave-check; recorded days ago it is STALLED though a newer wait of the entry and a live detach
    of another label exist (per-wait clock)
  2 catalog_case waited on "site pick allots ccin2p3 (...), 2026-12-14" (no leading date): refused
  3 worker a1c8639c5f719e9eb handed back "ROUTINE: ... Resume me when it has ended" with its CPU job queued: opened as a
    normal (unacked) HANDBACK because the job is live in the registry
  4 hp_defaults' CPU job 1494843 made no registry row and no event: site run --job --item now registers it, and at its
    end the supervisor saves its result locally and opens RUN_DONE (exit 0) or RUN
    python3 tests/test_liveness.py"""
import _tmpdir  # noqa: F401
import os, sqlite3, subprocess, sys, time, types
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
from test_plan_status import world, _edit, _status  # noqa: E402
import notification_absorb as na  # noqa: E402

PLAN = [sys.executable, os.path.join(ROOT, "tools", "plan.py")]
OLD = "2026-12-09T15:27:00+00:00"
KIT = "the 825 redo runs of step 32 (scratchpad redo825_*p*.out; step 32's wait)"
CASE = "site pick allots ccin2p3 (sites/setup.sh --verify under 180 s), 2026-12-14"


def _plan(env, *args):
    return subprocess.run(PLAN + list(args), env=env, capture_output=True, text=True)


def test_case1_file_named_wait(tmp_path):
    env = world(tmp_path)
    r = _plan(env, "wait", "catalog_coverage", "11", "--on", KIT)
    assert r.returncode != 0 and "wakes no one" in r.stderr, r.stdout + r.stderr
    # as recorded (before the refusal): leave-check names it, and the entry is STALLED despite a fresh run-id wait on
    # another step and a live detach whose label the old wait does not name
    now = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
    c = sqlite3.connect(env["PLAN_RUNS_DB"])
    c.execute("insert into runs (id, project, site, state, item) values ('FA-ccin2p3-0badc0de', 'FA', 'ccin2p3', "
              "'RUNNING', 'other')")
    c.commit()
    _edit(tmp_path, "catalog_coverage", next={29: "Read the redo.", 32: "Redo."}, owner=None,
          step_waits={29: KIT, 32: "FA-ccin2p3-0badc0de"}, step_waits_at={"29": OLD, "32": now})
    p = subprocess.Popen(["bash", "-c", "sleep 60; true", "detach", "log", "fb_collect", "catalog_coverage"])
    try:
        time.sleep(0.3)
        r = _plan(env, "leave-check", "catalog_coverage")
        assert r.returncode != 0 and "step 29: its wait" in r.stderr and "  step 32:" not in r.stderr, r.stderr
        line = _status(env, "catalog_coverage")
        assert "STALLED" in line and "step 29" in line, line
        # a live detach the wait names counts as checked, at plan wait and at leave-check
        r = _plan(env, "wait", "catalog_coverage", "29", "--on", "detach fb_collect (collects the redo outputs)")
        assert r.returncode == 0, r.stderr
        r = _plan(env, "leave-check", "catalog_coverage")
        assert "step 29" not in r.stderr, r.stderr
    finally:
        p.kill()


def test_case2_undated_wait(tmp_path):
    env = world(tmp_path)
    r = _plan(env, "wait", "catalog_coverage", "11", "--on", CASE)
    assert r.returncode != 0 and "wakes no one" in r.stderr, r.stdout + r.stderr
    r = _plan(env, "wait", "catalog_coverage", "11", "--on", "2026-12-14: site pick allots ccin2p3")
    assert r.returncode == 0, r.stderr                        # a leading date is a date wait: it comes due
    c = sqlite3.connect(env["PLAN_RUNS_DB"])
    c.execute("insert into decisions (id, project, kind, quote, said_at, covers, recorded, in_force) values ('D9', 'FA', "
              "'hold', 'the cold read agent stays held', '2026-11-04T18:44:00+00:00', 'catalog_coverage', 1, 1)")
    c.commit()
    assert _plan(env, "wait", "catalog_coverage", "14", "--on", "held under D9").returncode == 0   # his hold: his word ends it
    c.execute("update decisions set in_force=0 where id='D9'"); c.commit()
    assert _plan(env, "wait", "catalog_coverage", "14", "--on", "held under D9").returncode != 0


def test_healthy_run_wait(tmp_path):
    env = world(tmp_path)
    c = sqlite3.connect(env["PLAN_RUNS_DB"])
    c.execute("insert into runs (id, project, site, state, item) values ('FA-ccin2p3-0badc0de', 'FA', 'ccin2p3', "
              "'RUNNING', 'catalog_coverage')")
    c.commit()
    r = _plan(env, "wait", "catalog_coverage", "11", "--on", "FA-ccin2p3-0badc0de")
    assert r.returncode == 0, r.stderr
    _edit(tmp_path, "catalog_coverage", step_waits={11: "FA-ccin2p3-0badc0de"}, step_waits_at={"11": OLD})
    line = _status(env, "catalog_coverage")
    assert "STALLED" not in line, line


def _site(tmp):
    os.environ["CCORCH_HOME"] = tmp
    m = types.ModuleType("site_tool")
    m.__file__ = os.path.expanduser("~/.local/bin/site")
    exec(compile(open(m.__file__).read().split("\nif __name__")[0], m.__file__, "exec"), m.__dict__)
    m.ledger_on = lambda p: True
    m.site_flags = lambda *x: []
    m.merge_site = lambda *x: {}
    return m


def test_case4_cpu_job_registered_and_wakes(tmp_path):
    m = _site(str(tmp_path))
    m.run_ssh = lambda sc, cmd, timeout=None: (0, "CCJ_SUBMITTED 1494843\n")
    a = types.SimpleNamespace(project="FA", site="jeanzay", timeout=3600, recurring=False, item=["hp_defaults"])
    rc = m.run_as_job(a, {"scheduler": "slurm", "root": "/w"}, {}, "python3 tools/site_scan.py", "python3 tools/site_scan.py")
    assert rc == m.JOB_NONE
    c = m.ldb()
    rid, job, sched, item = c.execute("SELECT id, job, sched_id, item FROM runs").fetchone()
    assert sched == "1494843" and item == "hp_defaults" and job.startswith("ccj_"), (rid, job)
    # an upkeep job (--item '*') and a recurring one register nothing
    m.run_as_job(types.SimpleNamespace(project="FA", site="jeanzay", timeout=60, recurring=False, item=["*"]),
                 {"scheduler": "slurm", "root": "/w"}, {}, "x", "y")
    assert c.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1
    # its end: the supervisor's run_end reads the result without consuming it, saves it, opens RUN_DONE
    sys.path.insert(0, os.path.expanduser("~/.local/bin"))
    import site_runends as R
    m.run_ssh = lambda sc, cmd, timeout=None: (0, "CCJ_RC 0\nscan: 12 dirs, 3.1 GB\n--- slurm log ---\n")
    c.execute("UPDATE runs SET state='COMPLETED' WHERE id=?", (rid,)); c.commit()
    n = R.run_end(m, c, "FA", {"run_ends": {"enabled": True}}, rid, {"scheduler": "slurm"}, "COMPLETED", "hp_defaults",
                  log=lambda *x: None)
    assert n
    ev = c.execute("SELECT kind, acked FROM events WHERE item='hp_defaults' ORDER BY id").fetchall()
    assert ("RUN_DONE", None) in ev and ("RUN", ev[0][1]) in ev and ev[0][1], ev
    assert "3.1 GB" in open(m.ccj_saved(rid)).read()
    # a failed one: an open RUN event
    c.execute("UPDATE runs SET state='FAILED' WHERE id=?", (rid,)); c.commit()
    m.run_ssh = lambda sc, cmd, timeout=None: (0, "CCJ_RC 1\nTraceback\n")
    R.run_end(m, c, "FA", {}, rid, {"scheduler": "slurm"}, "FAILED", "hp_defaults", log=lambda *x: None)
    assert c.execute("SELECT acked FROM events WHERE kind='RUN' AND key=?", (rid + ":FAILED",)).fetchone() == (None,)


def test_case3_routine_with_live_job_wakes(tmp_path):
    db = tmp_path / "runs.db"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE runs (id TEXT, project TEXT, job TEXT, state TEXT, submitted INTEGER)")
    c.execute("INSERT INTO runs VALUES ('FA-ccin2p3-1a2b3c4d', 'FA', 'ccj_ab99a020c2d9', 'PENDING', ?)", (int(time.time()),))
    c.commit()
    sess = tmp_path / "sess"
    (sess / "subagents").mkdir(parents=True)
    agent = "a1c8639c5f719e9eb"
    (sess / "subagents" / ("agent-%s.jsonl" % agent)).write_text(
        '{"content": "  job ccj_ab99a020c2d9: submitted, job 66925165\\n  run FA-ccin2p3-1a2b3c4d  (CPU job"}\n')
    main = str(tmp_path / "sess.jsonl")
    fake = tmp_path / "fakesite"
    fake.write_text('#!/bin/sh\necho "$@" > %s/args\necho E1\n' % tmp_path)
    fake.chmod(0o755)
    na.CCORCH = str(tmp_path)
    prompt = ('<agent-message from="%s">\nThe report follows:\nROUTINE: Not finished; resubmitted ccj_ab99a020c2d9. '
              'Resume me when it has ended\n</agent-message>' % agent)
    ok, _ = na.spool(prompt, agent, site=(str(fake),), transcript=main)
    args = (tmp_path / "args").read_text()
    assert ok and "--acked-note" not in args and "still live" in args, args
    c.execute("UPDATE runs SET state='COMPLETED'"); c.commit()
    na.spool(prompt, agent, site=(str(fake),), transcript=main)
    assert "--acked-note" in (tmp_path / "args").read_text()       # nothing live: routine again


def test_case3_worker_leave_check(tmp_path):
    """A non-owner agent is refused only for a run it submitted (the `  run <id>  (` line in its own transcript) that is
    live, filed on a running entry whose owner is not working, and in none of its waits; a command that only names the
    entry (a grep of `--item X`) refuses nothing (repo-reviewer a64aac10 on 2c8b71ca6)."""
    import json
    env = world(tmp_path)
    agent = "a1c8639c5f719e9eb"
    c = sqlite3.connect(env["PLAN_RUNS_DB"])
    c.execute("insert into runs (id, project, site, state, item, job, submitted) values ('FA-ccin2p3-1a2b3c4d', 'FA', "
              "'ccin2p3', 'PENDING', 'catalog_coverage', 'ccj_ab99a020c2d9', ?)", (int(time.time()),))
    c.commit()
    _edit(tmp_path, "catalog_coverage", next={29: "Read the CPU job."}, step_waits={}, step_waits_at={})
    t = tmp_path / "agent.jsonl"
    grep = {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {
        "command": "grep -n -- '--item catalog_coverage' plan/plan.yaml"}}]}}
    sub = {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {
        "command": "site run --job ccin2p3 FA --item catalog_coverage -- python3 tools/fb_collect.py"}}]}}
    res = {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content":
           "  job ccj_ab99a020c2d9: submitted, job 66925165\n  run FA-ccin2p3-1a2b3c4d  (CPU job 66925165 on ccin2p3"}]}}
    inp = {"hook_event_name": "SubagentStop", "agent_id": agent, "agent_transcript_path": str(t)}
    hook = [sys.executable, os.path.join(ROOT, ".claude", "hooks", "plan_check.py")]
    run = lambda: subprocess.run(hook, input=json.dumps(inp), env=env, capture_output=True, text=True)
    t.write_text(json.dumps(grep) + "\n")
    r = run()
    assert r.returncode == 0, r.stderr                         # only named the entry: passes
    t.write_text(json.dumps(grep) + "\n" + json.dumps(dict(res, message={"content": [dict(
        res["message"]["content"][0], tool_use_id="t0")]})) + "\n")
    assert run().returncode == 0                               # another call's output naming the run: not its submission
    t.write_text(json.dumps(grep) + "\n" + json.dumps(sub) + "\n" + json.dumps(res) + "\n")
    r = run()
    assert r.returncode == 2 and "FA-ccin2p3-1a2b3c4d" in r.stderr and "catalog_coverage" in r.stderr, r.stderr
    _edit(tmp_path, "catalog_coverage", step_waits={29: "FA-ccin2p3-1a2b3c4d"})
    assert run().returncode == 0                               # waited on: its end wakes the owner


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
