"""The dispatcher's loop breaker disables a check only in the scope that looped (the main session or one agent) and
only for 30 minutes, then drops the key and leaves one line for Joaquin's next message (design C10, part F step 4).

Replay of incident I-a1ba7377 (.claude/hooks/incidents.jsonl line 72, 2026-12-14 18:34): loop_r's owner
a65ea258aa4bbaae5 got plan_check's identical SubagentStop refusal twice; the key by hook name alone switched the
check off for the main session too, until 12-15 00:37.

    .venv-cpu/bin/python -m pytest tests/test_dispatch_scope.py -q
"""
import _tmpdir  # noqa: F401
import json, os, shutil, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOOKS = os.path.join(ROOT, ".claude", "hooks")
STUB = '''import os, sys
sys.stdin.read()
sys.stderr.write(open(os.path.join(os.path.dirname(__file__), "msg.txt")).read())
sys.exit(2)
'''
FALLBACK = {"agent": "a65ea258aa4bbaae5", "hook": "plan_check.py", "event": "SubagentStop",
            "session": "71602535-0955-42ad-a58f-23dc320798dc",
            "last_refusal": "PLAN CHECK: the turn cannot end yet.\n  loop_r: steps you leave uncovered; put each in "
                            "flight, under `plan wait loop_r <step> --on <...>`, or drop it (plan drop-next): step 10",
            "input": {"agent_id": "a65ea258aa4bbaae5", "hook_event_name": "SubagentStop",
                      "session_id": "71602535-0955-42ad-a58f-23dc320798dc"}}


def incident_72():
    p = os.path.join(HOOKS, "incidents.jsonl")
    try:
        rec = json.loads(open(p).read().splitlines()[71])
        if rec.get("id") == "I-a1ba7377":
            return rec
    except (OSError, IndexError, ValueError):
        pass
    return FALLBACK                                    # the record, as read on 2026-12-18 (incidents.jsonl is gitignored)


def box():
    d = tempfile.mkdtemp(prefix="dispscope_")
    shutil.copy(os.path.join(HOOKS, "dispatch.py"), d)
    open(os.path.join(d, "plan_check.py"), "w").write(STUB)
    open(os.path.join(d, "tr.jsonl"), "w").close()
    env = dict(os.environ, DISPATCH_STATE=os.path.join(d, "st.json"), DISPATCH_PROJECTS=os.path.join(d, "none.toml"),
               CLAUDE_PROJECT_DIR=d)

    def run(inp):
        inp = dict(inp, transcript_path=os.path.join(d, "tr.jsonl"), cwd=d)
        r = subprocess.run([sys.executable, os.path.join(d, "dispatch.py"), "plan_check.py"], input=json.dumps(inp),
                           capture_output=True, text=True, env=env, cwd=d)
        return r.returncode, r.stderr
    return d, run


def dis(d):
    p = os.path.join(d, "disabled.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def test_replay_12_14_subagent_loop_disables_only_that_agent_for_30_minutes():
    rec = incident_72()
    d, run = box()
    open(os.path.join(d, "msg.txt"), "w").write(rec["last_refusal"])
    agent = dict(rec["input"])
    agent.pop("transcript_path", None)
    main = {"hook_event_name": "Stop", "session_id": rec["session"]}
    assert run(agent)[0] == 2                                  # the first refusal stands
    assert run(agent)[0] == 0                                  # the identical second: the loop breaks
    keys = dis(d)
    assert list(keys) == ["plan_check.py@" + rec["agent"]], keys
    assert keys["plan_check.py@" + rec["agent"]]["expires"] > keys["plan_check.py@" + rec["agent"]]["time"]
    rc, err = run(agent)
    assert rc == 0 and "disabled" in err                       # that agent no longer runs it
    assert run(main)[0] == 2                                   # the main session still has its check
    assert run(dict(agent, agent_id="a1111111111111111"))[0] == 2      # another agent too
    k = "plan_check.py@" + rec["agent"]
    keys[k]["expires"] = "2000-01-01T00:00:00+00:00"           # 30 minutes later
    json.dump(keys, open(os.path.join(d, "disabled.json"), "w"))
    assert run(agent)[0] == 2                                  # back on for the agent
    assert dis(d) == {}
    lines = open(os.path.join(d, "notices.pending")).read().splitlines()
    assert len(lines) == 1 and "plan_check.py" in lines[0] and rec["agent"] in lines[0] and "back on" in lines[0]
    run(agent)
    assert len(open(os.path.join(d, "notices.pending")).read().splitlines()) == 1     # one line only


def test_main_session_loop_is_scoped_to_main():
    d, run = box()
    open(os.path.join(d, "msg.txt"), "w").write("held reports, no holder")
    main = {"hook_event_name": "Stop", "session_id": "s"}
    assert run(main)[0] == 2 and run(main)[0] == 0
    assert list(dis(d)) == ["plan_check.py@main"]
    assert run({"hook_event_name": "SubagentStop", "session_id": "s", "agent_id": "a2222222222222222"})[0] == 2


def test_manual_disable_stays_global_and_without_expiry():
    d, run = box()
    open(os.path.join(d, "msg.txt"), "w").write("x")
    json.dump({"plan_check.py": {"why": "Joaquin: off while rebuilt", "time": "2026-12-17T22:38:30+00:00"}},
              open(os.path.join(d, "disabled.json"), "w"))
    assert run({"hook_event_name": "Stop", "session_id": "s"})[0] == 0
    assert run({"hook_event_name": "SubagentStop", "session_id": "s", "agent_id": "a3333333333333333"})[0] == 0
    assert "plan_check.py" in dis(d) and not os.path.exists(os.path.join(d, "notices.pending"))
