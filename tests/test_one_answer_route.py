"""One route for Joaquin's answers (agent_redesign, 2026-12-14): the main session's bare `site decide FA` covering an
entry with an open ask, and its own parse of plan/plan.yaml, are refused; agents and `plan answer` pass."""
import json, os, subprocess, sys, tempfile
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUARD = os.path.join(ROOT, ".claude", "hooks", "one_answer_guard.py")


def world(open_ask):
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "plan"))
    ask = dict(ask="why does nothing transfer?", at="2026-12-14T10:00:00+00:00")
    if not open_ask:
        ask["answered_at"] = "2026-12-14T11:00:00+00:00"
    e = dict(id="loop_transfer_uudd", title="t", question="q", status="running", next="n", asks=[ask], ask="q", waiting_since=ask["at"])
    yaml.safe_dump({"entries": [e]}, open(os.path.join(d, "plan", "plan.yaml"), "w"))
    open(os.path.join(d, "plan", ".state.json"), "w").write("{}")
    return d


def run(d, cmd, **extra):
    env = dict(os.environ, PLAN_TEST="1", PLAN_ROOT=d)
    inp = dict(tool_name="Bash", tool_input=dict(command=cmd), **extra)
    r = subprocess.run([sys.executable, GUARD], input=json.dumps(inp), capture_output=True, text=True, env=env)
    return r.returncode, r.stderr


DECIDE = 'site decide FA --kind prefer --quote "understand why" --covers loop_transfer_uudd'
YAML = "python3 -c \"import yaml; print(yaml.safe_load(open('plan/plan.yaml')))\""


def test_d760_replay_refused():
    rc, err = run(world(True), DECIDE)
    assert rc == 2 and "plan.py answer loop_transfer_uudd" in err and "why does nothing transfer" in err


def test_no_open_ask_passes():
    assert run(world(False), DECIDE)[0] == 0


def test_plan_answer_passes():
    assert run(world(True), 'python3 tools/plan.py answer loop_transfer_uudd --kind prefer --quote "x"')[0] == 0


def test_agent_passes():
    assert run(world(True), DECIDE, agent_id="a1")[0] == 0


def test_yaml_parse_refused_main_only():
    d = world(True)
    assert run(d, YAML)[0] == 2
    assert run(d, "cat plan/plan.yaml | head")[0] == 2
    assert run(d, "python3 - <<'EOF'\nimport yaml\nyaml.safe_load(open('plan/plan.yaml'))\nEOF")[0] == 2
    assert run(d, YAML, agent_id="a1")[0] == 0


def test_plan_show_passes():
    assert run(world(True), "python3 tools/plan.py show x")[0] == 0


def test_questions_count():
    d = world(True)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plan.py"), "questions", "--count"], capture_output=True,
                       text=True, env=dict(os.environ, PLAN_TEST="1", PLAN_ROOT=d))
    assert r.stdout.strip() == "1", r.stderr
