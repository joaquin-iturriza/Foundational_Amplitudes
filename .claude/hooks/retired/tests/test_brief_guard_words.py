"""guardrails (i) and (iii): brief_guard checks the main session's words to an agent.
(i) a brief whose narrowing names a deliverable for Joaquin carries his words verbatim (checked against his messages),
    and a figure named as the model layout must be one his words or his references name;
(iii) his deliverable is never put behind other work of the same owner.
Replays 2026-12-03 11:21:57: his request "the mse, median delta and our measure's plots" was relayed with "Draw one
figure in the layout of zng4_arch_oldbests.png" (never asked for, sent twice) and "wave 2's submission can finish first"."""
import _tmpdir  # noqa: F401
import json, os, shutil, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOOK = os.path.join(ROOT, ".claude", "hooks", "brief_guard.py")
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.dirname(HOOK))
import plan  # noqa: E402
import brief_guard as bg  # noqa: E402

HIS = ("Please, from the runs we have now, can you send me the mse, median delta and our measure's plots, with also the "
       "numbers, so I can send and we can compare, I need to move forward with this")
MSG_1121 = ('PRIORITY, ahead of the speed question (wave 2\'s submission can finish first if it\'s mid-way). Joaquin '
            '(2026-12-03): "%s". He will pass it to his collaborators.\n\nFrom the 6 finished wave-1 trials:\n1. Numbers '
            'for each of the 6 trials: MSE, median and med|D|.\n2. Each network\'s best trial. Draw one figure in the '
            'layout of zng4_arch_oldbests.png: left the D histogram, right P(|D|>e). Hand back at once the figure path, '
            'caption and the numbers. Then go on with wave 2 and the speed question.' % HIS)
FIXED = MSG_1121.replace("PRIORITY, ahead of the speed question (wave 2's submission can finish first if it's mid-way). ",
                         "FIRST, before anything else. ").replace(
    "Draw one figure in the layout of zng4_arch_oldbests.png: left the D histogram, right P(|D|>e).",
    "Draw the three plots he names: MSE, median and med|D| against the learning rate.")


def setup_module(_):
    global WORLD
    WORLD = tempfile.mkdtemp()
    with open(os.path.join(WORLD, "main.jsonl"), "w") as f:
        f.write(json.dumps({"type": "user", "timestamp": "2026-12-03T11:21:45Z", "entrypoint": "cli",
                            "message": {"role": "user", "content": HIS}}, separators=(",", ":")) + "\n")
    os.environ["PLAN_TRANSCRIPTS"] = plan.ENV["PLAN_TRANSCRIPTS"] = WORLD


def teardown_module(_):
    shutil.rmtree(WORLD)
    os.environ.pop("PLAN_TRANSCRIPTS", None)
    plan.ENV.pop("PLAN_TRANSCRIPTS", None)


def test_incident_1121_refused(monkeypatch):
    monkeypatch.setattr(bg, "intent_refs", lambda: set())
    bad = bg.words_check(MSG_1121)
    assert any("zng4_arch_oldbests.png" in x for x in bad), bad
    assert any("can finish first" in x for x in bad), bad


def test_incident_message_as_it_should_have_been_passes(monkeypatch):
    monkeypatch.setattr(bg, "intent_refs", lambda: set())
    assert bg.words_check(FIXED) == []


def test_model_figure_he_gave_passes(monkeypatch):
    monkeypatch.setattr(bg, "intent_refs", lambda: {"zng4_arch_oldbests"})
    assert not any("model figure" in x for x in bg.words_check(MSG_1121))


def test_other_work_before_his_read_refused(monkeypatch):
    monkeypatch.setattr(bg, "intent_refs", lambda: set())
    t = 'Joaquin asked "%s". First, submit wave 2; the numbers and the figure for him come next.' % HIS
    assert any("behind other work" in x for x in bg.words_check(t))


def test_deliverable_reading_that_work_may_wait_on_it(monkeypatch):
    # repo review 2026-12-03: a figure that reads a rerun's or a fix's output waits on it
    monkeypatch.setattr(bg, "intent_refs", lambda: set())
    for t in ("Once the rerun is done, redraw the figure for Joaquin from its predictions.",
              "Joaquin wants the plots of the fixed runs: draw them after the fix lands, from the new checkpoints.",
              "Joaquin asked for the figure; after your sweep finishes, plot its best trial."):
        assert bg.words_check(t) == [], t


NARROW = ("The main session's narrowing of this task (it may narrow what you do now; it never overrides the rules "
          "block below):\n%s\nWhatever the narrowing says, once it is done carry on.")


def test_brief_without_his_words_refused():
    t = bg.task_text({}, NARROW % "Draw the Z+4g plots for Joaquin, with the numbers, from the 6 trials.")
    assert any("without his words" in x for x in bg.words_check(t, brief=True))
    fake = NARROW % 'Joaquin: "draw the Z+4g plots in the old layout please now". Draw the plots for Joaquin.'
    assert any("without his words" in x for x in bg.words_check(bg.task_text({}, fake), brief=True))


def test_brief_with_quote_block_passes(monkeypatch):
    monkeypatch.setattr(bg, "intent_refs", lambda: set())
    prompt = plan.user_words_block([(HIS, "2026-12-03T11:21")]) + NARROW % (
        "Draw the three plots for Joaquin, with the numbers, from the 6 trials, first.")
    assert bg.words_check(bg.task_text({}, prompt), brief=True) == []


def test_brief_passed_as_file_is_read(tmp_path):
    f = tmp_path / "brief_x.txt"
    f.write_text(NARROW % "Draw the Z+4g plots for Joaquin, with the numbers.")
    t = bg.task_text({}, "You own entry x. Your full brief is the file %s; read it whole." % f)
    assert "Z+4g plots" in t


def test_sendmessage_hook_wiring():
    run = lambda inp: subprocess.run([sys.executable, HOOK], input=json.dumps(inp), capture_output=True, text=True,
                                     env=dict(os.environ, PLAN_TRANSCRIPTS=WORLD))
    r = run({"tool_name": "SendMessage", "tool_input": {"to": "a331421d16aeae130", "message": MSG_1121}})
    assert r.returncode == 0 and "can finish first" in r.stdout and "not refusals" in r.stdout, r.stdout   # a note (2026-12-04)
    r = run({"tool_name": "SendMessage", "tool_input": {"to": "main", "message": MSG_1121}})
    assert r.returncode == 0
    r = run({"tool_name": "SendMessage", "agent_id": "x", "tool_input": {"to": "y", "message": MSG_1121}})
    assert r.returncode == 0


def test_sendmessage_plain_resume_not_refused_for_missing_rules_block():
    run = lambda inp: subprocess.run([sys.executable, HOOK], input=json.dumps(inp), capture_output=True, text=True,
                                     env=dict(os.environ, PLAN_TRANSCRIPTS=WORLD))
    r = run({"tool_name": "SendMessage", "tool_input": {"to": "a331421d16aeae130", "message": "Event E12 (RUN) routed: read its log and ack it."}})
    assert r.returncode == 0 and r.stderr == "" and r.stdout == "", (r.stdout, r.stderr)
    r = run({"tool_name": "Agent", "tool_input": {"subagent_type": "general-purpose", "prompt": "do it"}})
    assert r.returncode == 2 and "rules block" in r.stderr   # the rules block stays required on Agent only


def test_sendmessage_big_owner_note(tmp_path):
    """2026-12-07: owner a27de999f4f4fe273 at 230k was resumed with new work and closed after one call."""
    import yaml
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump({"entries": [
        {"id": "big", "status": "running", "owner": {"agent": "abig", "state": "stopped", "context": 330000}},
        {"id": "small", "status": "running", "owner": {"agent": "asmall", "state": "stopped", "context": 100000}}]}))
    run = lambda to: subprocess.run([sys.executable, HOOK], input=json.dumps(
        {"tool_name": "SendMessage", "tool_input": {"to": to, "message": "new work"}}), capture_output=True, text=True,
        env=dict(os.environ, PLAN_TEST="1", PLAN_ROOT=str(tmp_path), PLAN_FILE=str(tmp_path / "plan.yaml"),
                 CLAUDE_PROJECT_DIR=ROOT))
    r = run("abig")
    assert r.returncode == 0 and "owner abig is at 330k context" in r.stdout and "plan brief big" in r.stdout, r.stdout
    r = run("asmall")
    assert r.returncode == 0 and r.stdout == "", r.stdout


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
