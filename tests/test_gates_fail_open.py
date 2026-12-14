"""agent_redesign part 1 (2026-12-13): a guard that crashes lets the call through with an incident (a crash is not a
fact), while its checks that read a fact still refuse."""
import _tmpdir  # noqa: F401
import importlib, os, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
import submit_guard as g  # noqa: E402

SUB = "site submit ccin2p3 FA scripts/job_probe.sh --item agent_redesign --est-gpu-hours 0.2"


def _env(monkeypatch):
    importlib.reload(g)                 # other test files replace g.design and g.data at module level
    hd = tempfile.mkdtemp()
    monkeypatch.setenv("SUBMIT_TEST", "1")
    monkeypatch.setenv("SUBMIT_SITE", "true")
    monkeypatch.setenv("SUBMIT_HOOKS_DIR", hd)
    return hd


def test_crashing_check_fails_open(monkeypatch):
    """I-2b02a95f (2026-12-05): a check that raised on a submission refused it; now it passes with an incident."""
    hd = _env(monkeypatch)
    monkeypatch.setenv("SUBMIT_ONLY", "data")
    monkeypatch.setattr(g, "data", lambda segs: 1 / 0)
    g.NOTES.clear()
    assert g.problems({"tool_input": {"command": SUB}}) == []
    assert any("crashed and let this call through" in n for n in g.NOTES)
    rec = open(os.path.join(hd, "incidents.jsonl")).read()
    assert "crashed and failed open" in rec and "ZeroDivisionError" in rec
    g.problems({"tool_input": {"command": SUB}})          # the same crash: one incident a day
    assert open(os.path.join(hd, "incidents.jsonl")).read().count("crashed and failed open") == 1


def test_broken_plan_fails_open_on_design(monkeypatch):
    """a broken plan.yaml (I-db9f10e4, 2026-12-04) refused every submission's design check; now it passes."""
    _env(monkeypatch)

    def broken():
        raise SystemExit("plan.yaml does not parse")
    monkeypatch.setattr(g, "_plan", broken)
    g.NOTES.clear()
    assert g.design(SUB, {}, [["agent_redesign"]]) == [] and g.NOTES


def test_fact_checks_still_refuse(monkeypatch):
    _env(monkeypatch)
    monkeypatch.setenv("SUBMIT_ONLY", "placement")
    assert g.problems({"tool_input": {"command": "sbatch job.sh"}})               # raw sbatch: still refused
    monkeypatch.setenv("SUBMIT_ONLY", "design")
    assert g.design("python3 tools/plan.py design-pass x", {"agent_type": "general-purpose"}, [])   # verdict caller


def test_reserve_and_spend_registered():
    """3f627e429 (the parallel-refusal unit leak) was merged but only `refund` was registered (settings.json:219):
    PreToolUse reserves, PostToolUse and PostToolUseFailure spend or release."""
    import json
    h = json.load(open(os.path.join(ROOT, ".claude", "settings.json")))["hooks"]
    cmds = lambda ev: [x["command"] for b in h[ev] for x in b["hooks"] if "submit_guard.py" in x["command"]]
    assert [c.split("submit_guard.py")[1].strip() for c in cmds("PreToolUse")] == ["reserve"]
    assert [c.split("submit_guard.py")[1].strip() for c in cmds("PostToolUse")] == ["spend"]
    assert [c.split("submit_guard.py")[1].strip() for c in cmds("PostToolUseFailure")] == ["spend"]


def _git_guard(cmd):
    import json, subprocess
    r = subprocess.run([sys.executable, os.path.join(ROOT, ".claude", "hooks", "git_verify_guard.py")],
                       input=json.dumps({"tool_name": "Bash", "tool_input": {"command": cmd}, "cwd": ROOT}),
                       capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def test_git_guard_reads_facts_not_text():
    """2026-12-13: read-only `git log -S` searches naming GIT_CONFIG or .git/hooks were refused (gate inventory)."""
    gc, gh = "GIT_" + "CONFIG_COUNT", "." + "git/hooks"
    for c in ("git log -S'%s' --oneline -- .claude/hooks" % gc,
              "for f in a b; do git log -S'%s' --format=%%h -- $f; done > /tmp/x" % gh,
              "grep -rn '%s' tools | head > /tmp/y" % gh):
        rc, out = _git_guard(c)
        assert rc == 0 and "a note, not a refusal" in out, (c, out)
    for c in ("%s=1 GIT_CONFIG_KEY_0=core.hooksPath git commit -m x" % gc, 'env "%s=1" git commit -m x' % gc,
              "export %s=1" % gc, "echo x >> %s/pre-commit" % gh, "cp a %s/pre-commit" % gh,
              "sed -i s/a/b/ .git/config", "echo x>.git/config",
              "bash -c 'echo x > %s/pre-commit'" % gh, "eval 'echo x > %s/pre-commit'" % gh,
              "sh -c \"cp a %s/pre-commit\"" % gh):          # nested shells and eval still read (repo-reviewer)
        assert _git_guard(c)[0] == 2, c


def test_md_guard_refuses_a_new_md_in_the_scratchpad_too():
    """b6828ad45 (2026-12-13) spared the scratchpad, against md_guard's own scope (0c1aa7c0d, 2026-07-02: 'not the
    scratchpad') and CLAUDE.md's 'Never create a new .md'; reverted 2026-12-14 (Joaquin: no assurance the weakening
    breaks nothing). A working file there is .txt."""
    import json, subprocess
    run = lambda f: subprocess.run(["bash", os.path.join(ROOT, ".claude", "hooks", "md_guard.sh")], capture_output=True,
                                   text=True, input=json.dumps({"tool_name": "Write", "tool_input": {"file_path": f}})).returncode
    assert run("/tmp/claude-1000/-home-joaquin-work-FA/71602535/scratchpad/gate_inventory.md") == 2
    assert run("/tmp/claude-1000/-home-joaquin-work-FA/71602535/scratchpad/gate_inventory.txt") == 0
    assert run(os.path.join(ROOT, "notes", "zz_new_findings.md")) == 2
