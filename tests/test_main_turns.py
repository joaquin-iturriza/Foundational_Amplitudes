"""tools/main_turns.py: the Bash classifier of the main session's calls (cases from its hand check)."""
import _tmpdir  # noqa: F401  (temp files under one dir removed at exit)
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import main_turns as m

CASES = [('site ack E1 --note "a; rm x > y.txt"', "orchestration"),        # quoted text is not run
         ('grep -ln "x" a 2>/dev/null', "read"),                              # ln as a flag, not a command
         ('python3 tools/plan.py brief x --add "y" > $S/b.txt', "orchestration"),
         ('python3 $S/tokens_since.py 1', "read"),                            # scratchpad counter
         ("python3 -c \"import json;s=json.load(open('.claude/settings.json'))\"", "read"),
         ("python3 - <<'EOF'\np='x'; open(p,'w').write('1')\nEOF", "inline"),
         ("python3 - <<'EOF'\nprint(open('x').read())\nEOF", "read"),
         ('git commit -m "x" -- plan/plan.yaml', "orchestration"),
         ('git commit -m "x" -- tools/a.py', "inline"),
         ('cp a b && sed -n 1p a', "inline"),
         ('site item set FA x', "orchestration"),
         ('python3 tools/usage_report.py --all', "inline"),
         ('python3 tools/usage_windows.py --help', "read"),
         ('site submit --item x ccin2p3 FA job.sh', "inline")]


def test_bash_kind():
    bad = [(c, w, m.bash_kind(c)) for c, w in CASES if m.bash_kind(c) != w]
    assert not bad, bad


def test_triggers():
    assert m.trigger_of("Stop hook feedback: x", None, {}) == "stop_hook"
    assert m.trigger_of("<task-notification>\n<task-id>a0123456789abcdef</task-id>", None, {}) == "agent_done"
    assert m.trigger_of("<task-notification>\n<task-id>bx</task-id>\n<tool-use-id>toolu_1</tool-use-id>", None,
                        {"toolu_1": "site events --wait --project FA"}) == "waiter"
    assert m.trigger_of("Another Claude session sent a message: <agent-message from=\"a1\">", {"kind": "peer"}, {}) == "handback"
    assert m.trigger_of("Yes, go ahead", {"kind": "human"}, {}) == "user"
    # design H12: the rebuild's triggers (a study-worker's report, the batch holder's exit, an outbox release)
    worker = lambda aid: "study-worker" if aid == "a0123456789abcdef" else "mechanical-worker"
    assert m.trigger_of("<task-notification>\n<task-id>a0123456789abcdef</task-id>", None, {}, worker) == "worker_report"
    assert m.trigger_of("<task-notification>\n<task-id>a1111111111111111</task-id>", None, {}, worker) == "agent_done"
    assert m.trigger_of("<task-notification>\n<task-id>bx</task-id>\n<tool-use-id>toolu_2</tool-use-id>", None,
                        {"toolu_2": "python3 tools/batch_timer.py"}) == "holder"


def test_outbox_release_counted(tmp_path):
    import json
    p = tmp_path / "main.jsonl"
    recs = [{"type": "user", "timestamp": "2026-12-18T10:00:00Z", "origin": {"kind": "human"},
             "message": {"content": "how is it going?"}},
            {"type": "attachment", "timestamp": "2026-12-18T10:00:00Z", "attachment": {
                "type": "hook_additional_context", "content": ["OUTBOX: 2 agent report(s) held for the batch are released "
                                                               "into this turn; relay what is new"]}}]
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    segs = m.scan([str(p)])
    assert len(segs) == 1 and segs[0]["trigger"] == "user" and segs[0]["absorbed"]["outbox_release"] == 1, segs


if __name__ == "__main__":
    test_bash_kind()
    test_triggers()
    print("ok")
