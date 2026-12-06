import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks"))
import submit_guard as sg  # noqa: E402

BT = "`"
CASES = [
    # the 2026-12-06 shape: prose quoting a command in backticks inside --state "..."
    ('python3 tools/plan.py handoff loop_r --state "ran ' + BT + "GLOBS='a*.txt' STEP=15 bash m5_submit.sh jeanzay" + BT + ' for step 15"', True),
    ("python3 tools/plan.py handoff loop_r --state 'ran " + BT + "bash x.sh" + BT + " ok'", False),
    ("cat <<'E'\nran " + BT + "bash x.sh" + BT + "\nE\necho done", False),
    ('echo "now: $(date)" && x=$(echo "a b")', False),
    ('echo "ran \\' + BT + "bash x.sh\\" + BT + '"', False),
    ('echo "ok" ' + BT + "date" + BT, False),  # a plain backtick outside quotes is the author's own substitution
]


def test_cases():
    for cmd, bad in CASES:
        assert bool(sg.problems({"tool_input": {"command": cmd}}) and sg.backtick_check(cmd)) == bad, cmd
        assert sg.backtick_in_dq(cmd) == bad, cmd
