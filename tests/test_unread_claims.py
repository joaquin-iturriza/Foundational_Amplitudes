"""stop_conditions.unread_claims: a note for a number/id in the reply that no tool result of the turn holds."""
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks"))
import stop_conditions as sc  # noqa: E402


def turn(reply, result="val 0.364 at E1234", prompt="status?"):
    return [{"type": "user", "uuid": "u1", "message": {"content": prompt}},
            {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {}}]}},
            {"type": "user", "toolUseResult": {}, "message": {"content": [{"type": "tool_result", "content": result}]}},
            {"type": "assistant", "message": {"content": [{"type": "text", "text": reply}]}}]


def test_unread_noted_read_not():
    _, n = sc.unread_claims({}, records=turn("Joaquin, 0.247 soft and 0.364 hard, E1234 done."))
    assert len(n) == 1 and n[0].split(": ")[2].startswith("0.247 in")


def test_users_own_token_not_noted():
    assert sc.unread_claims({}, records=turn("Joaquin, you said 0.5 and 3x.", prompt="is 0.5 or 3x better?")) == ([], [])


def test_agent_gives_nothing():
    assert sc.unread_claims({"agent_id": "a"}, records=turn("Joaquin, 0.247")) == ([], [])


def test_units_and_ids():
    _, n = sc.unread_claims({}, records=turn("Joaquin, 1.5× and 55 GPU-h, run FA-jz-abcdef12, commit d0dd8f2dd."))
    assert len(n) == 4
