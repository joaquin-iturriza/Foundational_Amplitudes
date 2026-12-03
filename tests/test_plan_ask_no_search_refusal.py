"""guardrails (iv): `plan ask` no longer refuses a question for sharing rare words with old messages of Joaquin's.
Replay of 2026-12-03 06:38-06:39: the main session's guardrails question was refused four times for naming no time of
messages such as a 2026-11-14 LaTeX template paste."""
import _tmpdir  # noqa: F401
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import plan  # noqa: E402

ASK_0638 = ("Scope: two settings Joaquin holds. (1) Register the figure read gate in .claude/settings.json (PreToolUse "
            "Read -> dispatch.py send_check.py). (2) CLAUDE.md mistake rule: only a check, test or tool fix with a "
            "replay test counts as the fix, never a rule edit alone. Apply either?")
SEARCHED_0638 = "CLAUDE.md: a change needing a setting I hold goes to me as a concrete diff; no decision covers these"


def test_incident_question_passes_the_ask_checks():
    plan._ask_ok(ASK_0638)
    plan._searched_ok(SEARCHED_0638)
    assert not hasattr(plan, "_said_ok") and not hasattr(plan, "user_said")


def test_a_bare_searched_is_still_refused():
    try:
        plan._searched_ok("none")
    except SystemExit:
        return
    raise AssertionError("an empty --searched passed")
