"""brief_guard notes (never refuses) a talk brief that does not name /home/joaquin/previous_presentations/ (2026-12-11:
a talk brief went to the weekly-deck style and he rejected the deck)."""
import _tmpdir  # noqa: F401
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
import brief_guard as bg  # noqa: E402

BRIEF = "/tmp/claude-1000/-home-joaquin-work-FA/71602535-0955-42ad-a58f-23dc320798dc/scratchpad/brief_talk.txt"
TEXT = open(BRIEF).read() if os.path.exists(BRIEF) else "Build the talk deck with slides for the students."


def test_talk_without_previous_presentations_gets_note():
    assert len(bg.talk_check(TEXT)) == 1


def test_talk_naming_previous_presentations_gets_none():
    assert bg.talk_check(TEXT + "\nModel: /home/joaquin/previous_presentations/") == []
