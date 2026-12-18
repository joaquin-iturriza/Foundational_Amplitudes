"""QUOTE_RE finds a short quote ("Yes, build a to e", 17 chars) and a long one; a short reply was missed at {20,}."""
import _tmpdir  # noqa: F401
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import plan  # noqa: E402


def test_short_and_long_quotes():
    long_q = "You were asked many times to set up things in a way to make the setup work, but you just keep ignoring what I ask from you"
    assert plan.quoted('a "Yes, build a to e" b "%s"' % long_q) == ["Yes, build a to e", long_q]
