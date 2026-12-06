"""An ask for a go naming only GPU-h below 100 gets a note (D824/D825); 150 GPU-h or no GPU-h gets none."""
import _tmpdir  # noqa: F401
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import plan  # noqa: E402


def test_under_limit_note():
    assert "D824/D825" in plan.ask_under_limit_note("Go to submit the searches, about 56 GPU-h?")
    assert not plan.ask_under_limit_note("Go to submit the searches, about 150 GPU-h?")
    assert not plan.ask_under_limit_note("Which data should the run use?")
