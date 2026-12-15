"""quota_ack (projects.toml `quota_ack = ["item:site"]`, ~/.local/bin/site_runends.py): a run end of a listed (item, site)
whose log shows Errno 122, or which wrote no log, is acked by the supervisor; a real traceback still opens an event."""
import os, sys
sys.path.insert(0, os.path.expanduser("~/.local/bin"))
import site_runends as S

R = S.rules_of({"quota_ack": ["extrap_explain:jeanzay"]})
def dec(run, item, log): return S.decide_run_end(run, "FAILED", "trial.sh", item, log, R)

def test_quota_acked_traceback_opens():
    q = dec("FA-jeanzay-aa11bb22", "extrap_explain", {"tail": "Traceback (most recent call last):\nOSError: [Errno 122] Disk quota exceeded"})
    assert "ack" in q and "Errno 122" in q["ack"]
    assert "ack" in dec("FA-jeanzay-aa11bb22", "extrap_explain", {})
    t = dec("FA-jeanzay-aa11bb22", "extrap_explain", {"tail": "Traceback (most recent call last):\nValueError: bad"})
    assert "event" in t
    assert "event" in dec("FA-ccin2p3-aa11bb22", "extrap_explain", {"tail": "OSError: [Errno 122] x"})   # other site
    assert "event" in dec("FA-jeanzay-aa11bb22", "other", {"tail": "OSError: [Errno 122] x"})            # other item
