import importlib.machinery, importlib.util, os, subprocess, time

import pytest


def _site():
    ld = importlib.machinery.SourceFileLoader("site_tool", os.path.expanduser("~/.local/bin/site"))
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader("site_tool", ld))
    ld.exec_module(m)
    return m


def test_hung_pass_ends():
    m = _site()
    # a stub ssh whose stub that blocks past the watchdog
    hang = lambda: subprocess.run(["bash", "-c", "sleep 30 & sleep 30"], stdout=subprocess.PIPE, timeout=100)
    t = time.time()
    with pytest.raises(TimeoutError):
        m._bounded_pass(hang, limit=2)
    assert time.time() - t < 10
