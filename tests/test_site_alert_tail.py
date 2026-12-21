"""alert_tail (~/.local/bin/site): E37195's shape, a TimeoutExpired message whose tail was a base64 payload."""
import importlib.machinery, importlib.util, os


def test_timeout_alert_readable():
    ld = importlib.machinery.SourceFileLoader("site_tool", os.path.expanduser("~/.local/bin/site"))
    s = importlib.util.module_from_spec(importlib.util.spec_from_loader("site_tool", ld)); ld.exec_module(s)
    s.cfg_sites = lambda: {"sites": {"jeanzay": {}, "lxplus": {}}}
    payload = "RtOV2RroLvq3PZfIKhMN5FA6WEPnS+Mx" * 20
    out = ("Traceback (most recent call last):\nsubprocess.TimeoutExpired: Command '['ssh', 'jz', 'echo %s | base64 -d "
           ">> $HOME/.ccorch/cmd.e30c1cb4ff.b64']' timed out after 60 seconds\n" % payload)
    t = s.alert_tail("timeout 300 site --timeout 1190 run --recurring --item '*' jeanzay FA -- python x.py", out)
    assert "relay/ssh call to jeanzay timed out after 60 s" in t and "RtOV2" not in t
