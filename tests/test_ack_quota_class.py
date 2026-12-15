import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import ack_quota_class as t

EV = """  E1 12-15 21:35 FA       RUN       extrap_explain           FA-jeanzay-aaaa1111 ended FAILED, broke
  E2 12-15 21:35 FA       RUN       extrap_explain           FA-jeanzay-bbbb2222 ended FAILED, broke
  E3 12-15 21:35 FA       RUN       extrap_explain           FA-jeanzay-cccc3333 ended FAILED, broke
  E4 12-15 21:35 FA       RUN       other_item               FA-jeanzay-dddd4444 ended FAILED, broke
"""
LOGS = {"FA-jeanzay-aaaa1111": "OSError: [Errno 122] Disk quota exceeded", "FA-jeanzay-bbbb2222": "no output: the job never wrote a log",
        "FA-jeanzay-cccc3333": "CUDA out of memory"}

def test_acks_only_quota_class(capsys):
    acks = []
    def fake(*c, timeout=0):
        if c[1] == "events": return EV
        if c[1] == "logs": return LOGS[c[2]]
        acks.append(c); return ""
    assert t.run("extrap_explain", "jeanzay", sh=fake) == 2
    assert [a[2] for a in acks] == ["E1", "E2"] and "FA-jeanzay-aaaa1111" in acks[0][4]
    assert "E3 FA-jeanzay-cccc3333 other" in capsys.readouterr().out
