"""site run --job: a second call while the first job is still queued (registry row in flight) submits nothing."""
import importlib.machinery, importlib.util, os, types

def _site():
    ld = importlib.machinery.SourceFileLoader("site_tool", os.path.expanduser("~/.local/bin/site"))
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader("site_tool", ld)); ld.exec_module(m); return m

def test_second_call_does_not_resubmit(monkeypatch, capsys):
    s = _site(); rows = []; sbatches = []
    def fake_ssh(sc, remote, timeout=0):
        # the site's squeue view lags: it shows nothing; only the call's own no-submit flag can stop a resubmission
        if "[ -z \"$got\" ] && [ 0 = 0 ] && [ 0 = 0 ]; }" in remote:
            sbatches.append(1); rows.append(("r1", "123"))
            return 0, "CCJ_SUBMITTED 123\n"
        return 0, ""
    monkeypatch.setattr(s, "run_ssh", fake_ssh)
    monkeypatch.setattr(s, "ccj_inflight", lambda p, st, k: rows[0] if rows else None)
    monkeypatch.setattr(s, "ledger_on", lambda p: False)
    a = types.SimpleNamespace(project="P", site="x", timeout=60, recurring=False, item=[])
    sc = {"scheduler": "slurm", "root": "/r"}
    monkeypatch.setattr(s, "site_flags", lambda *x: []); monkeypatch.setattr(s, "merge_site", lambda *x: {})
    assert s.run_as_job(a, sc, {}, "true", "true") == s.JOB_NONE
    assert s.run_as_job(a, sc, {}, "true", "true") == s.JOB_NONE
    assert len(sbatches) == 1
    assert "still in flight" in capsys.readouterr().out


def test_job_without_item_is_registered(monkeypatch):
    """2026-12-19: a --job with no --item (or '*') got no registry row, so a rerun could not see it in flight."""
    s = _site(); ins = []
    class C:
        def execute(self, q, p=()): ins.append(p) if q.startswith("INSERT") else None; return []
        def commit(self): pass
    monkeypatch.setattr(s, "run_ssh", lambda sc, r, timeout=0: (0, "CCJ_SUBMITTED 77\n"))
    monkeypatch.setattr(s, "ccj_inflight", lambda p, st, k: None); monkeypatch.setattr(s, "ldb", lambda: C())
    monkeypatch.setattr(s, "ledger_on", lambda p: True)
    monkeypatch.setattr(s, "site_flags", lambda *x: []); monkeypatch.setattr(s, "merge_site", lambda *x: {})
    sc = {"scheduler": "slurm", "root": "/r"}
    for item in ([], ["*"], ["st"]):
        ins.clear()
        a = types.SimpleNamespace(project="P", site="x", timeout=60, recurring=False, item=item)
        s.run_as_job(a, sc, {}, "true", "true")
        assert len(ins) == 1 and ins[0][4] == "77" and ins[0][9] == (item[0] if item and item[0] != "*" else "*")
