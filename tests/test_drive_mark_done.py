"""mark_done counts DRIVE_DONE written only on the printed MARKED line, never on the echoed command (2026-12-15:
Jean Zay's file quota failed 471 s4bft marks that a substring read as written, so prune.py never pruned them)."""
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sweep"))
import drive  # noqa: E402

ECHO = "  run jeanzay:/w/FA $ %s\n" % drive.mark_cmd("s4bft_x")


class SW:
    name = "s4bft_x"

    def __init__(self):
        self.st, self.saved = {}, 0

    def trials(self):
        return [{"site": "jeanzay"}]

    def save(self):
        self.saved += 1


def run(out, monkeypatch):
    monkeypatch.setattr(drive, "site", lambda *a, **k: out)
    monkeypatch.setattr(drive, "log", lambda *a: None)
    sw = SW()
    drive.mark_done(sw, types.SimpleNamespace(dry_run=False))
    return sw.st.get("done_marked", False)


def test_quota_failure_is_not_marked(monkeypatch):
    out = ECHO + "Traceback (most recent call last):\nOSError: [Errno 122] Disk quota exceeded: '.../DRIVE_DONE'\n"
    assert run(out, monkeypatch) is False


def test_written_is_marked(monkeypatch):
    assert run(ECHO + "MARKED\n", monkeypatch) is True


def test_requeued_search_is_marked_again(tmp_path, monkeypatch):
    """a done-marked search whose trials went back to retry loses its mark on load, so it is marked when it ends"""
    sw = drive.Sweep.__new__(drive.Sweep)
    sw.st = {"done_marked": True, "trials": {"0": {"status": "retry"}}}
    sw.n_trials = 1
    sw.drop_stale_mark(types.SimpleNamespace(dry_run=True))
    assert "done_marked" not in sw.st


def test_done_search_keeps_its_mark():
    sw = drive.Sweep.__new__(drive.Sweep)
    sw.st = {"done_marked": True, "trials": {"0": {"status": "observed", "finished": 1}}}
    sw.n_trials = 1
    sw.drop_stale_mark(types.SimpleNamespace(dry_run=True))
    assert sw.st["done_marked"] is True


def test_stale_mark_removed_on_sites(monkeypatch):
    """A search requeued after its mark (done_marked, now not done) takes DRIVE_DONE back on every site; a site that
    does not confirm stays pending (reviewer 2026-12-15: prune.py pruned requeued searches)."""
    calls = []
    outs = {"jeanzay": "  $ %s\nUNMARKED\n" % drive.unmark_cmd("s4bft_x"), "ccin2p3": "  $ %s\nOSError\n" % drive.unmark_cmd("s4bft_x")}
    monkeypatch.setattr(drive, "site", lambda *a, **k: calls.append(a[1]) or outs[a[1]])
    monkeypatch.setattr(drive, "log", lambda *a: None)
    sw = drive.Sweep.__new__(drive.Sweep)
    sw.name, sw.n_trials, sw.saved = "s4bft_x", 2, 0
    sw.st = {"done_marked": True, "trials": {"0": {"status": "observed", "site": "jeanzay"},
                                             "1": {"status": "retry", "site": "ccin2p3"}}}
    sw.save = lambda: None
    sw.drop_stale_mark(types.SimpleNamespace(dry_run=False))
    assert "done_marked" not in sw.st and sorted(calls) == ["ccin2p3", "jeanzay"]
    assert sw.st["unmark_pending"] == ["ccin2p3"]
