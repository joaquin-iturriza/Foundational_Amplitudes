import importlib.util, os
p = os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks", "context_guard.py")
sp = importlib.util.spec_from_file_location("context_guard", p); cg = importlib.util.module_from_spec(sp); sp.loader.exec_module(cg)


def test_one_line_when_unchanged(tmp_path):
    f = str(tmp_path / "listed")
    items = ["a decision of Joaquin's with no site decide: \"%s\"" % ("x" * 3000)] * 4   # ~12 KB like today's state
    first = cg.post_text(items, f)
    assert len(first) > 10000
    for _ in range(5):
        again = cg.post_text(items, f)
        assert len(again.encode()) <= 300 and "4 items pending; listed at" in again
    assert len(cg.post_text(items + ["new"], f)) > 10000      # set changed: full list again


def test_live_items_drops_cached_unmapped(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, ".claude/hooks")
    import context_guard as g
    monkeypatch.setattr(g, "checked_items", lambda: ["a message of Joaquin's on no plan step, x", "model item"])
    monkeypatch.setattr(g, "unmapped_lines", lambda p: [])
    assert g.live_items("p") == ["model item"]
