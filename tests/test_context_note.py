import importlib.util, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks"))
spec = importlib.util.spec_from_file_location("context_note", os.path.join(sys.path[0], "context_note.py"))
cn = importlib.util.module_from_spec(spec); spec.loader.exec_module(cn)


def test_worker_note_once_per_step(tmp_path, monkeypatch):
    monkeypatch.setattr(cn, "STATE", str(tmp_path))
    inp = {"agent_id": "abc", "transcript_path": "/x/s1.jsonl"}
    assert cn.transcript(inp) == "/x/s1/subagents/agent-abc.jsonl"
    assert cn.note(inp, 299000) is None
    assert "STUDIES.md section" in cn.note(inp, 301000)
    assert cn.note(inp, 320000) is None          # same 50k step: no repeat
    assert cn.note(inp, 352000) is not None


def test_main_session_note_before_compaction(tmp_path, monkeypatch):
    monkeypatch.setattr(cn, "STATE", str(tmp_path))
    monkeypatch.setattr(cn, "window_tokens", lambda: 500000)
    inp = {"session_id": "m", "transcript_path": "/x/m.jsonl"}
    assert cn.note(inp, 430000) is None
    assert "auto-compaction at 500k" in cn.note(inp, 445000)
