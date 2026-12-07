import json, os, sys

HOOKS = os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks")
sys.path.insert(0, HOOKS)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import send_check  # noqa: E402
import stop_conditions as sc  # noqa: E402
import plan  # noqa: E402

CAP = 'Two-loop histograms.\nAsked again: "please send the two loop histograms again"'


def resent_fig(tmp_path, monkeypatch):
    monkeypatch.setattr(send_check, "SENT_STATE", str(tmp_path / "sent"))
    monkeypatch.setattr(send_check, "ROOT", str(tmp_path))
    tmp_path = tmp_path / "analysis"           # scoped(): only figures under analysis/talks/docs are linted
    tmp_path.mkdir()
    (tmp_path / "h.png").write_text("x")
    (tmp_path / "h.legend.txt").write_text("# producer: s.py a\ntrue\npred\n# data: h1\n")
    f = str(tmp_path / "h.png")
    send_check.record_sent([f], str(tmp_path))
    return f


def transcript(tmp_path, text):
    p = tmp_path / "t.jsonl"
    p.write_text(json.dumps({"type": "user", "message": {"content": text}}) + "\n" + json.dumps(
        {"type": "user", "message": {"content": [{"type": "tool_result", "content": "x"}]}}) + "\n")
    return str(p)


def test_unchanged_resend_is_refused(tmp_path, monkeypatch):
    f = resent_fig(tmp_path, monkeypatch)
    monkeypatch.setattr(send_check, "_asked_again_ok", lambda ti: False)
    monkeypatch.setattr(send_check, "NOTES", [])
    ev = {"tool_input": {"files": [f], "caption": "Two-loop histograms."}, "transcript_path": transcript(tmp_path, "thanks")}
    assert send_check.evaluate(ev, [], str(tmp_path / "analysis")) == 2


def test_resend_allowed_by_his_last_message(tmp_path, monkeypatch):
    f = resent_fig(tmp_path, monkeypatch)
    monkeypatch.setattr(send_check, "_asked_again_ok", lambda ti: False)
    for said in ("Can you also send again the figures about the PID vs Quantum numbers?", "please send h now"):
        monkeypatch.setattr(send_check, "NOTES", [])
        ev = {"tool_input": {"files": [f], "caption": "x"}, "transcript_path": transcript(tmp_path, said)}
        assert send_check.evaluate(ev, [], str(tmp_path / "analysis")) == 0, said


def test_resend_with_valid_asked_again_passes(tmp_path, monkeypatch):
    f = resent_fig(tmp_path, monkeypatch)
    monkeypatch.setattr(plan, "said_minute", lambda q: "2026-12-06T04:06")
    monkeypatch.setattr(send_check, "NOTES", [])
    ti = {"files": [f], "caption": CAP}
    assert send_check._asked_again_ok(ti)
    assert send_check.evaluate({"tool_input": ti}, [], str(tmp_path / "analysis")) == 0


def test_asked_again_quote_he_never_typed_fails(monkeypatch):
    monkeypatch.setattr(plan, "said_minute", lambda q: None)
    assert not send_check._asked_again_ok({"caption": CAP})


def bash(cmd):
    return {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": cmd}}]}}


BOUNDARY = {"type": "system", "subtype": "compact_boundary"}
SAY = {"type": "assistant", "message": {"content": [{"type": "text", "text": "Joaquin, status."}]}}


def test_first_message_after_compaction_without_reads_refused():
    recs = [bash("site digest"), BOUNDARY, bash("site decisions"), SAY]   # the digest before the boundary does not count
    out, _ = sc.post_compact_reads({"transcript_path": ""}, records=recs)
    assert out and "site digest" in out[0] and "plan next" in out[0] and "site decisions" not in out[0]


def test_first_message_after_compaction_with_reads_passes():
    recs = [BOUNDARY, bash("site digest --project FA"), bash("python3 tools/plan.py next"), bash("site decisions --project FA"), SAY]
    assert sc.post_compact_reads({}, records=recs) == ([], [])


def test_no_message_or_no_boundary_passes():
    assert sc.post_compact_reads({}, records=[BOUNDARY, bash("ls")]) == ([], [])
    assert sc.post_compact_reads({}, records=[SAY]) == ([], [])
