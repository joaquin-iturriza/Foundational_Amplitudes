"""D857 (3): a claim to Joaquin of which figures he has is checked against the send record (stop_conditions.sent_claims).
Replays the real claims of 2026-11-21 19:06, 2026-11-24 05:57 and 20:10 (all true: they pass) and the same lines with
the facts reversed (they refuse)."""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".claude", "hooks"))
import stop_conditions as sc  # noqa: E402

LIST_0557 = ("Joaquin, of the figures that check lists:\n"
             "- **Already sent to you:** zng4g_ftnoset_b128.png (version 2, three seeds), zng4g_onesetting_b2048.png "
             "(the one-setting-at-a-time result) and zng4g_r3_b128.png (the batch-128 learning-rate window).\n"
             "- **Not sent yet:** v4_het_noise_scale.png.")
D539_2010 = "Joaquin, `d539.png` isn't attached again: it's the stage-A figure I already sent earlier today, unchanged."
PARENT_1906 = ("Joaquin, two notes.\n- **`parent_rerun_check.png`, not resent:** this is the TF32 rerun figure you "
               "already have.")


def say(text):
    return [{"type": "user", "uuid": "u1", "message": {"content": "status?"}},
            {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}]


def world(tmp_path, sent):
    """A send record holding `sent` (name -> bytes written to disk and recorded) and an empty transcript."""
    import hashlib
    lines = []
    for n, b in sent.items():
        f = tmp_path / n
        f.write_bytes(b)
        lines.append("%s %s 1795562973 - - - %s" % (hashlib.sha1(b).hexdigest(), n, f))
    (tmp_path / "sent").write_text("\n".join(lines) + "\n")
    (tmp_path / "t.jsonl").write_text("")
    return dict(state=str(tmp_path / "sent"), transcripts=[str(tmp_path / "t.jsonl")])


def test_true_claims_pass(tmp_path):
    w = world(tmp_path, {n: b"x" for n in ("zng4g_ftnoset_b128.png", "zng4g_onesetting_b2048.png", "zng4g_r3_b128.png",
                                            "d539.png", "parent_rerun_check.png")})
    for text in (LIST_0557, D539_2010, PARENT_1906):
        assert sc.sent_claims({}, records=say(text), **w) == ([], []), text


def test_has_it_but_never_sent_refuses(tmp_path):
    w = world(tmp_path, {"zng4g_ftnoset_b128.png": b"x", "zng4g_onesetting_b2048.png": b"x"})
    bad, _ = sc.sent_claims({}, records=say(LIST_0557), **w)
    assert len(bad) == 1 and bad[0].startswith("zng4g_r3_b128.png: the message says he has it")


def test_not_sent_but_these_bytes_were_refuses(tmp_path):
    names = ("zng4g_ftnoset_b128.png", "zng4g_onesetting_b2048.png", "zng4g_r3_b128.png", "v4_het_noise_scale.png")
    w = world(tmp_path, {n: b"x" for n in names})
    bad, _ = sc.sent_claims({}, records=say(LIST_0557), **w)
    assert len(bad) == 1 and bad[0].startswith("v4_het_noise_scale.png: the message says it was not sent")


def test_not_sent_after_a_redraw_passes(tmp_path):
    names = ("zng4g_ftnoset_b128.png", "zng4g_onesetting_b2048.png", "zng4g_r3_b128.png", "v4_het_noise_scale.png")
    w = world(tmp_path, {n: b"x" for n in names})
    (tmp_path / "v4_het_noise_scale.png").write_bytes(b"redrawn")      # the version on disk was never sent
    assert sc.sent_claims({}, records=say(LIST_0557), **w) == ([], [])


def test_sent_before_the_record_counts_from_the_transcript(tmp_path):
    w = world(tmp_path, {})
    send = {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "SendUserFile",
                                                          "input": {"files": ["/a/figs/d539.png"]}}]}}
    (tmp_path / "t.jsonl").write_text(json.dumps(send) + "\n")
    assert sc.sent_claims({}, records=say(D539_2010), **w) == ([], [])


def test_agents_and_unclaimed_lines_pass(tmp_path):
    w = world(tmp_path, {})
    assert sc.sent_claims({"agent_id": "a1"}, records=say(LIST_0557), **w) == ([], [])
    assert sc.sent_claims({}, records=say("Joaquin, the new figure is zng_new.png."), **w) == ([], [])


def test_reviewer_cases_pass(tmp_path):
    """The repo-reviewer's 2026-12-13 false refusals: 'not sent again', a bare 'you have' / 'were sent', a .png in
    another clause, a name sent from two paths."""
    w = world(tmp_path, {"zng_collab_lnratio_prelim.png": b"x", "a.png": b"x"})
    for text in ("Joaquin, zng_collab_lnratio_prelim.png is not sent again: unchanged since yesterday.",
                 "Joaquin, if you have time, look at qn_new_draft.png when it lands.",
                 "Joaquin, the jobs were sent to CC; they write qn_loss_new.png.",
                 "Joaquin, a.png was sent earlier; b.png, its follow-up, goes next turn."):
        assert sc.sent_claims({}, records=say(text), **w) == ([], []), text
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "a.png").write_bytes(b"y")
    with open(w["state"], "a") as f:
        f.write("%s a.png 1795562999 - - - %s\n" % ("0" * 40, tmp_path / "other" / "a.png"))
    (tmp_path / "other" / "a.png").write_bytes(b"x")
    import hashlib
    lines = open(w["state"]).read().replace("0" * 40, hashlib.sha1(b"x").hexdigest())
    open(w["state"], "w").write(lines)
    assert sc.sent_claims({}, records=say("Joaquin, the new a.png is not sent yet."), **w) == ([], [])


def test_read_before_send_in_the_transcript_counts(tmp_path):
    w = world(tmp_path, {})
    read = {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Read",
                                                          "input": {"file_path": "/a/figs/d539.png"}}]}}
    send = {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "SendUserFile",
                                                          "input": {"files": ["/a/figs/d539.png"]}}]}}
    (tmp_path / "t.jsonl").write_text(json.dumps(read) + "\n" + json.dumps(send) + "\n")
    assert sc.sent_claims({}, records=say(D539_2010), **w) == ([], [])


def test_plan_check_refuses_sent_claims():
    """D857 (3) asked for a Stop that refuses; the 2026-12-13 downgrade made it a note (undone 2026-12-14)."""
    import plan_check
    assert "sent_claims" not in plan_check.NOTE_CONDS
