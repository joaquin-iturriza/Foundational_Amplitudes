"""guardrails (vi): the main session's message to Joaquin may state run or job state only after a live read in the same
turn (site runs/poll/logs/status/items or the item's check) naming those runs. Replays 2026-12-03 (UTC):
11:58 "The six runs for n = 1, 2, 3 ... are being set up and submitted now" (nothing submitted; the turn read only the
plan) and 11:34 "The 10 remaining Z+4g runs: being sent; done tonight" beside the promise of plots against n."""
import _tmpdir  # noqa: F401
import json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOOK = os.path.join(ROOT, ".claude", "hooks", "notchecked_check.py")
sys.path.insert(0, os.path.dirname(HOOK))
import notchecked_check as nc  # noqa: E402

MSG_1158 = ("Joaquin, yes. No run under the current setup exists at n = 1, 2 or 3, for either network.\n"
            "The six runs for n = 1, 2, 3 (one per network at each n, at each network's Z+4g learning rate) are being "
            "set up and submitted now.")
MSG_1134 = ("Joaquin, here's what's in motion now:\n- **Z+ng against multiplicity:** the plots and numbers as soon as "
            "they're drawn.\n- **The 10 remaining Z+4g runs:** being sent; done tonight.")


def user(text):
    return {"type": "user", "message": {"role": "user", "content": text}}


def bash(i, cmd):
    return {"type": "assistant", "message": {"role": "assistant", "content": [
        {"type": "tool_use", "id": i, "name": "Bash", "input": {"command": cmd}}]}}


def result(i, out):
    return {"type": "user", "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": i, "content": out}]}}


def say(text):
    return {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}}


def test_1158_claim_without_read_refused():
    recs = [user("you are seriously telling me that there are no current runs for n=1 2 3??????"),
            bash("t1", "python3 tools/plan.py show preproc_settle | grep -i zng"), result("t1", "step 18 ..."),
            say(MSG_1158)]
    out = nc.unread_claims(recs)
    assert any("exists at n = 1, 2 or 3" in x for x in out) and any("being set up and submitted" in x for x in out)


def test_1134_claim_refused():
    assert any("being sent" in x for x in nc.unread_claims([user("Are the loop runs done?"), say(MSG_1134)]))


def test_claim_after_live_read_passes():
    recs = [user("are the runs in?"), bash("t1", "site runs --project FA | grep zng"),
            result("t1", "FA-ccin2p3-4f6d4564 zng4_lr_defaults RUNNING"),
            say("Joaquin, 5 of the first 6 Z+4g runs are running on CC (FA-ccin2p3-4f6d4564 among them).")]
    assert nc.unread_claims(recs) == []


def test_read_of_other_runs_does_not_back_a_named_one():
    recs = [user("and that run?"), bash("t1", "site runs --project FA | grep loop"), result("t1", "FA-ccin2p3-aaaa1111"),
            say("Joaquin, FA-ccin2p3-4f6d4564 is running.")]
    assert nc.unread_claims(recs)


def test_promise_and_stop_feedback_in_turn():
    recs = [user("send them"), bash("t1", "site logs FA-ccin2p3-4f6d4564"), result("t1", "step 100"),
            user("Stop hook feedback:\nPLAN CHECK ..."), say("Joaquin, FA-ccin2p3-4f6d4564 is running.")]
    assert nc.unread_claims(recs) == []                      # Stop feedback does not start a new turn
    assert nc.unread_claims([user("go"), say("Joaquin, you get the run ids the moment they're in the queue.")]) == []


def test_hook_wiring(tmp_path):
    t = tmp_path / "main.jsonl"
    t.write_text("\n".join(json.dumps(r) for r in [user("why?"), say(MSG_1158)]) + "\n")
    r = subprocess.run([sys.executable, HOOK], input=json.dumps({"transcript_path": str(t),
                       "last_assistant_message": MSG_1158}), capture_output=True, text=True)
    assert r.returncode == 2 and "no live state" in r.stderr, r.stderr
    r = subprocess.run([sys.executable, HOOK], input=json.dumps({"transcript_path": str(t), "agent_id": "a1"}),
                       capture_output=True, text=True)
    assert r.returncode == 0


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))


E14396 = ("  E14396 12-03 15:40 FA       DONE      loop_transfer_uudd       ltu_hz16k_drive exited rc=1; log /x.log; "
          "last line: Traceback")
E_OK = "  E14394 12-03 15:33 FA       DONE      loop_transfer_uudd       ltu_seedreruns exited rc=0; log /x.log; last line: ok"


def test_open_failure_contradicting_launch_claim_refused():
    recs = [user("status?"), bash("t1", "site runs"), result("t1", ""),
            say("Joaquin, the 16k loop searches are launched.")]
    bad = nc.open_failures(recs, lambda: E14396 + "\n" + E_OK)
    assert len(bad) == 1 and bad[0].startswith("E14396 says ltu_hz16k_drive exited rc=1")


def test_open_failure_named_or_clean_passes():
    named = [user("status?"), say("Joaquin, the 16k searches are launched, but E14396 says the driver exited rc=1.")]
    assert nc.open_failures(named, lambda: E14396) == []
    assert nc.open_failures([user("x"), say("Joaquin, the searches are launched.")], lambda: E_OK) == []
    assert nc.open_failures([user("x"), say("Joaquin, nothing new.")], lambda: 1 / 0) == []     # no claim, no check


OTHER_RUN = "  E14500 12-03 16:00 FA       RUN       preproc_settle           FA-ccin2p3-aaaaaaaa ended FAILED"


def test_other_items_open_run_event_passes():
    recs = [user("status?"), say("Joaquin, the 16k loop searches are launched.")]
    assert nc.open_failures(recs, lambda: OTHER_RUN) == []
    assert len(nc.open_failures(recs, lambda: OTHER_RUN + "\n" + E14396)) == 1


def test_instruction_to_agent_is_no_state_claim():
    s = ("Joaquin, The owner now lists our largest finished runs and caches on CC that nothing running or planned reads, "
         "and moves them to lxplus EOS or Jean Zay's STORE the same way, aiming for at least 150 GB free.")
    assert nc.unread_claims([user("x"), say(s)]) == []
    assert nc.unread_claims([user("x"), say("Joaquin, the 16k searches are running.")])
    assert nc.unread_claims([user("x"), say("Joaquin, the owner says the 16k searches are launched.")])


def test_failure_stated_by_rc_value_passes_unmentioned_refuses():
    ev = "  E14975 12-04 00:10 FA       FAILED    catalog_case             ccmove2_copy_retry: 6 commands ended, rc=2 (3:rc=2)"
    said = [user("x"), say("Joaquin, the ccmove2_copy retry is running again? No: it ended, four parts failed with rc=2.")]
    assert nc.open_failures(said, lambda: ev) == []
    assert len(nc.open_failures([user("x"), say("Joaquin, the ccmove2_copy retry job is running.")], lambda: ev)) == 1
