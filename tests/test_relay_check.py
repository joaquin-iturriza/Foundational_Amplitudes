"""relay_check (Stop, main session): a message to Joaquin may state only what a primary read since his last message
backs. Replays 2026-12-03 (UTC, main session transcript 71602535):
14:40 "30 of the 36 learning-rate searches ... Configs: commit c28d429b5" relayed from the owner's hand-back while the
turn's only read printed "6" (the searches had not gone out); 14:30 "the context guard fix is in (1d095458f)" relayed
from the worker with no git read; and 13:19, a message whose run ids and wait all came from `site poll` / `site pick`
reads of that exchange (passes)."""
import _tmpdir  # noqa: F401
import json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOOK = os.path.join(ROOT, ".claude", "hooks", "relay_check.py")
sys.path.insert(0, os.path.dirname(HOOK))
import relay_check as rc  # noqa: E402

MSG_1440 = (
    'Joaquin, the longer loop runs you approved ("Yes send those runs") are launched, but no training job is running '
    "yet.\n\n- **What went out:** 30 of the 36 learning-rate searches, at 16k steps, for D_train = 10^3.5 and 10^4.\n"
    "- **Configs:** commit c28d429b5, `sweep/ltumk_shstd_*16k*`.\n"
    "- **Where it stands:** I read the run registry just now and it has none of these runs. The site planner puts the "
    "first 90 jobs on Jean Zay, where it expects them to finish in about 0.9 h.\n"
    "- **The Maitre comparison Michael asked for:** both setup checks passed on CC.")
MSG_1430 = ("Joaquin, the context guard fix is in (1d095458f). After the first full listing in a turn, the hook now "
            "prints one line per tool call instead of about 15 KB.")
MSG_1319 = (
    "Joaquin, I moved the runs myself just now, because Jean Zay was holding all our new jobs in the queue with an "
    "estimated 83 h wait while CC had free GPUs. Read from the registry after the moves:\n"
    "- **Z+1g, 2g, 3g:** all six are running on CC. LLoCa: FA-ccin2p3-30b3cf91, -c6f6acfa, -b158ca67. Slim: "
    "FA-ccin2p3-147ca45a, -2e17cb24, -c5079450. Their Jean Zay copies are cancelled.\n"
    "- **V/B pretrainings:** the d d̄-target one is running on Jean Zay (FA-jeanzay-6031da2a). The ZZ and t t̄ "
    "ones are running on CC (FA-ccin2p3-41300f59, -ae5affe1), with their Jean Zay copies cancelled.")
POLL_1319 = "\n".join("  %s          SUBMITTED  -> RUNNING" % r for r in (
    "FA-ccin2p3-147ca45a", "FA-ccin2p3-2e17cb24", "FA-ccin2p3-30b3cf91", "FA-ccin2p3-b158ca67", "FA-ccin2p3-c5079450",
    "FA-ccin2p3-c6f6acfa", "FA-ccin2p3-41300f59", "FA-ccin2p3-ae5affe1", "FA-jeanzay-6031da2a"))
PICK_1319 = "   gpu_p5: 152 free GPUs, 45 fit 8G/4cpu; mine 1 running + 15 queued; wait now ~83.3 h (slurm says 83.3 h)"


def user(text):
    return {"type": "user", "message": {"role": "user", "content": text}}


def call(i, name, inp):
    return {"type": "assistant", "message": {"role": "assistant", "content": [
        {"type": "tool_use", "id": i, "name": name, "input": inp}]}}


def result(i, out):
    return {"type": "user", "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": i, "content": out}]}}


def say(text):
    return {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}}


HANDBACK = ("<task-notification>\n<task-id>a3416c6e3176a2657</task-id>\n<result>Launched 30 of 36 16k searches; "
            "configs at c28d429b5 sweep/ltumk_shstd_uudd_16k.yaml; the Maitre setup checks passed on CC; "
            "fix in 1d095458f</result>\n</task-notification>")


def test_1440_relay_refused():
    recs = [user("That problem was supposedly fixed already ...\n\nYes send those runs"),
            call("s1", "SendMessage", {"to": "a3416c6e3176a2657", "message": "GO: send the 16k runs now"}),
            result("s1", '{"success":true}'), user(HANDBACK),
            call("b1", "Bash", {"command": 'site runs --project FA | grep -iE "16k|ltumk" | tail -20; '
                                           "ls sweeps_local | grep -c 16k"}),
            result("b1", "6"), say(MSG_1440)]
    out = rc.refusals(recs)
    assert "'c28d429b5'" in out and "'sweep/ltumk_shstd_*16k*'" in out and "'0.9 h'" in out
    assert any("both setup checks passed" in x for x in out)


def test_1430_fix_hash_refused_until_git_read():
    recs = [user("Why do you keep compacting?"), user(HANDBACK), say(MSG_1430)]
    assert "'1d095458f'" in rc.refusals(recs)
    recs[-1:-1] = [call("g1", "Bash", {"command": "git show --stat 1d095458f"}),
                   result("g1", "commit 1d095458f3c2...\n .claude/hooks/context_guard.py | 40 +++---")]
    assert "'1d095458f'" not in rc.refusals(recs)


def test_1319_message_read_from_registry_passes():
    recs = [user("How long can it take to do a simple evaluation, use an interactive session?"),
            call("p1", "Bash", {"command": "timeout 200 site pick FA --jobs 6 --hours 3 --allow-jeanzay"}),
            result("p1", PICK_1319),
            call("p2", "Bash", {"command": "site poll FA-ccin2p3-30b3cf91 FA-jeanzay-6031da2a"}),
            result("p2", POLL_1319), say(MSG_1319)]
    assert rc.refusals(recs) == []


def test_reading_the_handback_spool_is_not_a_source():
    recs = [user("is it fixed?"),
            call("b1", "Bash", {"command": "sed -n 3,40p ~/.local/share/ccorch/spool/FA/1796_a3416c6e_x.txt"}),
            result("b1", "fix in 1d095458f, tests pass"), say(MSG_1430)]
    assert "'1d095458f'" in rc.refusals(recs)


def test_outcome_sentence_needs_its_kind_of_read():
    claim = say("Joaquin, the check you asked for is built and tested.")
    assert rc.refusals([user("did you build it?"), claim])
    ran = [call("t1", "Bash", {"command": "python3 -m pytest tests/test_submit_interactive.py -q"}),
           result("t1", "4 passed in 1.2s")]
    assert rc.refusals([user("did you build it?")] + ran + [claim]) == []
    # promises and his quoted words claim nothing
    assert rc.refusals([user("go"), say('Joaquin, the runs will be submitted once "Yes send those runs" is in.')]) == []


def test_hook_end_to_end(tmp_path):
    t = tmp_path / "t.jsonl"
    t.write_text("".join(json.dumps(r) + "\n" for r in [user("Yes send those runs"), user(HANDBACK), say(MSG_1430)]))
    p = subprocess.run([sys.executable, HOOK], input=json.dumps({"transcript_path": str(t)}), capture_output=True,
                       text=True)
    assert p.returncode == 2 and "'1d095458f' is only in an agent's report" in p.stderr
    p = subprocess.run([sys.executable, HOOK], input=json.dumps({"transcript_path": str(t), "agent_id": "x"}),
                       capture_output=True, text=True)
    assert p.returncode == 0


def test_handback_echoed_by_site_events_is_not_a_source():
    ev = ("  E14404 12-03 15:52 FA       HANDBACK  -   hand-back from a3416c6e3176a2657: the Maitre runs need "
          "Joaquin's go at ~105 GPU-h\n  E14405 12-03 15:53 FA       RUN       loop_transfer_uudd  FA-ccin2p3-0a1b2c3d")
    recs = [user("send the Maitre runs?"), call("w1", "Bash", {"command": "site events --project FA"}), result("w1", ev),
            say("Joaquin, the Maitre runs come to about 105 GPU-h.")]
    assert "'105 GPU-h'" in rc.refusals(recs)


def test_run_state_needs_a_live_read_of_this_turn():
    recs = [user("are the searches out?"), call("r1", "Bash", {"command": "site runs --project FA"}),
            result("r1", "FA-ccin2p3-4f6d4564 RUNNING"), say("Joaquin, nothing new."),
            user("<task-notification>\n<task-id>bx1</task-id>\n</task-notification>"),
            say("Joaquin, the searches are running.")]
    assert any("are running" in x for x in rc.refusals(recs))
    recs[-1:-1] = [call("r2", "Bash", {"command": "site poll"}), result("r2", "FA-ccin2p3-4f6d4564 RUNNING")]
    assert rc.refusals(recs) == []


def test_message_split_by_a_tool_call_is_checked_whole():
    recs = [user("is it fixed?"), say("Joaquin, here is where it stands."),
            call("s1", "SendMessage", {"to": "x", "message": "m"}), result("s1", "fix in 1d095458f"),
            say("The fix is in 1d095458f.")]
    assert "'1d095458f'" in rc.refusals(recs)


def test_read_line_numbers_do_not_back_a_number():
    recs = [user("how long?"), call("f1", "Read", {"file_path": "/x/notes.txt"}),
            result("f1", "    41\tnothing measured here"), say("Joaquin, each run takes 41 h.")]
    assert "'41 h'" in rc.refusals(recs)


def test_value_of_a_figure_read_this_window_is_backed(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, ROOT)
    import plot_style as ps
    fig, ax = plt.subplots()
    ax.plot([1e3, 1e4], [1.6e-3, 4.4e-4], "o-", label="scratch on $V/B$")
    base = str(tmp_path / "ltr")
    ps.write_legend_txt(base, ["scratch on $V/B$"], fig=fig)
    msg = say("Joaquin, at 10^3 scratch on V/B reaches 1.6e-3.")
    assert "'1.6e-3'" in rc.refusals([user("and the new points?"), msg])
    recs = [user("and the new points?"), call("f1", "Read", {"file_path": base + ".png"}), result("f1", ""), msg]
    assert rc.refusals(recs) == []


def _registered_stop(transcript, env=None):
    """every registered Stop command of .claude/settings.json on this transcript: [(command, exit, stderr)]."""
    st = json.load(open(os.path.join(ROOT, ".claude", "settings.json")))
    out = []
    for h in (x for e in st["hooks"]["Stop"] for x in e["hooks"]):
        if "notchecked_check" in h["command"]:
            p = subprocess.run(["bash", "-c", h["command"]], input=json.dumps({"transcript_path": str(transcript)}),
                               capture_output=True, text=True, env=dict(os.environ, CLAUDE_PROJECT_DIR=ROOT,
                                                                        **(env or {})))
            out.append((h["command"], p.returncode, p.stderr))
    return out


def test_registered_stop_entry_runs_relay_check(tmp_path):
    t = tmp_path / "t.jsonl"
    t.write_text("".join(json.dumps(r) + "\n" for r in [user("Yes send those runs"), user(HANDBACK), say(MSG_1430)]))
    ran = _registered_stop(t, {"DISPATCH_STATE": str(tmp_path / "state.json")})
    assert ran and all(rc_ == 2 and "'1d095458f' is only in an agent's report" in err for _, rc_, err in ran)

if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))


M_WAIT = "Joaquin, this morning's queue wait was about 83 to 100 h on Jean Zay."
M_RETRACT = ("Joaquin, the about 83 to 100 h Jean Zay wait I quoted came from an agent's report this morning, "
             "not from anything I read myself.")


def test_retracted_token_cleared_by_later_message():
    recs = [user("how long is the wait?"), say(M_WAIT)]
    assert "'100 h'" in rc.refusals(recs)
    assert rc.refusals(recs + [say(M_RETRACT)]) == []


M_REV = "The rewritten preprocessing subsection is back from its owner, and its reviewer passed it."
M_REV_RETRACT = ("Joaquin, \"its reviewer passed it\" in my message about the runs is unverified: it comes from the "
                 "agent's report, not from anything I read.")


def test_sentence_claim_cleared_by_quoting_retraction():
    recs = [user("status?"), say("Joaquin, " + M_REV)]
    assert rc.refusals(recs) != []
    assert rc.refusals(recs + [say(M_REV_RETRACT)]) == []


def test_paraphrase_of_read_code_passes_but_launched_still_refused():
    g = ("5233:def lhe_pp_recipe(\n5235:    events are fixed by the cards, the generate line, iseed, the events asked of "
         "MadEvent and the")
    a = say("Joaquin, `mg5_pipeline_final.py` line 5233 (`lhe_pp_recipe`) says the events are fixed by the cards.")
    b = say("Joaquin, the MadEvent pools are fixed by their cards, generate line and iseed.")
    base = [user("why?"), call("g1", "Bash", {"command": "grep -n lhe_pp_recipe mg5_pipeline_final.py"}), result("g1", g)]
    assert rc.refusals(base + [a]) == [] and rc.refusals(base + [b]) == []
    assert rc.refusals([user("why?"), a])
    assert rc.refusals(base + [say("Joaquin, the lhe_pp_recipe runs are launched.")])
    # the distinctive-word bypass is for "shows" only: committed / tested / fixed need their own kind of read
    cg = [user("why?"), call("g2", "Read", {"file_path": "/x/context_guard.py"}), result("g2", "def context_guard(): pass"), say("Joaquin, nothing new."), user(HANDBACK),
          say("Joaquin, the context_guard fix is committed and tested.")]
    assert rc.refusals(cg)
    assert rc.refusals(base + [say("Joaquin, I checked the claim against the code and it holds.")]) == []


def test_token_in_own_sendmessage_is_own_but_handback_only_refused():
    msg = "Joaquin, the owner aims for at least 150 GB free on the cluster."
    sm = {"type": "assistant", "message": {"role": "assistant", "content": [
        {"type": "tool_use", "id": "s1", "name": "SendMessage", "input": {"message": "aiming for at least 150 GB free"}}]}}
    assert rc.refusals([user("x"), sm, user("y")], [msg]) == []
    hb = {"type": "user", "message": {"role": "user", "content": "<task-notification>150 GB free</task-notification>"}}
    assert rc.refusals([user("x"), hb, user("y")], [msg]) == ["'150 GB'"]
