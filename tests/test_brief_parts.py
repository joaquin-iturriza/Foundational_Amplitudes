"""plan brief --part/--after/--reads and brief_guard.seq_check. Replays 2026-12-04 (Joaquin: "There is no reason why those
things couldn't be done in parallel"): the preproc brief 'First: ... Second: ...' (middle abridged) and the message to the
loop owner 'Hand back the list ... before the V/B figures' must be refused; a two-part brief with --after/--reads passes."""
import _tmpdir  # noqa: F401
import argparse, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
import plan  # noqa: E402
import brief_guard as bg  # noqa: E402
import pytest  # noqa: E402

NARROW = "The main session's narrowing of this task (it may narrow what you do now; it never overrides the rules block below):\n%s\nWhatever the narrowing says, once it is done carry on."
PREPROC = ('First: D771, Joaquin 2026-12-04 00:44: "Can you please then run the lr search for the z+1,2,3g centered at a '
           'reasonable lr given the batch and the steps?" An lr-only single-fidelity DyHPO search for Z+1g, Z+2g and Z+3g, '
           '... Report to Joaquin the configs and the GPU-h, as soon as they are out. Second: step 24 per the hand-off '
           '(the profile FA-ccin2p3-513453b4).')
LOOP = ("Before anything else runs, Joaquin's point applies to the whole entry: at D_train = 10^3.5 and 10^4 only the "
        "16,000-step runs count. Cancel the queued and running ones. Hand back the list (what was cancelled, what had "
        "already finished) before the V/B figures.")


def part_brief(parts, after=None, reads=None):
    return NARROW % plan.render_parts(parts, after, reads)


def test_real_texts_refused():
    for t in (NARROW % PREPROC, LOOP):
        assert bg.seq_check(bg.task_text({}, t) if t.startswith("The main") else t), t[:40]


def test_parts_pass_and_say_parallel():
    t = part_brief(["Run the lr searches for Z+1g, Z+2g, Z+3g.", "Read the profile of the n=4 run."])
    assert "run in parallel" in t and "Part 2:" in t
    assert bg.seq_check(bg.task_text({}, t)) == []


def test_part_with_order_passes():
    t = part_brief(["Run the sweep.", "Draw the figure from its predictions."], ["2:1"], ["the predictions of part 1's best trial"])
    assert "Order: part 2 waits on part 1; reads: the predictions" in t
    assert bg.seq_check(bg.task_text({}, t)) == []
    assert bg.seq_check("Order: part 2 waits on part 1; reads: the checkpoint.") == []


def test_part_text_sequencing_refused_and_bad_order_exits():
    assert bg.seq_check(bg.task_text({}, part_brief(["Run it first, then plot."])))
    for after, reads in ((["2:1"], []), (["1:1"], ["x"]), (["3:1"], ["x"]), (["a"], ["x"])):
        with pytest.raises(SystemExit):
            plan.render_parts(["a", "b"], after, reads)


def test_add_still_single_part():
    a = argparse.Namespace(add="Do X.", part=None, after=None, reads=None)
    assert a.add == "Do X."
    with pytest.raises(SystemExit):
        plan.cmd_brief(argparse.Namespace(id="x", add="Do X.", part=["Y"], after=None, reads=None, mechanical=None, quote=None))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_panel_layout_first_is_not_task_order():
    assert bg.seq_check("Plot that median against eta first, and the objective beside it.") == []
    assert bg.seq_check("First collect the runs, then draw the figure.")
