"""D922: a second pretraining seed in a design is refused unless its sources cite an allowlisted decision."""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import plan  # noqa: E402

V = {k: "x" for k in ("question", "measure", "control", "seeds")}


def test_kit_twoloop_second_parent_refused():
    v = dict(V, fixed="tree arm also 42-44 from the seed-43 parent")
    for src in ("", "D896"):
        try:
            plan._pretrain_seed_ok(v, src)
        except SystemExit as e:
            assert "D922" in str(e)
        else:
            raise AssertionError(src)


def test_allowlisted_decision_and_plain_design_pass():
    plan._pretrain_seed_ok(dict(V, fixed="tree arm also 42-44 from the seed-43 parent"), "D895 (loop_transfer_uudd)")
    plan._pretrain_seed_ok(dict(V, fixed="seeds 42-44, one parent"), "")
