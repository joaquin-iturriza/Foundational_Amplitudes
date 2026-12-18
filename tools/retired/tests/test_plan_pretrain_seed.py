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
    plan._pretrain_seed_ok(dict(V, fixed="fine-tuned from the seed-42 parent", control="the seed 42 parent"), "")   # the one allowed pretraining


def test_default_seed_chunk_file_name_passes_but_s43_parent_refused():
    plan._pretrain_seed_ok(dict(V, fixed="chunk catcase_v4_qn_large_s42.txt, parent x_s42"), "")
    plan._pretrain_seed_ok(dict(V, fixed="chunk list a_s43.txt"), "")
    try:
        plan._pretrain_seed_ok(dict(V, fixed="parent kit_twoloop_s43"), "")
    except SystemExit as e:
        assert "D922" in str(e)
    else:
        raise AssertionError
