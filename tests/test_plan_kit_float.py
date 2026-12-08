"""A finding or hand-off naming a KIT two-loop pool (D808/D809) with a number in it is refused unless the numbers
follow 'private:', which goes to the gitignored log; first-release KIT benchmark results pass (D889). The two-loop
replay keeps the shapes of a read-out finding (3.7e-3, 4.2e4x, 1.18 at a sentence end); its numbers are made up."""
import _tmpdir  # noqa: F401
import json, os, sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import plan  # noqa: E402

REPLAY = ("2026-12-09 (owner a0) step 4 READ: ho_uu_tt vb2 held-out fine-tune, median |ln(V2_pred/V2_true)| core "
          "3.7e-3, deepest threshold 0.82 (R 1.18). Fine-tune against scratch: threshold 4.2e4x better.")
FIRST_RELEASE = ("step 27 READ: t t~ virtual protocol B, median |ln(V_pred/V_true)| core 6.1e-5 / threshold 5.2, "
                 "V/B against V/B-U 9.1e6x worse (D889: not confidential)")
WORDS = ("ho_gg_tt read 2026-12-08T03:17: fine-tune beats scratch, run FA-ccin2p3-475fe2de, "
         "files ho_amp/ho_gg_tt.h5 and cap27_*.txt @177d08c9f, 15:30, 3 seeds, 900000 events")


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(plan, "PLAN_FILE", str(tmp_path / "plan" / "plan.yaml"))
    return tmp_path


def test_twoloop_replay_refused_on_any_public_entry(world):
    for eid in ("kit_benchmark", "loop_transfer_uudd"):
        with pytest.raises(SystemExit) as ex:
            plan.kit_public(eid, "finding", REPLAY)
        assert "refused" in str(ex.value) and "3.7e-3" not in str(ex.value)


@pytest.mark.parametrize("text", ["ho2_scrU2_qqtt core 1.18.", "kit_twoloop read 4.2e4x", "vb2 at 3.7e-3",
                                  "V_2 bias -0.5", "V₂ median 2.5e-2"])
def test_each_marker_and_shape_refused(world, text):
    with pytest.raises(SystemExit):
        plan.kit_public("kit_benchmark", "state", text)


def test_first_release_numbers_pass(world):
    assert plan.kit_public("kit_benchmark", "finding", FIRST_RELEASE) == FIRST_RELEASE


def test_twoloop_words_ids_dates_pass(world):
    assert plan.kit_public("kit_benchmark", "finding", WORDS) == WORDS


def test_private_part_routed(world):
    out = plan.kit_public("kit_benchmark", "finding", "ho_uu_tt read: fine-tune better. private: " + REPLAY)
    assert "3.7e-3" not in out and plan.KIT_PRIVATE_LOG in out
    rec = [json.loads(l) for l in open(world / plan.KIT_PRIVATE_LOG)]
    assert rec[-1]["entry"] == "kit_benchmark" and rec[-1]["text"] == REPLAY


def test_twoloop_entry_already_private(world):
    # kit_twoloop_data's findings never reach plan.yaml (_kit_split, test_plan_kit_private.py)
    assert plan.kit_public("kit_twoloop_data", "finding", REPLAY) == REPLAY
    assert "findings" not in plan.KIT_PUBLIC and "handoff" not in plan.KIT_PUBLIC
