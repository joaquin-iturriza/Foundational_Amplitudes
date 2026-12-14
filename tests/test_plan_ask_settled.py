"""guardrails A1: `plan ask` refuses a question a decision already settles (backups/review_2026-12-03.txt, mechanism A)."""
import _tmpdir  # noqa: F401
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import plan  # noqa: E402

HP_1435 = ("Scope: whether config/default.yaml also switches to Muon and layer decay 0.9 (now only the sweep templates "
           "do), and whether Muon pretraining is centred on the AdamW lr law or about 3x above it")
CAT_0115 = ("GPU budget: about 135 GPU-h above 30 with no decision covering it: the b-free catalogue comparison on L-GATr "
            "slim (batch 8192, 134156 steps; lr search 20.5, production 61.5, reads 14, smoke 1, fine-tunes 38 GPU-h)")


class Db:
    def __init__(self, est):
        self.est = est

    def execute(self, q, args):
        class R:
            def fetchone(_):
                return (self.est, "D729") if self.est else None
        return R()


def test_muon_default_asked_after_d685_refused(monkeypatch):
    monkeypatch.setattr(plan, "db", lambda: None)
    why = plan.ask_settled(HP_1435, "hp_defaults")       # hp_defaults' ask of 2026-12-01 14:35
    assert "training.optimizer is MuonAdamW (D685)" in why and "fine_tune.layer_decay" in why


def test_gpu_go_left_to_the_budget_rules(monkeypatch):
    # an item's estimate is a total, not what is left of it (repo review 2026-12-03): a GPU go is never refused here
    monkeypatch.setattr(plan, "db", lambda: Db(179.0))
    assert plan.ask_settled("GPU budget: the extra rerun is 60 GPU-h beyond the 179 GPU-h approved; your go?",
                            "loop_transfer_uudd") == ""
    assert plan.ask_settled(CAT_0115, "catalog_case") == ""


def test_open_questions_pass(monkeypatch):
    monkeypatch.setattr(plan, "db", lambda: Db(100.0))
    assert plan.ask_settled("GPU budget: about 179 GPU-h above 30 with no decision covering it: the loop-transfer rerun",
                            "loop_transfer_uudd") == ""
    assert plan.ask_settled("Scope: extend the L-GATr slim search to 16 trials like LLoCa (102 GPU-h)?", "preproc_settle") == ""
    assert plan.ask_settled("Scope: change training.optimizer back to AdamW (D685) for the KIT rerun?", "x") == ""



def test_ask_decision_note_and_covers_refusal(monkeypatch):
    d904 = {"covers": ["kit_twoloop_data"], "quote": "stay towards the lower end of those ranges, perhaps the second smallest batch size, fixed"}
    monkeypatch.setattr(plan, "decisions_in_force", lambda: [("D904", d904)])
    ask = "Scope: which batch size ranges for the hp_defaults batch: lower end or second smallest?"
    why, notes = plan.ask_decision_notes(ask, "hp_defaults", "D1 \"x\"")
    assert why == "" and notes and notes[0].startswith("D904")      # not in covers: only a note
    why, _ = plan.ask_decision_notes(ask, "kit_twoloop_data", "D1 \"x\"")
    assert "D904" in why                                            # named in covers, not cited: refused
    assert plan.ask_decision_notes(ask, "kit_twoloop_data", "D904 \"stay towards\"")[0] == ""   # cited: passes
