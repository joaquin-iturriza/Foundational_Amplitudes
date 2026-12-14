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



# the real asks of 2026-12-13/14 and the real decisions (site decisions --project FA)
D904 = {"covers": ["kit_twoloop_data"], "said_at": "2026-12-08T16:10", "quote": "Okay, looking at those BS searches, it seems reasonable to stay towards the lower end of those ranges, perhaps not the smallest but the second smallest. Maybe we run with a fixed batch size, and the lr found, and we settle it like that, to be consistent."}
D636 = {"covers": ["preproc_settle (the measure that picks winners and is shown: median of |log(|M|^2_pred/|M|^2_true)|; a heteroscedastic Laplace loss tested as an arm against the current loss)"], "said_at": "2026-11-20T10:00", "quote": "2. Yes, that's perfect."}
HP_BATCH = ("Batch size: the 412 batch-searching searches show no single winning batch (the smallest offered wins above its trial share at D_train 100 to 1000, wins spread from 3162 on, and the 8000-vs-16000-step pairs fit neither a fixed batch nor fixed epochs). For the defaults, do we (a) fix the batch as you said for the KIT two-loop runs on 2026-12-08 ('stay towards the lower end of those ranges, perhaps not the smallest but the second smallest... fixed batch size, and the lr found'), i.e. B = B_max/16 with B_max = min(16384, D_train/2), for every single-process run, or (b) run a batch study that trains every offered batch per search at fixed lr with seeds (a new GPU batch), before fixing it?")
FT_EDGE = ("Scope: picking each search's trial and checkpoint by the validation median |ln(|M|^2_pred/|M|^2_true)| instead of val_loss_no_reg, which CLAUDE.md fixes for checkpoint selection and the HPO objective. In all three fine-tune-against-scratch search pairs at 3162 training events (b b~ -> Z Z tree with the batch searched; e+e- -> t t~ one loop with the batch searched; the same at full batch), the fine-tune loses beyond the band when each search picks by validation MSE (scratch/fine-tune test median 0.15-0.24) and is level with scratch when it picks by the validation median (0.48-1.60, band 2.38). Should these searches pick by the validation median from now on, or stay on val_loss_no_reg with the trajectory work going on under that pick?")


def test_real_asks_print_their_decision(monkeypatch):
    monkeypatch.setattr(plan, "decisions_in_force", lambda: [("D904", D904), ("D636", D636)])
    why, notes = plan.ask_decision_notes(HP_BATCH, "hp_defaults", "finding 2026-12-08")
    assert why == "" and notes[0].startswith("D904")      # D904 covers kit_twoloop_data: a note, not a refusal
    why, notes = plan.ask_decision_notes(FT_EDGE, "ft_edge", "D631")
    assert why == "" and any(n.startswith("D636") for n in notes)


def test_dated_decision_of_the_entry_left_out_is_refused_until_cited(monkeypatch):
    monkeypatch.setattr(plan, "decisions_in_force", lambda: [("D904", D904)])
    assert "D904" in plan.ask_decision_notes(HP_BATCH, "kit_twoloop_data", "finding 2026-12-08")[0]   # quotes his words
    assert plan.ask_decision_notes("Scope: on 2026-12-08 you said batch size, fixed batch size ranges?", "kit_twoloop_data", "x")[0] == ""   # date alone
    assert plan.ask_decision_notes(HP_BATCH, "kit_twoloop_data", "D904 \"stay towards the lower end\"")[0] == ""
    # an undated ask on the entry is not refused on word overlap alone (false refusals on the live open asks)
    assert plan.ask_decision_notes("Scope: batch size ranges, lower end?", "kit_twoloop_data", "x")[0] == ""


def test_selection_by_median_asked_after_d636_refused(monkeypatch):
    # ft_edge's ask of 2026-12-13 17:43 (Joaquin 12-14: "I believe we already decided this a while ago")
    monkeypatch.setattr(plan, "db", lambda: None)
    ask = ("Scope: picking each search's trial and checkpoint by the validation median |ln(|M|^2_pred/|M|^2_true)| "
           "instead of val_loss_no_reg, which CLAUDE.md fixes for checkpoint selection and the HPO objective. Should "
           "these searches pick by the validation median from now on, or stay on val_loss_no_reg?")
    assert "checkpoint_selection is val_loss_no_reg (D636)" in plan.ask_settled(ask, "ft_edge")
    assert plan.ask_settled("Scope: should the fine-tune read its test median per region as well?", "ft_edge") == ""
