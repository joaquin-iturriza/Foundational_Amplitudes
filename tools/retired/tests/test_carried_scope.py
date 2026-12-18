"""guardrails (vii): a design carrying out a decision that reruns or replaces earlier work lists the earlier work's cells;
plan design and plan design-pass refuse one that drops any without a decision of Joaquin's naming them. Replays D747
('Rerun con current config, sear around lr this search found', 2026-12-03 00:12): its design ran Z+4g only, while
step 18's passed design (2026-12-01 00:31) was the n = 1..4 Z+ng production; n = 1..3 were lost until 11:58."""
import _tmpdir  # noqa: F401
import datetime as dt, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import plan  # noqa: E402

UTC = dt.timezone.utc
DEC = {"D747": {"kind": "approve", "in_force": True, "covers": ["preproc_settle"], "quote":
                "2. Rerun con current config, sear around lr this search found",
                "said_at": dt.datetime(2026, 12, 3, 0, 12, tzinfo=UTC)},
       "D800": {"kind": "scope", "in_force": True, "covers": ["preproc_settle"], "quote":
                "Only Z+4g for now, drop Z+1g, Z+2g and Z+3g", "said_at": dt.datetime(2026, 12, 3, 1, 0, tzinfo=UTC)},
       "D674": {"kind": "approve", "in_force": True, "covers": ["preproc_settle"], "quote": "yes go",
                "said_at": dt.datetime(2026, 11, 30, 23, 0, tzinfo=UTC)}}
STEP18 = {"at": "2026-12-01T00:31:00+00:00", "passed_at": "2026-12-01T00:32:00+00:00",
          "question": "Step 18, D672 (b), approved by D674: LLoCa against L-GATr slim on Suprio's Z+ng protocol",
          "prior": "tab:arch", "measure": "med|ln ratio| on 5e5 test events at n = 1..4",
          "fixed": "data uq2 files 0-1 per n, Z+1g..Z+4g, batch 1024, 2e5 steps", "control": "best against best",
          "seeds": "seed 42"}
D747_DESIGN = {"question": "D747 (Joaquin 2026-12-03: 'Rerun con current config'): LLoCa or slim on Z+4g under the "
                           "current defaults", "prior": "Step 18's searches on the same data", "measure": "med|ln| on Z+4g",
               "fixed": "recipes/zngarch_uq2_zgggg.yaml (Z+4g), batch 1024", "control": "best against best, 8 trials",
               "seeds": "seed 42"}


def world(monkeypatch):
    monkeypatch.setattr(plan, "decision", lambda did: DEC.get(did))
    monkeypatch.setattr(plan, "item_decision", lambda eid: None)
    return {"id": "preproc_settle", "designs": [dict(STEP18)]}


def test_d747_design_dropping_n123_refused(monkeypatch):
    e = world(monkeypatch)
    why = plan.carried_scope(e, D747_DESIGN, None, None)
    assert "D747" in why and "n: 1, 2, 3, 4" in why
    why = plan.carried_scope(e, D747_DESIGN, "n: 4; network: lloca, slim", None)
    assert "n=1, n=2, n=3" in why
    assert plan.carried_scope(e, D747_DESIGN, "n: 4", "D747")           # D747's words name no multiplicity


def test_keeping_every_cell_passes(monkeypatch):
    e = world(monkeypatch)
    assert plan.carried_scope(e, D747_DESIGN, "n: 1,2,3,4; network: lloca, slim", None) == ""


def test_drop_named_by_his_words_passes(monkeypatch):
    e = world(monkeypatch)
    assert plan.carried_scope(e, D747_DESIGN, "n: 4", "D800") == ""


def test_design_not_a_rerun_passes(monkeypatch):
    e = world(monkeypatch)
    x = dict(D747_DESIGN, question="Step 18, D674: the Z+4g search widening")
    assert plan.carried_scope(e, x, None, None) == ""


def test_design_pass_refuses_too(monkeypatch):
    e = world(monkeypatch)
    x = dict(D747_DESIGN, at="2026-12-03T00:24:00+00:00")
    e["designs"].append(x)
    assert plan.carried_scope(e, x, None, None, before=x)


def test_prose_zng_is_no_cell_without_n_axis(monkeypatch):
    e = world(monkeypatch)       # ft_edge: earlier prose cites the Z+4g arm, the new design has no n axis
    e["designs"][0].update(question="Step 1, D674: fine-tune against scratch; q q~ -> Z+4g arm, Z+4g batch-128 best")
    cells = "target: bbx_zz, ee_ttbar_nlo; arm: ft, scr; trials: 8"
    assert plan.carried_scope(e, dict(D747_DESIGN, question="D747 rerun step 1 on bbx_zz", measure="med|ln|",
                                      fixed="batch 128", control="scr", seeds="42"), cells, None) == ""


def test_prose_zng_is_a_cell_without_cells(monkeypatch):
    e = world(monkeypatch)
    e["designs"][0].update(question="Step 1, D674: fine-tune against scratch; q q~ -> Z+4g arm, Z+4g batch-128 best")
    assert plan.carried_scope(e, dict(D747_DESIGN, question="D747 rerun step 1 on bbx_zz", measure="med|ln|",
                                      fixed="batch 128", control="scr", seeds="42"), None, None)


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
