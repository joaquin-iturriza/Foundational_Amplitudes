"""Two misses of 2026-12-03 (guardrails step 3), each replayed:
(a) the answer to Joaquin's "why is slim slower" sat as a preproc_settle finding (13:51 UTC) with no record of
    whether it had gone to him; at 22:58 he asked "I also asked you to explain why slim is slower, did you do that?
    what is the verdict?" and was told wrongly it had never been sent (it went at 13:58). plan next now lists a finding
    that answers him (UNSENT) until `plan sent` marks it, and plan show prints when it went.
(b) loop_transfer_uudd's owner closed at its context limit (hand-off b6f9be6f1) with "NEXT: ... then submit the 30
    seed 43/44 reruns" and the args committed (cafc4202f) but nothing sent; Joaquin: "What do you mean there are 30
    jobs you haven't even sent yet?". plan handoff now refuses a state naming a submission ready to go, unless
    --unsent says what holds it. Checked on the last 150 hand-offs in git: 2 refused, both ready and unsent (this one
    and extrap_explain d7f92204d)."""
import argparse, io, os, sys, contextlib, yaml
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SLIM_1351 = "2026-12-03 ~15:10 local. Why slim is slower on Z+4g than in the loop study (Joaquin 2026-12-03, read-only from logs and configs). The loop study's 0.55 ratio compared a 38,323-parameter slim (config/model/lgatr_slim.yaml defaults hidden_v 8, hidden_s 16; FA-ccin2p3-4b01cf7a, 8005866e 'Instantiated model MuPLGATrSlim with 38323 learnable parameters') with a 1,610,582-parameter LLoCa (FA-ccin2p3-1487d4b6, 0.4139 s/iter at batch 16384): slim was 42x smaller. On Z+ng slim is width-matched to LLoCa (hidden_v 52, hidden_s 104 from zng_slim_base: 1,546,714 against LLoCa's 1,610,453). Same GPU, same data and batch 1024 (CC V100-PCIE, D749 runs, first 1000 steps): LLoCa 0.077/0.073/0.077 s/step at n=1/2/3 (30b3cf91, c6f6acfa, b158ca67), slim 0.109/0.117/0.141 (147ca45a, 2e17cb24, c5079450): slim 1.4-1.8x LLoCa, growing with n while LLoCa stays flat; peak VRAM slim 1.8-2.7 GB against LLoCa 0.6-0.9 GB; slim has 64 Muon matrices against 32. Slim n=4 averaged 0.1234 s/iter on V100-SXM2 over 2e5 steps (4e4627d2). The 0.13 against 0.05 of the question also compares a V100 with an A100. Settings ruled out: both float32 through the same xformers block-diagonal kernel (wrappers.py _AmplitudeGATrMuPBase.forward builds attn_bias in float32), checkpoint_blocks false, num_workers 2 and the same loader and events for both. No per-step data/compute split exists (LLOCA_PROFILE_STEP unset). No fixable slowdown found: the cost is slim's width at equal parameters (about 3x the activation memory per token) at a batch where LLoCa is still overhead-bound."
STATE_B6F9 = '2026-12-03 ~23:40 CET (owner a3179cfe61f2eafad, closed near the context limit). Step 8 (8000-step tree + one-loop V/B fine-tunes): all 15 searches done, 0 failed (E14862 acked); first-8 bests all on Jean Zay (data/fttlvb_bests.txt @cafc4202f). NEXT: site pick FA --jobs 30 --hours 0.3 --allow-jeanzay, then submit the 30 seed 43/44 reruns (data/fttlvb_rerun_args.txt: scripts/job_rerun_trial.sh -- <trial> - s<seed> seed=<seed>; the trial dirs are on Jean Zay, copy them where pick allots), ~9 GPU-h; also the seed-42 bests need their test read (eval_delta); then transfer_read collect/sofar with the ftTLvb arm. Step 21 (why the D746 rerun is worse): A/B design passed 16:59 UTC; 18 CC reruns in flight (data/step20_ids.txt; ecb951b4 and 4b44d470 lost on ccwg'
STATE_07E1 = "2026-12-03 ~17:45 CET (owner ad265d1203c68f02f, closed near the context limit). Step 20 (regression cause): design recorded ~17:40, design-reviewer agent a72a0c363c585a5e7 running; on PASS submit the 15 reruns (scripts/job_rerun_trial.sh on CC trials ltumk_slim_scr_uubar_ZZ_nlo_d6/trial_0128, ltumk_slim_ftT_uubar_ZZ_nlo_d6/trial_0057, ltumk_slim_ftT_gg_ttbar_nlo_d8/trial_0016; X1 = '- wdfix_s<seed> seed=<s> training.muon_weight_decay=0.01 training.cosanneal_eta_min=1e-08'; X2 (fine-tunes) = 'runs/ltu_pre_shstd_T/trial_0000_r1/models/model_run0_best.pt shp_s<seed> seed=<s> data.shared_standardization=true fine_tune.target_stats=parent_shared') at site pick's width, ~4 GPU-h, record plan targe"


def load(tmp):
    os.environ.update(PLAN_TEST="1", PLAN_ROOT=str(tmp), PLAN_OWNER_MODE="1")
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import importlib, plan
    return importlib.reload(plan)


def put(tmp, **kw):
    e = {"id": "ent", "status": "running", "next": {1: "A"}}
    e.update(kw)
    os.makedirs(os.path.join(str(tmp), "plan"), exist_ok=True)
    with open(os.path.join(str(tmp), "plan", "plan.yaml"), "w") as f:
        yaml.safe_dump({"entries": [e], "migrated_at": "2026-10-01T00:00:00+00:00"}, f)


def handoff(plan, state, unsent=None):
    plan.cmd_handoff(argparse.Namespace(id="ent", state=state, decisions=None, ruled_out=None, running="none",
                                        files=None, unsent=unsent))


def test_slim_answer_listed_until_sent(tmp_path):
    plan = load(tmp_path)
    put(tmp_path, findings=[{"at": "2026-12-03T13:51:13+00:00", "text": SLIM_1351}])
    d, _ = plan.load()
    assert [f["at"][:16] for _, f in plan.unsent_findings(d)] == ["2026-12-03T13:51"]
    sent_msg = (plan.parse("2026-12-03T13:58:00+00:00"), "assistant",
                "Joaquin, why slim is slower: it is 42x smaller in the loop study (38,323 against 1,610,582 parameters); "
                "on Z+ng 0.109/0.117/0.141 s/step against LLoCa 0.077/0.073/0.077.")
    f = plan.unsent_findings(d)[0][1]
    assert plan.carried_by(f, [sent_msg]) == "2026-12-03T13:58"          # its new numbers went to him: suggested
    assert len(plan.unsent_findings(d)) == 1                              # ... but listed until plan sent --in confirms
    other = (sent_msg[0], "assistant", "Joaquin, nothing new.")
    assert plan.carried_by(f, [other]) is None
    # numbers he was told before the finding are not its own: a later status restating them carries nothing
    before = (plan.parse("2026-12-03T12:00:00+00:00"), "assistant",
              "Joaquin, loop study: 38,323 against 1,610,582 parameters; LLoCa 0.077/0.073/0.077, slim 0.109/0.117/0.141.")
    assert plan.carried_by(f, [before, sent_msg]) is None
    with pytest.raises(SystemExit):                                       # neither --in nor --deferred
        plan.cmd_sent(argparse.Namespace(id="ent", at="2026-12-03T13:51", into=None, deferred=None))
    with pytest.raises(SystemExit):                                       # --in names no message to him
        plan.cmd_sent(argparse.Namespace(id="ent", at="2026-12-03T13:51", into="2026-12-03T13:58", deferred=None))
    plan.cmd_sent(argparse.Namespace(id="ent", at="2026-12-03T13:51", into=None, deferred="superseded by the 22:58 answer"))
    d, _ = plan.load()
    assert plan.unsent_findings(d) == []


def test_findings_not_answering_him_not_listed(tmp_path):
    plan = load(tmp_path)
    put(tmp_path, findings=[
        {"at": "2026-12-03T22:20:00+00:00", "text": "Withdrawn questions (settled without Joaquin, 2026-12-03 23:20): "
                                                     "target axis keeps ln sqrt(s)."},
        {"at": "2026-12-03T14:35:00+00:00", "text": "E14206 fixed and acked: sweep_manager._spec_fully_cached called "
         "lxplus pools cached when absent; 13 trials re-placed on CC, none started, no rate to read yet. " * 2 +
         "CC move under Joaquin's 2026-12-03 words (step 9): CC 7.5 GB free of 512."},
        {"at": "2026-12-02T10:00:00+00:00", "text": "Joaquin 2026-12-02 asked X: answer Y (before the check existed)."}])
    d, _ = plan.load()
    assert plan.unsent_findings(d) == []


def test_sent_names_a_finding(tmp_path):
    plan = load(tmp_path)
    put(tmp_path, findings=[{"at": "2026-12-03T13:51:13+00:00", "text": SLIM_1351}])
    with pytest.raises(SystemExit):
        plan.cmd_sent(argparse.Namespace(id="ent", at="2026-12-03T13:52", into=None, deferred="a reason long enough"))


def test_handoff_with_30_unsent_reruns_noted(tmp_path, monkeypatch, capsys):
    # a note since 8fa919db0 (agent_redesign gates, 2026-12-13): whether a submission is ready is a guess from wording
    plan = load(tmp_path); put(tmp_path)
    monkeypatch.setattr(plan, "uncited", lambda t: [])     # evidence per claim: tests/test_redesign_ae.py
    handoff(plan, STATE_B6F9)
    err = capsys.readouterr().err
    assert "ready and unsent" in err and "submit the 30 seed 43/44 reruns" in err
    handoff(plan, STATE_B6F9, unsent="Jean Zay down since 23:00, retried twice")   # something outside the turn
    d, _ = plan.load()
    assert d["entries"][0]["handoff"]["unsent"].startswith("Jean Zay down")


def test_handoff_waiting_on_review_passes(tmp_path, monkeypatch):
    plan = load(tmp_path); put(tmp_path)
    monkeypatch.setattr(plan, "uncited", lambda t: [])
    handoff(plan, STATE_07E1)             # "on PASS submit the 15 reruns": the design reviewer holds it
    assert plan.ready_unsent("Step 3 smoke submitted; then submit the batch once the smoke is read.") == []


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def _fig_case(tmp, plan, deferred=False, sent=False):
    import hashlib
    asked = "Joaquin 2026-12-05 asked 'show the loss curves'. Draw them in analysis/x."
    put(tmp, next={1: asked})
    os.makedirs(os.path.join(str(tmp), "analysis", "x"))
    png = os.path.join(str(tmp), "analysis", "x", "curves.png")
    open(png, "wb").write(b"png")
    open(png[:-4] + ".legend.txt", "w").write("legend")
    os.makedirs(os.path.join(str(tmp), ".claude"), exist_ok=True)
    with open(os.path.join(str(tmp), "plan", "plan_state.yaml"), "w") as f:
        pass
    return png, hashlib.sha1(b"png").hexdigest()


def test_figure_under_request_step(tmp_path, monkeypatch):
    plan = load(tmp_path)
    png, sha = _fig_case(tmp_path, plan)
    monkeypatch.setattr(plan, "load", lambda: ({"entries": [{"id": "ent", "status": "running", "next": {1: "Joaquin 2026-12-05 asked 'x': draw analysis/x"}}]},
                                               {"ent": {"steps": [{"agent": "a", "next": 1, "at": "2020-12-05T00:00:00+00:00"}]}}))
    d, _ = plan.load()
    monkeypatch.setattr(plan, "RELAY_FROM", "2020-01-01")
    assert [f["fig"] for _, f in plan.unsent_figures(d)] == [png]          # drawn, never sent: listed
    open(os.path.join(str(tmp_path), ".claude", ".sent_figs"), "w").write(sha + " curves.png 1\n")
    assert plan.unsent_figures(d) == []                                    # in the send record: not listed
    os.remove(os.path.join(str(tmp_path), ".claude", ".sent_figs"))
    assert len(plan.unsent_figures(d)) == 1
    plan.cmd_sent(argparse.Namespace(id="ent", at=None, into=None, fig=png, deferred="a working draft only"))
    assert plan.unsent_figures(d) == []                                    # deferred with a reason: not listed
