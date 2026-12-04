"""D778 (Joaquin 2026-12-04 "Yes, build a to e"): the audit's changes (a) setup record, (b) hand-off evidence and
(d) questions carrying his decisions in his words and the earlier results, each replayed on the audit's cases.
    .venv-cpu/bin/python -m pytest tests/test_redesign_ae.py -q"""
import argparse, io, os, sys, contextlib, yaml
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(tmp):
    os.environ.update(PLAN_TEST="1", PLAN_ROOT=str(tmp), PLAN_OWNER_MODE="1")
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import importlib, plan
    return importlib.reload(plan)


def put(tmp, **kw):
    e = {"id": "ent", "status": "running", "next": {1: "A"}, "title": "t", "question": "q"}
    e.update(kw)
    os.makedirs(os.path.join(str(tmp), "plan"), exist_ok=True)
    with open(os.path.join(str(tmp), "plan", "plan.yaml"), "w") as f:
        yaml.safe_dump({"entries": [e], "migrated_at": "2026-10-01T00:00:00+00:00"}, f)


def setup(plan, **kw):
    a = dict(id="ent", line=None, src=None, replace=None, drop=None, checked_by=None, wrong=None)
    a.update(kw)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        plan.cmd_setup(argparse.Namespace(**a))
    return out.getvalue()


# ---- (a) the setup record: the audit's sign-head and checkpoint claims are answered by cited lines
SIGN = ("every loop-transfer pretraining search sets the sign head on", "sweep/sweep_config_ltu_pre_shstd_T.yaml:58")
KEPT = ("only the best checkpoint and the final model are kept (no intermediate ones)", "config/default.yaml:32-33")


def test_setup_lines_cite_real_lines(tmp_path, monkeypatch):
    plan = load(tmp_path); put(tmp_path)
    out = setup(plan, line=[SIGN[0], KEPT[0]], src=[SIGN[1], KEPT[1]])
    assert "1. every loop-transfer" in out and "not yet checked" in out
    e = plan.entry(plan.load()[0], "ent")
    assert e["setup"]["lines"][0]["cited"] == "training.sign_head: 'true'"
    for bad in ("config/default.yaml", "config/default.yaml:99999", "nofile.yaml:3"):     # no line, past the end, no file
        with pytest.raises(SystemExit):
            setup(plan, line=["x"], src=[bad])
    with pytest.raises(SystemExit):
        setup(plan, line=["x"], src=None)                                                 # a line without its source


def test_checker_is_fresh_and_flags_wrong_lines(tmp_path, monkeypatch):
    plan = load(tmp_path); put(tmp_path, owner={"agent": "own1", "state": "working"})
    setup(plan, line=[SIGN[0], KEPT[0]], src=[SIGN[1], KEPT[1]])
    monkeypatch.setattr(plan, "subagent", lambda a: ("t", "p"))
    with pytest.raises(SystemExit):
        setup(plan, checked_by="own1")                                                    # the owner checks nothing
    out = setup(plan, checked_by="chk1", wrong=["2: line 33 says save_last, the best model is es_load_best_model"])
    assert "checked by chk1" in out and "WRONG per the checker" in out and out.count("not yet checked") == 0
    setup(plan, replace=2, line=["the final model is saved (save_last) and the best is reloaded"],
          src=["config/default.yaml:29-33"])
    out = setup(plan)
    assert "WRONG" not in out and out.count("not yet checked") == 1                     # the amended line awaits a check


def test_changed_source_is_flagged_and_brief_starts_with_record(tmp_path, monkeypatch):
    plan = load(tmp_path)
    f = tmp_path / "cfg.yaml"
    f.write_text("a: 1\nmemmap: true\n")
    put(tmp_path)
    setup(plan, line=["the data is read through the memmap cache, not held in RAM"], src=["%s:2" % f])
    f.write_text("a: 1\nmemmap: false\n")
    e = plan.entry(plan.load()[0], "ent")
    assert "CITED LINE CHANGED" in plan.setup_text(e)
    monkeypatch.setattr(plan, "readers_index", lambda: "")
    b = plan.owner_brief(e)
    assert b.index("SETUP OF THIS ENTRY") < b.index("Entry: ent")
    put(tmp_path)                                                                         # none recorded: told to write it
    assert "none recorded" in plan.owner_brief(plan.entry(plan.load()[0], "ent"))


# ---- (b) hand-off claims carry evidence: real states of 2026-12-02..04 (briefs cc10, loop2, loop4)
LOOP2 = ("Maitre ftT seed reruns: 13 of 16 out on JZ (step 17 waits). "
         "Maitre scratch: 36 of 90 Maitre tags collected. "
         "D774 short reruns: 2 ran on CC (FA-ccin2p3-aa8f85de, 6c438b51, both clean).")
CC10 = ("Data gate on CC: 0 pools without a passing audit (FA-ccin2p3-aa37a128). "
        "Cache 16687 files, 3600 diagram sidecars and PE table already on JZ. "
        "dan_pid failed on the LLoCa-only assert; slim now supports it @c6d840a8b (tests/test_pid_dimless.py). "
        "NEXT: smoke4 ends, then the lr search.")


def test_uncited_claims_listed(tmp_path):
    plan = load(tmp_path)
    assert plan.uncited(LOOP2) == ["Maitre ftT seed reruns: 13 of 16 out on JZ (step 17 waits).",
                                   "Maitre scratch: 36 of 90 Maitre tags collected."]
    assert plan.uncited(CC10) == ["Cache 16687 files, 3600 diagram sidecars and PE table already on JZ."]
    assert plan.uncited("figures drawn") == []                                          # a heading, no claim
    assert plan.uncited("The 16 reruns are on JZ (`site runs --item loop_transfer_uudd`). "
                        "The cache rule is at config/amplitudes.yaml:61. Second seed: not checked.") == []


def test_handoff_refused_until_each_claim_cited(tmp_path):
    plan = load(tmp_path); put(tmp_path)
    h = lambda s: plan.cmd_handoff(argparse.Namespace(id="ent", state=s, decisions=None, ruled_out=None,
                                                      running="none", files=None, unsent=None))
    with pytest.raises(SystemExit) as x:
        h(LOOP2)
    assert "13 of 16 out on JZ" in str(x.value)
    h(LOOP2.replace("(step 17 waits)", "(`site runs --item loop_transfer_uudd`)").replace(
        "tags collected.", "tags collected (not checked)."))
    assert plan.entry(plan.load()[0], "ent")["handoff"]["state"].startswith("Maitre ftT")


# ---- (d) a question carries his decisions in his words and the earlier results
D111 = {"kind": "prefer", "in_force": True, "said_at": None, "covers": ["catalog_v3's one-loop pools store MadLoop's "
        "own finite part", "no heavy-quark mass-scheme shift on any leg"],
        "quote": "Why would we invent something if it's a settled convention? In any case, why would we add more "
                 "complexity to the target for no reason? Is there a reason to add it? Just do whatever is correct and simpler"}
ASK = "Scope: should catalog_v4's one-loop pools also store MadLoop's own finite part?"


def test_ask_refuses_a_decision_read_from_its_covers(tmp_path, monkeypatch):
    plan = load(tmp_path)
    monkeypatch.setattr(plan, "decision", lambda d: D111 if d == "D111" else None)
    # 2026-12 (agent-a4d6b61206a410633): "D111 settled this for catalog_v3 only", read from the covers
    why = plan.ask_prior_problem(ASK, "D111 settled this for catalog_v3 only; earlier result: sec:catalog-v3-loop in results.tex")
    assert "D111 is named without his words" in why and "Just do whatever is correct and simpler" in why
    assert plan.ask_prior_problem(ASK, "D111: \"Just do whatever is correct and simpler\"; earlier result: "
                                       "sec:catalog-v3-loop in results.tex") == ""
    assert "no earlier result" in plan.ask_prior_problem(ASK, "D111: \"Just do whatever is correct and simpler\"")
    assert "no decision" in plan.ask_prior_problem(ASK, "finding 2026-11-18 per-n lr searches")
    assert plan.ask_prior_problem(ASK, "no decision (searched site decisions for finite part, MadLoop); finding "
                                       "2026-11-18") == ""
    assert "not in the decisions registry" in plan.ask_prior_problem(ASK + " (D999)", "no decision; no earlier result")


def test_ask_records_and_lists_the_prior(tmp_path, monkeypatch):
    plan = load(tmp_path); put(tmp_path)
    monkeypatch.setattr(plan, "decision", lambda d: D111 if d == "D111" else None)
    monkeypatch.setattr(plan, "ask_settled", lambda *a: "")
    p = "D111: \"Just do whatever is correct and simpler\"; earlier result: sec:catalog-v3-loop in results.tex"
    plan.cmd_ask(argparse.Namespace(id="ent", ask=ASK, searched="site decisions FA (finite part, MadLoop) and CLAUDE.md; "
                                    "none settles catalog_v4", prior=p, blocks=None, blocks_steps=None, holds_all=None))
    e = plan.entry(plan.load()[0], "ent")
    assert e["ask_prior"] == p and e["asks"][-1]["prior"] == p


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


# ---- (c) the main session's message to Joaquin adds no technical words of its own (stop_conditions.own_words)
def own(text, records):
    sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
    import stop_conditions as sc
    recs = records + [{"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}]
    return sc.own_words({}, recs, spool="/nonexistent")[0]


HIS = {"type": "user", "message": {"content": "why is the checkpoint where the network collapses?"}}
BACK = ("The best checkpoint is the step of lowest aggregate val_loss_no_reg (experiment._result_extra); only it and the "
        "final model are kept, config/default.yaml:29-33, so a re-read at another step needs a rerun.")
HANDBACK = [{"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t1", "name": "SendMessage",
                                                           "input": {"to": "owner"}}]}},
            {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": BACK}]}}]


def test_own_technical_sentence_refused_relay_passes():
    # main:383694 (2026-12-04): the main session's own "a re-read without retraining", against the owner's "rerun"
    bad = own("Joaquin, the checkpoint is wherever sigma collapses, so the low-data runs can be re-read at step 4000 "
              "without retraining.", [HIS] + HANDBACK)
    assert bad and "number or code token" in bad[0]
    assert own("Joaquin, the owner's answer: " + BACK, [HIS] + HANDBACK) == []          # verbatim, with its source
    assert own("Joaquin, nothing new.", [HIS]) == []
    assert own("Joaquin, the V/B figures go to the owner for its caption first.", [HIS]) == []   # framing, no number
    long = "Joaquin, " + " ".join(["the owner thinks this matters a lot"] * 20)
    assert own(long, [HIS]) and "above 120" in own(long, [HIS])[0]
    # a file the main session reads itself is no relay source (its own reading of code or data)
    log = [{"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "b1", "name": "Bash",
                                                          "input": {"command": "sed -n 20,40p config/default.yaml"}}]}},
           {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "b1", "content": BACK}]}}]
    assert own("Joaquin, " + BACK, [HIS] + log)

    # the reads the rules oblige it to relay pass verbatim (reviewer's replay: a hold naming its items)
    dec = [{"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "s1", "name": "Bash",
            "input": {"command": "site decide FA --kind hold --quote x --covers loop_transfer_uudd,preproc_settle"}}]}},
           {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "s1",
            "content": "D790 recorded: hold covers items loop_transfer_uudd, preproc_settle"}]}}]
    assert own("Joaquin, recorded: hold covers items loop_transfer_uudd, preproc_settle", [HIS] + dec) == []


def test_unwithdraw_keeps_the_prior(tmp_path, monkeypatch):
    plan = load(tmp_path)
    put(tmp_path, asks=[{"ask": ASK, "at": "2026-12-04T10:00:00", "prior": "no decision; no earlier result",
                         "answered_at": "2026-12-04T11:00:00", "decision": "D1", "withdrawn_at": "2026-12-04T11:00:00"}])
    plan.cmd_unwithdraw(argparse.Namespace(id="ent", at="2026-12-04T10:00:00", why="wrongly withdrawn"))
    assert plan.entry(plan.load()[0], "ent")["ask_prior"] == "no decision; no earlier result"


def test_a_line_author_cannot_check(tmp_path, monkeypatch):
    plan = load(tmp_path); put(tmp_path, owner={"agent": "own1", "state": "working"})
    setup(plan, line=[SIGN[0]], src=[SIGN[1]])
    d, _ = plan.load(); plan.entry(d, "ent")["owner"]["agent"] = "own2"   # a later owner: own1 wrote the line
    put(tmp_path, owner={"agent": "own2", "state": "working"}, setup=plan.entry(d, "ent")["setup"])
    monkeypatch.setattr(plan, "subagent", lambda a: ("t", "p"))
    with pytest.raises(SystemExit):
        setup(plan, checked_by="own1")
    assert "checked by chk" in setup(plan, checked_by="chk")


def test_spool_path_exempt_and_quotes_verified(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
    import stop_conditions as sc
    (tmp_path / "1796384158_a7fc.txt").write_text(BACK)
    def run(text, spool):
        recs = [HIS, {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}]
        return sc.own_words({}, recs, spool=str(spool))[0]
    frame = "Joaquin, the owner's own sentences (`~/.local/share/ccorch/spool/FA/1796384158_a7fc.txt`):\n\n> "
    assert run(frame + BACK, tmp_path) == []                        # quoted, found verbatim in the spool file
    assert run(frame + BACK, tmp_path / "none")                     # same quote, in no hand-back: refused
    assert run(frame + BACK + " It reran at step 4000.", tmp_path)  # a number of its own still refuses
