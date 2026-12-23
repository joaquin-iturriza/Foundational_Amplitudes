"""config/decided.yaml against config/, the sweep template, and the real departures of 2026-11-29..12-03 (guardrails C1,
C2): each replayed incident is refused, the current setup passes."""
import os, re, subprocess, sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, ROOT)
import decided  # noqa: E402


def flat(x, p=""):
    for k, v in (x or {}).items():
        if isinstance(v, dict):
            yield from flat(v, p + str(k) + ".")
        else:
            yield p + str(k), v


def composed(*ovr):
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=os.path.join(ROOT, "config"), version_base=None):
        from omegaconf import OmegaConf
        return dict(flat(OmegaConf.to_container(compose("amplitudes", overrides=list(ovr)), resolve=False)))


def at(commit, path):
    return yaml.safe_load(subprocess.run(["git", "-C", ROOT, "show", "%s:%s" % (commit, path)], capture_output=True,
                                         text=True, check=True).stdout)


def test_rows_name_a_decision():
    for r in decided.table():
        assert decided.DID.match(r["decision"]) and ("value" in r) != ("not" in r), r


def test_config_defaults_carry_decided_values():
    f = composed()
    f["model"] = "lgatr_slim"   # the defaults list's model group (config/amplitudes.yaml)
    assert decided.departures(f) == []
    assert decided.departures(composed("model=lloca"), rows=[r for r in decided.table() if r["key"] != "model"]) == []


def test_template_passes():
    assert decided.sweep_departures(yaml.safe_load(open(os.path.join(ROOT, "sweep", "sweep_config_jeanzay_template.yaml")))) == []


# --- replays of the review's mechanism C (backups/review_2026-12-03.txt)
def test_adamw_kept_after_d685_refused():
    # config/default.yaml at 61f66100c (12-01 13:53) kept AdamW after "The muon effect is significant, so that does become the default"
    f = dict(flat({"training": at("61f66100c", "config/default.yaml")["training"]}))
    assert any("training.optimizer" in x for x in decided.departures(f))


def test_per_process_standardization_default_refused():
    # config/amplitudes.yaml at 8b514162c: the loop-transfer runs standardized the target per process (D737)
    f = dict(flat({"data": at("8b514162c", "config/amplitudes.yaml")["data"]}))
    assert any("data.shared_standardization" in x for x in decided.departures(f))


def test_finetune_own_stats_refused():
    # the loop-transfer fine-tune configs at 8b514162c: fine_tune.target_stats own (D746)
    cfg = at("8b514162c", "sweep/sweep_config_ltumk_slim_ftTL_gg_ttbar_nlo_d8.yaml")
    assert any("fine_tune.target_stats" in x for x in decided.sweep_departures(cfg))


def test_settled_knobs_searched_refused():
    # the template before a06e1f407 still searched Muon weight decay and the final lr (D738)
    bad = decided.sweep_departures(at("58d9ffe1a", "sweep/sweep_config_jeanzay_template.yaml"))
    assert any("muon_weight_decay is searched" in x for x in bad) and any("eta_min is searched" in x for x in bad)


def test_quarter_length_search_refused():
    # the catalog lr search at 8eeace2b9 ran 33539 steps for a 134156-step production run
    cfg = at("8eeace2b9", "sweep/sweep_config_catcase_v4_qn.yaml")
    cfg["production_steps"] = 134156     # what gen_catalog_case now writes from its production T
    assert any("production run" in x for x in decided.sweep_departures(cfg))


def test_exempt_with_decision_passes():
    cfg = {"fixed_params": {"model": "lloca"}, "decided_exempt": {"model": "D747"}}
    assert decided.sweep_departures(cfg) == []
    assert decided.sweep_departures({"fixed_params": {"model": "lloca"}, "decided_exempt": {"model": "to compare with the old one"}})
    assert decided.sweep_departures({"fixed_params": {"model": "lloca"}, "decided_exempt": {"model": "D721"}})      # the rule itself


def test_current_catalog_config_passes():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "sweep", "sweep_config_catcase_v4_qn.yaml")))
    assert decided.sweep_departures(cfg) == []


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
    print("ok")


LTU = "sweep/sweep_config_ltumk_shstd_%s_uubar_ddbar_qcdborn_nlo_d7.yaml"


def test_vb_needs_its_u_and_r_factor_off_refused():
    # 2026-12-03 15:40: the factor keys are off under the V/B target (D968's V/B - U), on R they stay on (D706). The V/B
    # config of D760 itself carries no U: what D964 rules out since 2026-12-23
    vb, r = (at("c28d429b5", LTU % k) for k in ("scrvb16k", "scr16k"))
    assert [x.split("=")[0] for x in decided.sweep_departures(vb)] == ["data.target_loop_subtract"]
    assert "state U (one loop) or U2" in decided.sweep_departures(vb)[0]
    vb["fixed_params"]["data.target_loop_subtract"] = "U"
    assert decided.sweep_departures(vb) == []
    assert decided.sweep_departures(r) == []
    r["fixed_params"]["data.target_physics_factor"] = "false"
    assert any("target_physics_factor=false, but D706" in x for x in decided.sweep_departures(r))
    vb["fixed_params"]["data.target_over_born"] = "false"
    assert any("D706" in x for x in decided.sweep_departures(vb))


def test_vb_sweeps_since_d946_refused():
    # the V/B sweep configs written after "the preprocessing is V/B-U now, not V/B" (2026-12-14, D946, recorded for
    # loop_r alone)
    names = subprocess.run("git -C %s log 6e96ed514 --since=2026-12-14T17:53:08+0000 --diff-filter=AM --name-only --format= -- "
                           "'sweep/*.yaml' | sort -u" % ROOT, shell=True, capture_output=True, text=True).stdout.split()
    n = 0
    for f in names:
        r = subprocess.run(["git", "-C", ROOT, "show", "6e96ed514:" + f], capture_output=True, text=True)
        cfg = yaml.safe_load(r.stdout) if r.returncode == 0 else None
        fp = (cfg or {}).get("fixed_params") or {}
        if str(fp.get("data.target_over_born")).lower() != "true" or fp.get("data.target_loop_subtract"):
            continue
        n += 1
        assert any("D964" in x for x in decided.sweep_departures(cfg)), f
        fp["data.target_loop_subtract"] = "U"
        assert not any("D964" in x for x in decided.sweep_departures(cfg)), f
    assert n == 41      # a bare date in --since takes the clock time of the call: this read 32 at 23:30, 55 at midnight


def test_searched_when_key():
    row = [{"key": "a", "not": None, "decision": "D1", "when": {"b": True}}]
    assert decided.departures({}, rows=row, searched={"b"}) and not decided.departures({"b": False}, rows=row)


def test_null_spellings():
    row = [{"key": "a", "not": None, "decision": "D1"}]
    for v in (None, "null", "'null'", "None"):
        assert decided.departures({"a": v}, rows=row), v
    assert decided.departures({"a": "U"}, rows=row) == [] == decided.departures({}, rows=row)


def test_run_config_read():
    old = {"data": {"target_over_born": True, "target_physics_factor": False}, "model": {"_target_": "x"}}
    assert ["D964" in x for x in decided.run_departures(old)] == [True]
    old["data"]["target_loop_subtract"] = "U2"
    assert decided.run_departures(old) == []
    assert decided.run_departures({"data": {"target_over_born": False}}) == []       # a tree-level run


def test_named():
    ids = lambda t: {r["decision"] for r in decided.named(t)}
    assert ids("retrain on V/B at every size") == {"D964"} == ids("the target $V_2/B$ here")
    assert ids("V/B - U against $V/B-U$ and $V/B$ $-$ $U$") == set() == ids("V/B is out (D964)")
    assert ids("rescale off / on") == {"D561"} and ids("not rescaled sign steps") == set()


def test_batch_and_draw_rows():
    # D969 holds only where the batch was searched: no config is refused for its batch or for searching it (D649, D698)
    ids = lambda t: {r["decision"] for r in decided.named(t)}
    assert ids("a new batch-size search per size") == {"D969"} == ids("each arm at its searched batch") == ids("those BS searches")
    assert ids("the batch size search is out (D969)") == set() == ids("a batch of 12 runs, one search each")
    assert decided.departures({"training.batchsize": 512}) == [] == decided.departures({}, searched={"training.batchsize"})
    assert decided.departures({"data.train_draw": "seed"}) == [] == decided.departures({})
    assert decided.departures({"data.train_draw": "prefix"}) == ["data.train_draw=prefix, but D970 decided seed"]
    assert decided.departures({"data.train_draw": "prefix"}, {"data.train_draw": "D921"}) == []


def section(rev, study):
    t = subprocess.run(["git", "-C", ROOT, "show", rev + ":STUDIES.md"], capture_output=True, text=True, check=True).stdout
    return re.search(r"^## %s\b.*?(?=^## |\Z)" % study, t, re.S | re.M).group(0)


def test_study_reopened_on_a_settled_question_noted():
    # 2026-12-18: finetune_mechanism set running again on the momentum rescale, settled by D561 (2026-11-25), which was
    # recorded under selective_rescale and which the section did not name
    old, new = (section(r, "finetune_mechanism") for r in ("f37619089~1", "f37619089"))
    ids = lambda o, n: {r["decision"] for r in decided.reopened(o, n)}
    assert "D561" in ids(old, new)
    assert "D561" not in ids(old, new + "- decisions: D561\n")
    assert ids(new, new) == set() == ids("", new)        # a running study edited, a new study


def test_tf32_off_by_default():
    # D829: TF32 off in every run; docs/results.tex sec:tf32-eval
    assert composed()["training.allow_tf32"] is False
