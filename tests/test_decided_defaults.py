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
    assert decided.sweep_departures({"fixed_params": {"model": "lloca"}, "decided_exempt": {"model": "yes"}})


def test_current_catalog_config_passes():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "sweep", "sweep_config_catcase_v4_qn.yaml")))
    assert decided.sweep_departures(cfg) == []


def test_overrides_parsed():
    o = decided.overrides("FOO=1 python run.py training.optimizer=AdamW ++fine_tune.target_stats=own -m x\n# model=lloca\nX=${A/ema=*/ema=true} y=$x model=$M")
    assert o == {"training.optimizer": "AdamW", "fine_tune.target_stats": "own"}


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
    print("ok")


def test_vb_target_passes_and_r_factor_off_refused():
    # 2026-12-03 15:40: drive.py refused the V/B scratch config of D760 (factor keys false under data.target_over_born,
    # D702/D748: V/B is Joaquin's one-loop target there); the R cells with the factor off stay refused (D706)
    vb = at("c28d429b5", "sweep/sweep_config_ltumk_shstd_scrvb16k_uubar_ddbar_qcdborn_nlo_d7.yaml")
    assert decided.sweep_departures(vb) == []
    r = at("c28d429b5", "sweep/sweep_config_ltumk_shstd_scr16k_uubar_ddbar_qcdborn_nlo_d7.yaml")
    assert decided.sweep_departures(r) == []
    r["fixed_params"]["data.target_physics_factor"] = "false"
    assert any("target_physics_factor=false, but D706" in x for x in decided.sweep_departures(r))
    vb["fixed_params"]["data.target_over_born"] = "false"
    assert any("D706" in x for x in decided.sweep_departures(vb))


def test_tf32_off_by_default():
    # D829: TF32 off in every run; docs/results.tex sec:tf32-eval
    assert composed()["training.allow_tf32"] is False
