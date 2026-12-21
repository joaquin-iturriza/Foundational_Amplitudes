"""tools/cfg_check.py and sweep/cfg_pairs.py (loop_transfer_uudd step 40, design rev 3): the step-35 drop_properties replay
(S at the D630 default against F with L22's []), the pair's declared set, the parent scope, resume, sigma stage, the
end-of-run record, --item on a toy registry."""
import copy
import json
import os
import sys

import pytest
import yaml

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R)
sys.path.insert(0, os.path.join(R, "sweep"))
import cfg_pairs  # noqa: E402
from tools import cfg_check as C  # noqa: E402

L22 = yaml.safe_load(open(f"{R}/tests/fixtures/ltu_pre_vb_L22_config.yaml"))   # runs/ltu_pre_vb_L22/trial_0000/config.yaml as saved on Jean Zay
SIX = ["baryon_number", "lepton_number", "spin_is_1.5", "spin_is_2", "spin_overflow", "color_overflow"]   # the D630 default
FT = cfg_pairs.EDGE_DECLARED["F"]


def write(d, cfg):
    os.makedirs(d, exist_ok=True)
    yaml.safe_dump(cfg, open(os.path.join(d, "config.yaml"), "w"))
    return d


@pytest.fixture
def runs(tmp_path):
    """the parent L22 (on disk), F (a fine-tune of it, [] restored from it) and S (from scratch at the new default)"""
    p = write(str(tmp_path / "L22"), L22)
    F = copy.deepcopy(L22)
    F["fine_tune"]["pretrained_path"] = f"{p}/models/model_run0_best.pt"
    F["fine_tune"]["lr_scale"] = 1.0
    S = copy.deepcopy(L22)
    S["data"]["drop_properties"] = SIX
    return dict(tmp=tmp_path, L22=p, F=F, S=S, Fdir=write(str(tmp_path / "F"), F), Sdir=str(tmp_path / "S"))


def env(control="", declared=()):
    return {"CFG_CONTROL": control, "CFG_DECLARED": ",".join(declared)}


def keys(rec):
    return sorted({x[1] for x in rec["stop"]})   # x = [reference, key, run value, reference value]


def test_s_against_f_stops_on_drop_properties_only(runs):
    rec = C.check_run(runs["S"], None, runs["Sdir"], env=env(runs["Fdir"], FT))
    assert keys(rec) == ["data.drop_properties"]
    assert json.load(open(f"{runs['Sdir']}/cfg_check.json"))["stop"]   # recorded


def test_override_empty_list_passes(runs):
    runs["S"]["data"]["drop_properties"] = []   # ++data.drop_properties=[] as S's arm override
    assert C.check_run(runs["S"], None, runs["Sdir"], env=env(runs["Fdir"], FT))["stop"] == []


def test_declared_drop_properties_passes_and_a_pin_of_another_key_does_not(runs):
    assert C.check_run(runs["S"], None, runs["Sdir"], env=env(runs["Fdir"], FT + ["data.drop_properties"]))["stop"] == []
    runs["S"]["data"]["signedlog_quantile"] = 0.5   # a fixed_params-style pin: never declared by itself
    rec = C.check_run(runs["S"], None, runs["Sdir"], env=env(runs["Fdir"], FT + ["data.drop_properties"]))
    assert keys(rec) == ["data.signedlog_quantile"]


def test_pair_declared_sets_come_from_the_arm_table():
    j = lambda arm, hp: dict(k=4, arm=arm, seed=42, sweep=f"sw_{arm}", hp=hp, idx=0, source="runs/s/trial_1")
    jobs = [j("S", {"training.lr": 1, "training.batchsize": "12"}), j("F", {"training.lr": 2, "training.batchsize": "12"}),
            j("SP", {"training.lr": 1, "training.batchsize": "12", "data.drop_properties": "[]"})]
    assert cfg_pairs.edge(jobs[2], jobs)[2] == ["data.target_stats_from"]   # the drop_properties pin is not declared
    assert cfg_pairs.edge(jobs[0], jobs)[2][-1] == "training.lr" and "data.drop_properties" not in cfg_pairs.edge(jobs[0], jobs)[2]
    assert cfg_pairs.env_args("a/b", ["x", "y"]) == ["--env", "CFG_CONTROL=a/b", "--env", "CFG_DECLARED=x,y"]
    assert cfg_pairs.add_env(["site", "submit", "--", "job"], "c", [])[2:] == ["--env", "CFG_CONTROL=c", "--", "job"]


def test_fine_tune_against_its_parent_passes_on_the_inherited_scope(runs):
    rec = C.check_run(runs["F"], None, runs["tmp"] / "F", env=env())
    assert rec["stop"] == [] and rec["parent"]["path"].endswith("L22/config.yaml")


def test_parent_scope_difference_stops_and_model_block_is_a_note(runs):
    runs["F"]["data"]["drop_properties"] = SIX
    runs["F"]["model"]["net"]["num_heads"] = 99
    rec = C.check_run(runs["F"], None, runs["tmp"] / "F2", env=env())
    assert keys(rec) == ["data.drop_properties"] and any("model.net.num_heads" in n for n in rec["parent"]["notes"])


def test_key_missing_in_parent_is_noted_not_a_stop(runs):
    runs["F"]["data"]["a_new_key"] = 1
    rec = C.check_run(runs["F"], None, runs["tmp"] / "F3", env=env())
    assert rec["stop"] == [] and any("data.a_new_key" in n for n in rec["parent"]["notes"])


def test_parent_config_missing_is_a_stop(runs):
    os.remove(f"{runs['L22']}/config.yaml")
    rec = C.check_run(runs["F"], None, runs["tmp"] / "F4", env=env())
    assert rec["stop"] and "not found" in rec["stop"][0][2]


def test_resumed_segment_compared_with_the_previous_one(runs):
    d = write(str(runs["tmp"] / "seg"), runs["S"])   # segment 0's config.yaml
    prev = yaml.safe_load(open(f"{d}/config.yaml"))   # read before this segment overwrites it (full_run's order)
    seg1 = copy.deepcopy(runs["S"])
    seg1["data"]["drop_properties"] = []   # a default changed between the segments
    seg1["training"]["iterations"] = 5     # a segment counter: not a difference
    yaml.safe_dump(seg1, open(f"{d}/config.yaml", "w"))   # segment 1 overwrites it
    assert keys(C.check_run(seg1, prev, d, env=env())) == ["data.drop_properties"]
    assert C.check_run(seg1, yaml.safe_load(open(f"{d}/config.yaml")), d, env=env())["stop"] == []   # why the copy is read first
    src = open(f"{R}/base_experiment.py").read()
    body = src[src.index("    def full_run"):]
    assert body.index("prev_cfg =") < body.index('_save_config("config.yaml")') < body.index("self._cfg_check(prev_cfg,")


def test_sigma_stage_is_skipped(runs):
    s = copy.deepcopy(runs["S"])
    s["training"]["heterosc_sigma_only"] = True
    rec = C.check_run(s, None, runs["Sdir"], env=env(runs["Fdir"], FT))
    assert rec["stop"] == [] and "checked by the main run" in json.load(open(f"{runs['Sdir']}/cfg_check.json"))["skipped"]


def test_end_of_run_difference_is_recorded_only(runs, capsys):
    C.check_run(runs["S"], None, runs["Sdir"], env=env("nonexistent_ctl"))   # start: the control was not there
    rec = C.check_run(runs["S"], None, runs["Sdir"], when="end", env=env(runs["Fdir"], FT))
    out = json.load(open(f"{runs['Sdir']}/cfg_check.json"))
    assert out["end"]["diff"] == ["data.drop_properties"] and "when" in out   # the start's record kept, the end added
    assert "CFG_CHECK DIFF data.drop_properties" in capsys.readouterr().out


def test_run_stops_only_when_cfg_check_stop_is_true(runs):
    pytest.importorskip("torch")
    from omegaconf import OmegaConf
    import base_experiment as B
    class X:
        is_main_process = lambda self: True
    x = X(); x.cfg = OmegaConf.create(dict(runs["S"], run_dir=runs["Sdir"], save=True))
    os.environ.update(CFG_CONTROL=runs["Fdir"], CFG_DECLARED=",".join(FT))
    B.BaseExperiment._cfg_check(x)   # cfg_check.stop absent/false: records
    x.cfg.cfg_check = {"stop": True}
    with pytest.raises(RuntimeError, match="data.drop_properties"):
        B.BaseExperiment._cfg_check(x)
    B.BaseExperiment._cfg_check(x, None, "end")   # the end never stops


def test_item_mode_reports_an_unchecked_pair_and_a_difference(runs):
    cfgs = {"s1": {"runs/S/config.yaml": C.flat(runs["S"]), "runs/F/config.yaml": C.flat(runs["F"])}}
    fetch = lambda site, paths: {p: cfgs[site].get(p) for p in paths}
    pairs = [dict(run="runs/S", site="s1", control="runs/F", declared=FT),
             dict(run="runs/S", site="s1", control="runs/missing", declared=[])]
    lines, bad = C.item_check(pairs, fetch)
    assert bad == 2 and any(l.startswith("UNCHECKED") and "runs/missing" in l for l in lines)
    assert any(l.startswith("DIFF") and "data.drop_properties" in l for l in lines)


def test_hydra_accepts_the_cfg_check_overrides():
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=f"{R}/config", version_base=None):
        assert compose("amplitudes").cfg_check.stop is False
        assert compose("amplitudes", overrides=["cfg_check.stop=true"]).cfg_check.stop is True


def test_nothing_compared_writes_no_file_and_an_unreadable_previous_segment_is_recorded(runs):
    d = str(runs["tmp"] / "none")
    assert C.check_run(runs["S"], None, d, env=env())["stop"] == [] and not os.path.exists(f"{d}/cfg_check.json")
    C.check_run(runs["S"], None, d, env=env(), prev_error="previous segment's config.yaml unreadable")
    assert json.load(open(f"{d}/cfg_check.json"))["errors"]


def test_other_ranks_do_not_check(runs):
    pytest.importorskip("torch")
    from omegaconf import OmegaConf
    import base_experiment as B
    class X:
        is_main_process = lambda self: False
    x = X(); x.cfg = OmegaConf.create(dict(runs["S"], run_dir=runs["Sdir"], save=True, cfg_check={"stop": True}))
    os.environ.update(CFG_CONTROL=runs["Fdir"])
    B.BaseExperiment._cfg_check(x)   # would raise on the main rank
    assert not os.path.exists(f"{runs['Sdir']}/cfg_check.json")
