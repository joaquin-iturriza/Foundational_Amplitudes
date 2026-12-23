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


def _exp(cfg, run_dir, warm=False):
    from omegaconf import OmegaConf
    class X:
        is_main_process = lambda self: True
    x = X(); x.cfg = OmegaConf.create(dict(cfg, run_dir=run_dir, save=True)); x.warm_start = warm
    return x


def test_a_control_difference_stops_a_first_segment_whatever_cfg_check_stop_says(runs, monkeypatch):
    pytest.importorskip("torch")
    import base_experiment as B
    monkeypatch.setenv("CFG_CONTROL", runs["Fdir"]); monkeypatch.setenv("CFG_DECLARED", ",".join(FT))
    monkeypatch.setenv("CFG_ITEM", "loop_transfer_uudd")
    for blk in ({}, {"cfg_check": {"stop": False}}, {"cfg_check": {"stop": True}}):   # absent, as saved (job_rerun_trial), on
        with pytest.raises(RuntimeError, match="data.drop_properties"):
            B.BaseExperiment._cfg_check(_exp(dict(runs["S"], **blk), runs["Sdir"]))
    B.BaseExperiment._cfg_check(_exp(dict(runs["S"], cfg_check={"stop": False}), runs["Sdir"], warm=True))   # resumed: records
    B.BaseExperiment._cfg_check(_exp(runs["S"], runs["Sdir"]), None, "end")   # the end never stops
    monkeypatch.setenv("CFG_CONTROL", str(runs["tmp"] / "no_such_control"))   # found False: no stop
    B.BaseExperiment._cfg_check(_exp(runs["S"], runs["Sdir"]))


@pytest.mark.parametrize("item", ["kit_twoloop_data", None])   # uncalibrated, unknown
def test_a_control_difference_of_an_uncalibrated_or_unknown_item_is_recorded_not_stopped(runs, monkeypatch, item):
    pytest.importorskip("torch")
    import base_experiment as B
    monkeypatch.setenv("CFG_CONTROL", runs["Fdir"]); monkeypatch.setenv("CFG_DECLARED", ",".join(FT))
    monkeypatch.delenv("CFG_ITEM", raising=False)
    if item:
        monkeypatch.setenv("CFG_ITEM", item)
    B.BaseExperiment._cfg_check(_exp(runs["S"], runs["Sdir"]))
    assert json.load(open(f"{runs['Sdir']}/cfg_check.json"))["stop"]


def test_add_env_names_the_item_from_the_submit_command():
    assert cfg_pairs.add_env(["site", "submit", "--item", "i1", "--", "job"], "c", [])[-5:] == ["--env", "CFG_CONTROL=c", "--env", "CFG_ITEM=i1", "--", "job"][-5:]
    assert "CFG_ITEM=i2" in cfg_pairs.add_env(["site", "submit", "--item=i2", "--", "job"], "c", [])
    assert "CFG_ITEM=i1" not in " ".join(cfg_pairs.add_env(["site", "submit", "--item", "i1", "--", "job"], None, []))


def test_parent_and_segment_differences_are_recorded_not_stopped(runs, monkeypatch):
    pytest.importorskip("torch")
    import base_experiment as B
    monkeypatch.delenv("CFG_CONTROL", raising=False); monkeypatch.delenv("CFG_DECLARED", raising=False)
    F = copy.deepcopy(runs["F"]); F["data"]["drop_properties"] = SIX   # against L22's []: a parent-scope difference
    d = str(runs["tmp"] / "Fp")
    B.BaseExperiment._cfg_check(_exp(F, d))
    assert json.load(open(f"{d}/cfg_check.json"))["stop"][0][0] == "parent"
    prev = copy.deepcopy(runs["F"]); prev["training"]["lr"] = 123.0   # the previous segment's config differs
    d2 = str(runs["tmp"] / "Fs")
    B.BaseExperiment._cfg_check(_exp(runs["F"], d2, warm=True), prev)
    assert any(x[0] == "previous segment" for x in json.load(open(f"{d2}/cfg_check.json"))["stop"])
    with pytest.raises(RuntimeError):   # under cfg_check.stop true every kind stops
        B.BaseExperiment._cfg_check(_exp(dict(F, cfg_check={"stop": True}), d))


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


# ---- step 40 (a), analysis/loop_transfer_uudd/step40a_design.txt rev 2: step 35's S and F d4 as saved on CC ----
S35 = C.flat(yaml.safe_load(open(f"{R}/tests/fixtures/ltumk_edge_scr_d4_trial_0200_config.yaml")))   # trial_0200 (idx+200)
F35 = C.flat(yaml.safe_load(open(f"{R}/tests/fixtures/ltumk_edge_ft_d4_trial_0210_config.yaml")))    # trial_0210
TARGET8 = ["data.diagram_skip_loop_lines", "data.target_over_born_on_r", "data.target_over_born_tree_r",
           "data.target_physics_antenna", "data.target_physics_dim_only", "data.target_physics_factor",
           "data.target_physics_iden", "data.target_physics_orders"]
D35 = FT + ["training.lr"]   # the pair's declared set in sweeps_local/cfg_pairs_loop_transfer_uudd.json (its own lr)


def nest(f):
    out = {}
    for k, v in f.items():
        d = out
        *ps, last = k.split(".")
        for p in ps:
            d = d.setdefault(p, {})
        d[last] = v
    return out


def stats(d, **kw):
    os.makedirs(d, exist_ok=True)
    json.dump(kw, open(os.path.join(d, "data_stats.json"), "w"))
    return d


@pytest.fixture
def pair35(tmp_path):
    """L22 on disk with its data_stats.json (diagram_skip_loop_lines false), F35 a fine-tune of it, S35 from scratch"""
    p = stats(write(str(tmp_path / "L22"), L22), diagram_skip_loop_lines=False)
    F = dict(F35, **{"fine_tune.pretrained_path": f"{p}/models/model_run0_best.pt"})
    return dict(tmp=tmp_path, L22=p, F=F, S=dict(S35), Fdir=write(str(tmp_path / "F"), nest(F)),
                Sdir=write(str(tmp_path / "S"), nest(S35)))


def test_raw_pair_differs_on_the_eight_target_keys():   # the calibration's finding, before the resolution
    assert {k for k in TARGET8 if not C.same(k, S35.get(k), F35.get(k))} == set(TARGET8)


def test_step35_s_against_f_passes_both_ways(pair35):
    rec = C.check_run(nest(pair35["S"]), None, str(pair35["tmp"] / "Srun"), env=env(pair35["Fdir"], D35))
    assert keys(rec) == []
    notes = rec["controls"][pair35["Fdir"]]["notes"]
    assert sum(C.INERT in n for n in notes) == 7   # the R keys; the diagram key resolved to L22's False
    rec = C.check_run(nest(pair35["F"]), None, str(pair35["tmp"] / "Frun"), env=env(pair35["Sdir"], D35))
    assert keys(rec) == []


def test_step35_first_attempt_stops_on_drop_properties_only(pair35):
    S = dict(pair35["S"], **{"data.drop_properties": SIX})
    assert keys(C.check_run(nest(S), None, None, env=env(pair35["Fdir"], D35))) == ["data.drop_properties"]


def test_a_pool_moved_onto_r_stops(pair35):
    F = dict(pair35["F"], **{"data.target_over_born_on_r": ["uubar_ddbarg_qcdborn_nlo"]})   # F's pool on R
    r = C.compare(pair35["S"], F, D35)
    assert r["stop"][0][0] == "target per pool (V/B, R) (derived)"
    assert {k for k, *_ in r["stop"][1:]} == set(TARGET8)   # the raw keys compared again (the diagram key unresolved here)


def test_a_tree_pool_counts_on_r():
    t = C.pool_targets({"data.dataset": ["ee_uu", "ee_uu_nlo", "uubar_ddbar_nlo"], "data.target_over_born": True,
                        "data.target_over_born_tree_r": True, "data.target_physics_factor": True,
                        "data.target_over_born_on_r": ["ee_uu_nlo"]})
    assert t == {"ee_uu": (False, True), "ee_uu_nlo": (False, True), "uubar_ddbar_nlo": (True, False)}


def test_own_stats_fine_tunes_differing_in_the_factor_stop(pair35):
    """the head map (base_experiment._map_head_to_own_stats) reads target_physics_factor even with no pool on R"""
    A = dict(pair35["F"], **{"fine_tune.target_stats": "own"})
    B = dict(A, **{"data.target_physics_factor": False, "data.target_over_born_tree_r": False})
    r = C.compare(A, B, [])
    assert [k for k, *_ in r["stop"]] == ["data.target_physics_factor"]
    A2, B2 = (dict(x, **{"fine_tune.target_stats": "parent_shared"}) for x in (A, B))
    assert C.compare(A2, B2, [])["stop"] == []


def test_skip_loop_lines_null_resolution(pair35):
    t = pair35["tmp"]
    new = dict(pair35["S"], **{"data.diagram_skip_loop_lines": None})   # from scratch, null: True
    assert C.resolve_skip(new, None, None)[C.SKIP] is True
    rec = C.check_run(nest(new), None, None, env=env(pair35["Fdir"], D35))
    assert keys(rec) == [C.SKIP]   # True against F's False (L22's)
    # a fine-tune of F (null) with F's data_stats.json: F's recorded value, at any depth
    fdir = stats(str(t / "Frun2"), diagram_skip_loop_lines=True)
    G = dict(pair35["F"], **{"fine_tune.pretrained_path": f"{fdir}/models/model_run0_best.pt"})
    assert C.resolve_skip(G, None, C.stats_skip(fdir))[C.SKIP] is True
    # parent's stats unknown: left null, the raw difference stops
    assert C.resolve_skip(G, None, None)[C.SKIP] is None


def test_item_mode_resolves_from_the_fetched_stats(pair35):
    rel_l22 = "runs/L22"
    F = dict(pair35["F"], **{"fine_tune.pretrained_path": f"/site/x/{rel_l22}/models/model_run0_best.pt"})
    files = {"runs/S/config.yaml": pair35["S"], "runs/F/config.yaml": F, f"{rel_l22}/config.yaml": C.flat(L22),
             f"{rel_l22}/data_stats.json": {"diagram_skip_loop_lines": False}}
    fetch = lambda site, paths: {p: files.get(p) for p in paths}
    lines, bad = C.item_check([dict(run="runs/S", site="s", control="runs/F", declared=D35),
                               dict(run="runs/F", site="s", control="runs/S", declared=D35)], fetch)
    assert bad == 0, lines
    files.pop(f"{rel_l22}/data_stats.json")   # the parent's stats not readable: the diagram key stops
    lines, bad = C.item_check([dict(run="runs/S", site="s", control="runs/F", declared=D35)], fetch)
    assert bad == 1 and any(C.SKIP in l for l in lines if l.startswith("DIFF"))


def test_item_mode_skips_a_sigma_stage(runs):
    sig = dict(C.flat(runs["F"]), **{"training.heterosc_sigma_only": True, "training.iterations": 250})
    files = {"runs/F/sigma_stage/config.yaml": sig, "runs/F/config.yaml": C.flat(runs["F"])}
    lines, bad = C.item_check([dict(run="runs/F/sigma_stage", site="s", control="runs/F", declared=[])],
                              lambda site, paths: {p: files.get(p) for p in paths})
    assert bad == 0 and lines[0].startswith("skip")


def test_controls_on_other_pools_compare_raw_and_a_stale_stats_file_is_not_read_at_start(tmp_path):
    a = {"data.dataset": ["ee_uu"], "data.target_over_born": False, "data.target_physics_factor": False}
    assert C.compare(a, dict(a, **{"data.dataset": ["ee_dd"]}))["stop"] == []
    d = stats(str(tmp_path / "run"), diagram_skip_loop_lines=False)   # an earlier attempt's file in a fresh run's dir
    fresh = nest({"data.diagram_skip_loop_lines": None, "warm_start_idx": None})
    ctl = write(str(tmp_path / "ctl"), nest({"data.diagram_skip_loop_lines": True}))
    assert C.check_run(fresh, None, d, env=env(ctl))["stop"] == []   # the run uses True, as the control
    json.dump([1], open(os.path.join(d, "data_stats.json"), "w"))     # valid JSON, not an object
    assert C.stats_skip(d) is None


def test_a_grow_width_fine_tune_passes_against_its_parent(runs):
    """R6's grow_width case on L22 (no grow_width run keeps a saved config.yaml on CC or Jean Zay, 2026-12-22): the
    doubled heads are a model.* note against the parent, fine_tune.grow_width outside the parent scope"""
    runs["F"]["fine_tune"]["grow_width"] = True
    runs["F"]["model"]["net"]["num_heads"] = 2 * int(runs["F"]["model"]["net"]["num_heads"])
    rec = C.check_run(runs["F"], None, runs["tmp"] / "Fg", env=env())
    assert rec["stop"] == [] and any("model.net.num_heads" in n for n in rec["parent"]["notes"])


# ---- the shared-start note (loop_transfer_uudd step 42 (b), design rev 2) ----

def _chain(**over):
    """from scratch S42, S43; parent P (seed 42), its fine-tune F, F's fine-tune G, F with fresh weights N (seed 43)"""
    m = {"model.width": 128, "training.dtype": "float32"}
    ft = lambda p, s, **kw: dict(m, seed=s, **{"fine_tune.pretrained_path": f"/site/FA/{p}/models/model_run0_best.pt"}, **kw)
    f = {"runs/S42": dict(m, seed=42), "runs/S43": dict(m, seed=43), "runs/P": dict(m, seed=42), "runs/F": ft("runs/P", 44),
         "runs/G": ft("runs/F", 43), "runs/N": ft("runs/P", 42, **{"fine_tune.shrink_perturb": [0.0, 1.0]})}
    f.update(over)
    return {f"{k}/config.yaml": v for k, v in f.items() if v is not None}


def _notes(files, run, control):
    lines, bad = C.item_check([dict(run=run, site="a", control=control, control_site="b", declared=["fine_tune", "seed"])],
                              lambda site, paths: {p: files.get(p) for p in paths})
    return [l for l in lines if l.startswith("note") and " is at seed " in l], bad


def test_shared_start_is_noted_both_ways_and_through_a_chain():
    f = _chain()
    for a, b in (("runs/F", "runs/S42"), ("runs/S42", "runs/F"), ("runs/S42", "runs/G"), ("runs/G", "runs/S42")):
        n, _ = _notes(f, a, b)
        assert len(n) == 1 and n[0].startswith("note runs/S42 is at seed 42") and "runs/P" in n[0] and C.SAME_DRAW in n[0], (a, b, n)


def test_shared_start_not_noted_without_a_tie():
    f = _chain()
    for a, b in (("runs/F", "runs/S43"), ("runs/S42", "runs/P"), ("runs/F", "runs/P"), ("runs/F", "runs/G"), ("runs/N", "runs/F"), ("runs/N", "runs/S42")):
        assert _notes(f, a, b)[0] == [], (a, b)
    tied = dict(f["runs/N/config.yaml"], seed=41)   # fresh weights at seed + 1 = 42, the parent's
    assert len(_notes(_chain(**{"runs/N": tied}), "runs/N", "runs/F")[0]) == 1


def test_shared_start_names_a_model_difference_and_a_missing_ancestor_is_no_problem():
    f = _chain(**{"runs/S42": {"model.width": 64, "training.dtype": "float32", "seed": 42}})
    n, _ = _notes(f, "runs/S42", "runs/F")
    assert "differs in model.width" in n[0] and C.SAME_DRAW not in n[0]
    assert _notes(_chain(), "runs/S42", "runs/F")[1] == 0
    n, bad = _notes(_chain(**{"runs/P": None}), "runs/S42", "runs/F")
    assert n == [] and bad == 0
    loop = _chain(**{"runs/P": dict(_chain()["runs/F/config.yaml"])})
    assert _notes(loop, "runs/S42", "runs/F") == ([], 0)


def test_parent_seed_line_at_start_only_and_its_error_keeps_the_control_stop(runs, monkeypatch, capsys):
    d = str(runs["tmp"] / "ps")
    rec = C.check_run(runs["F"], None, d, env=env())
    out = capsys.readouterr().out
    assert rec["parent_seed"][0] == L22["seed"] and f"CFG_CHECK PARENT_SEED {L22['seed']} " in out
    own = copy.deepcopy(runs["F"])   # fresh weights: the run is its own origin, no parent seed to name
    own["fine_tune"]["shrink_perturb"] = [0.0, 1.0]
    assert "parent_seed" not in C.check_run(own, None, d, env=env())
    C.check_run(runs["F"], None, d, "end", env=env())
    assert "PARENT_SEED" not in capsys.readouterr().out
    ctl = write(str(runs["tmp"] / "ctl"), runs["S"])
    want = C.check_run(runs["F"], None, d, env=env(ctl))["stop"]
    monkeypatch.setattr(C, "origin", lambda *a: 1 / 0)
    rec = C.check_run(runs["F"], None, d, env=env(ctl))
    assert want and rec["stop"] == want and any("parent seed" in e for e in rec["errors"])


def test_collect_run_reads_the_parent_seed_line_once():
    from tools.collect_run import parse_log
    l = "CFG_CHECK PARENT_SEED 42 runs/P: a from-scratch run at seed 42"
    p = parse_log(f"[2026-12-23 10:00:00] INFO {l}\n{l}\nTraining\n")
    assert p["parent_seed"] == ["42 runs/P: a from-scratch run at seed 42"] and p["tracebacks"] == []
