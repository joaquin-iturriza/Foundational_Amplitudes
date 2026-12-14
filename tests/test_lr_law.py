"""CPU check of sweep/lr_law.py (hp_defaults, D686/D687): the AdamW laws reproduce lr_rules.json's lr_at values, Muon
takes its factor, the template's window is [c/3, 3c], a fine-tune divides by the fixed factor, and the refusals.
    python tests/test_lr_law.py        (or pytest tests/test_lr_law.py)
"""
import copy
import math
import os
import sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import json  # noqa: E402
from sweep.lr_law import LAWS, apply_lr_law, lr_centre   # noqa: E402

TPL = yaml.safe_load(open(os.path.join(ROOT, "sweep", "sweep_config_jeanzay_template.yaml")))


def test_laws_are_lr_rules():
    d = json.load(open(os.path.join(ROOT, "analysis", "hp_defaults", "data", "lr_rules.json")))
    for r in d["rules"]:
        if r["setup"] != "AdamW, MSE, random":
            continue
        k = LAWS[r["setting"]]
        assert {c: k[c] for c in ("const", "t", "t2", "D", "B") if k[c]} == r["coef"], r["setting"]
        assert list(k["steps"]) == r["steps_range"], r["setting"]
    muon = d["muon_on_adamw_law"]["summary"]
    for st in ("scratch", "fine-tune"):
        assert math.isclose(LAWS[st]["muon"], muon[st]["median_ratio"], rel_tol=0.01), st
    assert LAWS["pretraining"]["muon"] == 1.0                                  # D686


def test_adamw_law_matches_lr_rules():
    # analysis/hp_defaults/data/lr_rules.json rules[*].lr_at at each setting's D_median
    assert math.isclose(lr_centre("pretraining", 10000, None, "AdamW"), 2.97944e-3, rel_tol=1e-3)
    # scratch: at D 7000 per process, one process, so B_eff = 3500 (the fit's median)
    assert math.isclose(lr_centre("scratch", 1000, 7000, "AdamW", n_processes=1), 4.55e-3, rel_tol=5e-3)
    # B_eff saturates at the batch: above 2 x 16384 events per process the scratch law no longer moves with D
    assert lr_centre("scratch", 1000, 1e5, "AdamW", n_processes=1) == lr_centre("scratch", 1000, 1e6, "AdamW", n_processes=1)
    assert math.isclose(lr_centre("fine-tune", 3000, 1000, "AdamW"), 3.52599e-3, rel_tol=1e-3)


def test_muon_factor():
    assert lr_centre("pretraining", 10000) == lr_centre("pretraining", 10000, optimizer="AdamW")
    # eight processes at 1000 events each run at B_eff 4000, not 500
    assert math.isclose(lr_centre("scratch", 3000, 1000, n_processes=8) / lr_centre("scratch", 3000, 1000, n_processes=1),
                        8 ** 0.3895, rel_tol=1e-9)
    assert math.isclose(lr_centre("scratch", 3000, 1000, n_processes=1) / lr_centre("scratch", 3000, 1000, "AdamW", n_processes=1), 6.12)


def test_template_window():
    cfg = apply_lr_law(dict(copy.deepcopy(TPL), lr_law={"setting": "scratch", "d_train": 1000, "n_processes": 1}))
    lr = next(e for e in cfg["search_space"] if e["name"] == "training.lr")
    c = lr_centre("scratch", 8000, 1000, n_processes=1)
    assert math.isclose(lr["low"], c / 3, rel_tol=1e-3) and math.isclose(lr["high"], 3 * c, rel_tol=1e-3)
    assert cfg["lr_law"]["applied"] == [lr["low"], lr["high"]]
    lr["low"] = 1e-9                                  # a widening after the fact is kept
    assert apply_lr_law(cfg)["search_space"][0]["low"] == 1e-9


def test_finetune_divides_by_fixed():
    cfg = copy.deepcopy(TPL)
    cfg["lr_law"] = {"setting": "fine-tune", "d_train": 100}
    cfg["search_space"] = [{"name": "fine_tune.lr_scale", "type": "float_log"}]
    cfg["fixed_params"]["training.lr"] = 2e-3
    e = apply_lr_law(cfg)["search_space"][0]
    assert math.isclose(math.sqrt(e["low"] * e["high"]), lr_centre("fine-tune", 8000, 100) / 2e-3, rel_tol=1e-3)


def test_refusals():
    with pytest.raises(ValueError, match="n_processes"):
        lr_centre("scratch", 1000, 1000)              # B_eff needs the process count
    cfg = dict(copy.deepcopy(TPL), lr_law={"setting": "scratch", "d_train": 1000, "n_processes": 1})
    cfg["search_space"].append({"name": "training.batchsize", "type": "categorical", "choices": [256, 1024]})
    with pytest.raises(ValueError, match="batch is searched"):
        apply_lr_law(cfg)
    cfg = dict(copy.deepcopy(TPL), lr_law={"setting": "scratch", "d_train": 1000, "n_processes": 1}, base_config="runs/x")
    del cfg["fixed_params"]["training.batchsize"]
    with pytest.raises(ValueError, match="base_config"):
        apply_lr_law(cfg)
    with pytest.raises(ValueError, match="d_train"):
        apply_lr_law(copy.deepcopy(TPL))              # the template's d_train must be set
    with pytest.raises(ValueError, match="outside"):
        lr_centre("pretraining", 200)
    cfg = copy.deepcopy(TPL)
    cfg["lr_law"] = {"setting": "fine-tune", "d_train": 100}
    with pytest.raises(ValueError, match="fixed_params"):
        apply_lr_law(cfg)                             # training.lr searched, lr_scale not fixed


def test_scaling_cells_get_their_own_window():
    from sweep.generate_scaling_sweep import _make_cell_cfg
    outer = dict(copy.deepcopy(TPL), n_trials_per_level=8, lr_law={"setting": "scratch", "d_train": 1000, "n_processes": 1})
    a, b = (_make_cell_cfg(outer, "ee_uu_91GeV_amplitudes", t, f"c{t}") for t in (1000, 8000))
    assert a["search_space"][0]["low"] != b["search_space"][0]["low"]
    assert "applied" not in outer["lr_law"] and "low" not in outer["search_space"][0]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_require_explicit_defaults():
    from sweep.lr_law import require_explicit_defaults
    ok = {"fixed_params": {"training.optimizer": "AdamW"}}
    assert require_explicit_defaults(ok) is ok
    with pytest.raises(SystemExit):
        require_explicit_defaults({"fixed_params": {}})
    ft = {"fixed_params": {"training.optimizer": "AdamW", "fine_tune.pretrained_path": "/x.pt"}}
    with pytest.raises(SystemExit):
        require_explicit_defaults(ft)
    ft["fixed_params"]["fine_tune.layer_decay"] = 1.0
    require_explicit_defaults(ft)
    require_explicit_defaults({"base_config": "/run", "fixed_params": {}})
    require_explicit_defaults(TPL)


def test_sigma_stage_base_needs_sigma_only_set():
    """fg_preproc 2026-12-14: fgft_* searches based on <parent>/sigma_stage trained only sigma (mu frozen)."""
    from sweep.lr_law import require_explicit_defaults
    with pytest.raises(SystemExit, match="sigma_stage"):
        require_explicit_defaults({"base_config": "${PROJECT_DIR}/runs/p/sigma_stage", "fixed_params": {}})
    require_explicit_defaults({"base_config": "/runs/p/sigma_stage/",
                               "fixed_params": {"training.heterosc_sigma_only": "false"}})


def test_require_audit_refuses_settled_search():
    from sweep.lr_law import require_audit
    require_audit(copy.deepcopy(TPL))
    bad = copy.deepcopy(TPL)
    bad["search_space"].append({"name": "training.cosanneal_eta_min", "type": "float_log", "low": 1e-10, "high": 1e-7})
    with pytest.raises(SystemExit, match="D738"):
        require_audit(bad)
