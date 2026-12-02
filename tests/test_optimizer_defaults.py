"""CPU check (no torch) of the switch to Muon (the user, 2026-10-26, D155): the canonical sweep template pretrains and
fine-tunes with MuonAdamW (lr window from sweep/lr_law.py, tests/test_lr_law.py; muon_weight_decay 0.01 and cosanneal_eta_min 1e-8 fixed, D738);
tools/catalog_ft.py fine-tunes with MuonAdamW unless told otherwise; config/default.yaml is MuonAdamW with layer_decay 0.9 (D685, D687), and nothing forces a fine-tune onto AdamW.
    python tests/test_optimizer_defaults.py        (or pytest tests/test_optimizer_defaults.py)
"""
import _tmpdir  # noqa: F401  (temp files under one dir removed at exit)
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def test_template_muon():
    t = yaml.safe_load(open(os.path.join(ROOT, "sweep", "sweep_config_jeanzay_template.yaml")))
    assert t["fixed_params"]["training.optimizer"] == "MuonAdamW"
    ss = {s["name"]: s for s in t["search_space"]}
    assert "low" not in ss["training.lr"] and t["lr_law"]["d_train"] is None      # the window comes from lr_law
    assert list(ss) == ["training.lr"]                                              # D738: nothing else searched
    fp = t["fixed_params"]
    assert (fp["training.muon_weight_decay"], fp["training.cosanneal_eta_min"]) == (0.01, 1e-8)


def test_catalog_ft_default_muon():
    import tools.catalog_ft as cf
    src = open(cf.__file__).read()
    assert 'ap.add_argument("--optimizer", default="MuonAdamW"' in src
    cmd = cf.command("runs/x", "MuonAdamW", "r.yaml", 10, 176, "rd", "rd_result.json", "e")
    assert "training.optimizer=MuonAdamW" in cmd


def test_default_yaml_muon_and_no_forced_adamw():
    d = yaml.safe_load(open(os.path.join(ROOT, "config", "default.yaml")))
    assert d["training"]["optimizer"] == "MuonAdamW" and d["fine_tune"]["layer_decay"] == 0.9   # D685, D687
    assert (d["training"]["muon_weight_decay"], d["training"]["cosanneal_eta_min"]) == (0.01, 1e-8)   # D738
    assert "optimizer" not in d["fine_tune"]               # a fine-tune takes training.optimizer (its parent's config)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
