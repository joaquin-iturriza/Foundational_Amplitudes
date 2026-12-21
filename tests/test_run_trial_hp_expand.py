"""CPU check of sweep/run_trial.py parse_hp: a detached trial's --hp values get ${PROJECT_DIR} expanded as the sweep
config's fixed_params do (2026-12-21: six runs failed at init, InterpolationKeyError 'PROJECT_DIR', on
data.input_stats_from=${PROJECT_DIR}/runs/...); numbers and lists still YAML-read.
    python tests/test_run_trial_hp_expand.py        (or pytest)"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "sweep"))


def test_parse_hp_expands_project_dir():
    import run_trial as rt
    import siteconf
    hp = rt.parse_hp(["data.input_stats_from=${PROJECT_DIR}/runs/ltu_pre_vb_L22/trial_0000", "training.lr=1.5e-3",
                      "data.input_stats_parts=[tokenizer,momenta,mass]", "training.batchsize=50"])
    assert hp["data.input_stats_from"] == siteconf.PROJECT_DIR + "/runs/ltu_pre_vb_L22/trial_0000", hp
    assert "${" not in hp["data.input_stats_from"]
    assert hp["training.lr"] == 1.5e-3 and hp["training.batchsize"] == 50
    assert hp["data.input_stats_parts"] == ["tokenizer", "momenta", "mass"]


if __name__ == "__main__":
    test_parse_hp_expands_project_dir()
    print("ok")
