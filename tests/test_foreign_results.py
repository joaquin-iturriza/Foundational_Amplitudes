import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
from foreign_results import foreign  # noqa: E402


def test_replays_ftedge_s13_trial5(tmp_path):
    """trial 5 of ftedge_s13_spsrch kept ftedge_s6_scr trial_9742's value after the 2026-12-15 recollect of 4 others"""
    d = tmp_path / "ftedge_s13_spsrch_ee_ttbar_nlo"
    (d / "results").mkdir(parents=True)
    own = {"hp_idx": 21, "run_dir": "/x/runs/ftedge_s13_spsrch_ee_ttbar_nlo/trial_0021", "objective_value": 4.1e-9}
    bad = {"hp_idx": 9742, "run_dir": "/x/runs/ftedge_s6_scr_ee_ttbar_nlo/trial_9742", "objective_value": 2.5e-5}
    json.dump(own, open(d / "results" / "hp0021_t8500.json", "w"))
    json.dump(bad, open(d / "results" / "hp0535_t8500.json", "w"))
    json.dump({"trials": {"3": {"idx": 3, "hp_idx": 21, "t_steps": 8500, "status": "observed"},
                          "5": {"idx": 5, "hp_idx": 535, "t_steps": 8500, "status": "observed"},
                          "6": {"idx": 6, "hp_idx": 75, "t_steps": 8500, "status": "submitted"}}},
              open(d / "driver_state.json", "w"))
    got = foreign(str(d))
    assert [t["hp_idx"] for t, _ in got] == [535]
