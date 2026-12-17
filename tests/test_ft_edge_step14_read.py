"""ft_edge step 14: the width-dose searches enter cells.json with their width as arm and their own site, and
search_read pairs each width with the scratch search (G = width / scratch)."""
import json, os, sys, tempfile

HERE = os.path.join(os.path.dirname(__file__), "..", "analysis", "ft_edge")
sys.path.insert(0, HERE)
os.environ["FTEDGE_STEP"] = "14"
import cells as C  # noqa: E402
import search_read as S  # noqa: E402


def test_width_trials_arm_and_site():
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "a")); os.makedirs(os.path.join(d, "sweeps_local", "ftedge_s14_wsd0p3611_ee_ttbar_nlo"))
        tr = {"0": {"hp_idx": 1923, "status": "observed", "val_loss": 1e-7, "site": "jeanzay"},
              "1": {"hp_idx": 931, "status": "failed", "val_loss": None, "site": "lxplus"}}
        json.dump({"trials": tr}, open(os.path.join(d, "sweeps_local", "ftedge_s14_wsd0p3611_ee_ttbar_nlo", "driver_state.json"), "w"))
        A = C.A; C.A = os.path.join(d, "a")
        try:
            rows = list(C.search_trials("s14", "ee_ttbar_nlo", ["ftedge_s14_wsd0p3611_ee_ttbar_nlo"], own_site=True))
            cc = list(C.search_trials("s14", "ee_ttbar_nlo", ["ftedge_s14_wsd0p3611_ee_ttbar_nlo"]))
        finally:
            C.A = A
    assert [(r["arm"], r["site"]) for r in rows] == [("sd0p3611_t1923", "jeanzay")]   # the failed trial left out
    assert cc[0]["site"] == "ccin2p3"   # earlier steps keep CC


def test_each_width_against_scratch():
    reg = lambda m: {"all": m, "rest": m}
    tr = {"s14|ee_ttbar_nlo|3162|scr_t1915|s42": {"init": "scr", "val_mse": 1.0, "val_med": 1.0, "test": reg(1e-5)},
          "s14|ee_ttbar_nlo|3162|scr_t947|s42": {"init": "scr", "val_mse": 2.0, "val_med": 0.5, "test": reg(2e-5)}}
    for k, w in enumerate(S.WIDTHS14):
        tr[f"s14|ee_ttbar_nlo|3162|{w}_t{k}|s42"] = {"init": w, "val_mse": 1.0, "val_med": 1.0, "test": reg(1e-5 * (k + 1))}
    trials, band = S.trials, S.R.band
    S.trials, S.R.band = (lambda s, tg: (tr, {})), (lambda D: 2.38)
    cj = os.path.abspath(os.path.join(HERE, "data", "cells.json"))
    load = json.load
    json.load = lambda f: [{"set": "s14", "target": "ee_ttbar_nlo", "D": 3162.0}] if os.path.abspath(getattr(f, "name", "")) == cj else load(f)
    try:
        res = S.read()
    finally:
        S.trials, S.R.band, json.load = trials, band, load
    assert sorted(res) == sorted(f"s14|ee_ttbar_nlo|{w}" for w in S.WIDTHS14)
    G = [res[f"s14|ee_ttbar_nlo|{w}"]["pick"]["val_mse"]["G"]["all"] for w in S.WIDTHS14]
    assert [round(g, 6) for g in G] == [1, 2, 3, 4]   # each width's pick over scratch's pick (trial 1915)
    r4 = res["s14|ee_ttbar_nlo|sd5p474"]
    assert r4["n"] == {"scr": 2, "sd5p474": 1} and r4["pick"]["val_mse"]["class"] == "sd5p474 worse"
    assert r4["pick"]["val_med"]["trial"]["scr"].endswith("scr_t947|s42")


if __name__ == "__main__":
    test_width_trials_arm_and_site(); test_each_width_against_scratch(); print("ok")
