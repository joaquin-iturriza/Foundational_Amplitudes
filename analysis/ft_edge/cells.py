"""Plan ft_edge step 1: every fine-tune-against-scratch cell already run, as run directories on the sites, for the
re-read in relative measures (reread.py). One row per run: set, target, D (training events), arm, seed, run_dir, site, and
the numbers its study recorded for it (`recorded`: test MSE(ln), the best standardised validation MSE, median |Delta|),
which the re-read must reproduce (readout.py).

  dsave   pretrain_data_saving stage 2 (analysis/data_saving/data/stage2_readout.json): 6 targets x D = 10..1e5,
          fine-tune (ft) and scratch (scr), each cell its 8-trial search's best (best_hp)
  restart finetune_mechanism's restart test (data/restart_test.json): b b~ > Z Z tree, D = 100, 316, 3162, the six
          restart arms and WSD scratch (S), each its search's best
  zng4g   finetune_mechanism's q q~ > Z+4g at 1e4 events, batch 2048 and 128: F (fine-tune of the W parent), Fn (from
          the parent without the two input settings), Sf (scratch with both settings, searched), S (scratch, the D507
          cell / hp0078 at b128), three seeds each (42 = the search's chosen trial)
  nullp   pretrain_data_saving's null-parent 2x2 (data_saving/data/nullparent_runs.json): e+e- -> t t~ tree and one
          loop, D = 316..1e4, through the fine-tune configs at the stage-2 scratch best's HPs: null (every parameter a
          fresh init, shrink_perturb [0,1]) and pre (the parent's weights); seed 42; their scratch is dsave's scr cell
The transfer grid and the ladder are re-read by plan entry transfer_relmeasure (its outputs are taken as they are);
ft_harm's first-round small-D models were deleted (D149) and cannot be re-read.

    python3 analysis/ft_edge/cells.py   -> data/cells.json
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.dirname(HERE)
CC = "/sps/lpnhe/jiturrizaramirez01/Foundational_Amplitudes/"


def rel(d):
    for p in (CC, "/eos/user/j/joiturri/Foundational_Amplitudes/"):
        if d.startswith(p):
            return d[len(p):], ("ccin2p3" if p == CC else "lxplus")
    return d, "ccin2p3"


def dsave():
    # the run that scored the best trial (stage2_test.json's row with a test MSE): a requeued trial ran again in
    # trial_<hp>_r<n>, its first directory holding a failed attempt without a model (stage2_readout.run_of)
    scored = {(r["sweep"], r["hp_idx"]): r["run"] for r in json.load(open(os.path.join(A, "data_saving/data/stage2_test.json")))
              if r.get("mse_ln") is not None}
    for c in json.load(open(os.path.join(A, "data_saving/data/stage2_readout.json")))["cells"]:
        yield dict(set="dsave", target=c["target"], D=c["D"], arm=c["arm"], seed=42,
                   run_dir=f"runs/{c['sweep']}/{scored[(c['sweep'], c['best_hp'])]}", site="ccin2p3",
                   recorded={"test_mse_ln": c["test_ln"]})


def restart():
    site = {r["run_dir"]: r["site"] for r in json.load(open(os.path.join(A, "finetune_mechanism/data/restart_test_rows.json")))}
    for D, arms in json.load(open(os.path.join(A, "finetune_mechanism/data/restart_test.json")))["cells"].items():
        for arm, v in arms.items():
            if isinstance(v, dict) and v.get("best_run"):
                yield dict(set="restart", target="bbx_zz", D=float(D), arm=arm, seed=42, run_dir=v["best_run"],
                           site=site[v["best_run"]], recorded={"val_mse_ln": v["best_val"]})   # restart_test.json keeps MSE(ln)


def zng4g():
    fm = os.path.join(A, "finetune_mechanism/data")
    for b in ("2048", "128"):
        for arm, f, name in (("F", "zng4g_readout_raw.json", "ftmech_zng4g_ft"),
                             ("Fn", f"zng4g_ftnoset_raw_b{b}.json", "ftmech_zng4g_ftnoset"),
                             ("Sf", f"zng4g_r1_raw_b{b}.json", "ftmech_zng4g_scrflagsrch")):
            raw = json.load(open(os.path.join(fm, f)))
            key = "Sfx" if arm == "Sf" else arm
            ts = {k: v for k, v in raw.items() if k.startswith(f"{key}|{b}|t")}
            assert len(ts) >= 16, (arm, b, len(ts))
            # the chosen trial: the lowest val among the search's first 16 (the extended b128 F search kept its best)
            k = min((k for k in ts if int(k.split("|")[2][1:]) < 16), key=lambda k: ts[k]["val_loss"])
            hp = int(k.split("|")[3][2:]) if k.count("|") > 2 else raw[k]["hp"]
            d, site = rel(raw[k]["run_dir"]) if "run_dir" in raw[k] else (f"runs/{name}_b{b}/trial_{hp:04d}", raw[k]["site"])
            yield dict(set="zng4g", target="zgggg", D=1e4, arm=f"{arm}_b{b}", seed=42, run_dir=d, site=site,
                       recorded={"val_mse_std": ts[k]["val_loss"]})
            for s in (43, 44):
                yield dict(set="zng4g", target="zgggg", D=1e4, arm=f"{arm}_b{b}", seed=s,
                           run_dir=f"runs/{name}_b{b}_s{s}", site="ccin2p3",
                           recorded={"val_mse_std": raw[f"{key}|{b}|s{s}"]["val_loss"]})
        for s, v in ((int(k.split("|")[1]), v) for k, v in json.load(open(os.path.join(A, "zng_uq/data/d507_v2.json"))).items()
                     if k.startswith(f"muon_b{b}|")):
            yield dict(set="zng4g", target="zgggg", D=1e4, arm=f"S_b{b}", seed=s, run_dir=v["run"], site="ccin2p3",
                       recorded={"test_mse_ln": v["test"]["mse_log"], "test_med_delta": v["test"]["median_abs_delta"]}
                       if "test" in v else {"val_mse_std": min(v["val_mse"])})   # the best checkpoint: the curve's lowest


def nullp():
    rec = {(c["target"], c["D"]): c for c in json.load(open(os.path.join(A, "data_saving/data/nullparent_readout.json")))["cells"]}
    for r in json.load(open(os.path.join(A, "data_saving/data/nullparent_runs.json"))):
        _, arm, t, d = r["note"].split()[:4]
        k = int(d[1:])
        yield dict(set="nullp", target=t, D=10 ** (k / 2), arm=arm, seed=42, run_dir=r["run_dir"], site="ccin2p3",
                   recorded={"test_mse_ln": rec[(t, round(10 ** (k / 2)))][arm]["test_mse"]})


if __name__ == "__main__":
    rows = list(dsave()) + list(restart()) + list(zng4g()) + list(nullp())
    json.dump(rows, open(os.path.join(HERE, "data", "cells.json"), "w"), indent=0)
    from collections import Counter
    print(len(rows), Counter((r["set"], r["site"]) for r in rows))
