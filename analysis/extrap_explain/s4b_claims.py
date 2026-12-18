#!/usr/bin/env python3
"""The numbers docs/results.tex states on storyline 4b (sec:extrap-copy, extra legs, zero shot and fine-tuned), read
from the committed data: data/s4bft_dsigma.json (s4bft_dsigma.py: per distribution and arm the thirds' medians and the
ratio of totals, step 2's zero shot and the fine-tunes on the same bins), data/s4bft_read.json (s4bft_read.py: the
paired comparisons over targets and the data saving). Prints one JSON line.
    python3 analysis/extrap_explain/s4b_claims.py"""
import json, os

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
ds = json.load(open(os.path.join(D, "s4bft_dsigma.json")))["dists"]
rd = json.load(open(os.path.join(D, "s4bft_read.json")))


def tot(key, arm):
    return round(ds[key]["thirds"][arm]["total"], 2)


def recovered(probe, D_):
    """the all-QN zero-shot thirds off by more than 2x on a target, and how many the fine-tune at D_ recovers"""
    c = [v for r in ds.values() if r["probe"] == probe for k, v in r["offsets"].items() if k.startswith("qn/")]
    return len(c), sum(v[D_] == "recovered" for v in c)


out = {"tot": {f"{p}_{a}": tot(k, a) for p, k in (("ddx_tth", "shat_v4_ddx_httx"), ("gg_tth", "shat_v4_gg_httx"),
                                                   ("zhh", "shat_dc_ssx_zhh"), ("wwhh", "shat_v4_ddx_hhwpwm"),
                                                   ("ee3000", "y_hh_v4_epem_hhvevex_3000GeV"),
                                                   ("ee365", "y_hh_v4_epem_hhvevex_365GeV"))
               for a in ("qn_zs", "qn_d10", "qn_d1000")},
       "rec": {}}
for p, n in (("v4_ddx_httx", "ddx_tth"), ("v4_gg_httx", "gg_tth"), ("v4_epem_hhvevex", "ee")):
    for D_ in ("10", "100", "1000"):
        out["rec"][f"{n}_n"], out["rec"][f"{n}_{D_}"] = recovered(p, D_)
cmp_ = {"spin_mh": ("multih", "no_BL_spin/no_BL"), "species_tth": ("tth", "species/pid"),
        "species_mass_tth": ("tth", "species_mass/pid"), "best_tth": ("tth", "pid_best/qn_best"),
        "best_mh": ("multih", "pid_best/qn_best")}
out["cmp"] = {k: round(10 ** rd["a"][f][c]["D"], 2) for k, (f, c) in cmp_.items()}
out["cmp_ci"] = {k: [round(10 ** v, 2) for v in rd["a"][f][c]["ci95"]] for k, (f, c) in cmp_.items()}
out["cmp_mse"] = {k: round(10 ** rd["a"][f][c + "_mse"]["D"], 2) for k, (f, c) in cmp_.items() if c + "_mse" in rd["a"][f]}
out["cmp_mse_ci"] = {k: [round(10 ** v, 2) for v in rd["a"][f][c + "_mse"]["ci95"]] for k, (f, c) in cmp_.items() if c + "_mse" in rd["a"][f]}
# d dbar -> t tbar H at D = 1000: m_scratch/m_fine-tune of the arms drawn in fig s4bft_saving_key (below 1: scratch better)
out["ddx_tth_1000"] = {a: round(sv_[a]["1000"]["ratio"], 2) for sv_ in [rd["b"]["v4_ddx_httx"]] for a in ("qn", "no_BL_spin", "pid")}
out["band"] = round(10 ** rd["a"]["tth"]["band"], 2)
out["n_targets"] = rd["a"]["tth"]["n"]
sv = rd["b"]
out["save10"] = {t: (sv[t]["qn"]["10"]["saving"][1] if sv[t]["qn"]["10"]["saving"] else None) for t in sv}
print(json.dumps(out))
