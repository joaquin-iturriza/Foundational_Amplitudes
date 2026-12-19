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

# step 11: the copy fraction, the fine-tunes' blow-ups, the e-e+ forward-neutrino region, the per-third errors
import sys  # noqa: E402
import numpy as np  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s4b_copy import parse  # noqa: E402
import ee_energy as EEN  # noqa: E402
r2 = lambda x: round(float(x), 2)
# S4B_V=v3: the copy read on the compute with the mass variants among the candidates (9ff1819ea); v2 the earlier
# the version: the first argument ('v3'), else S4B_V (verify_claims runs a src line without env)
_V = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("S4B_V", "v2")
SUF = "" if _V == "v2" else "_" + _V
cs = json.load(open(os.path.join(D, f"s4b_copy_read{SUF}.json")))["summary"]
s11 = {"c": {}, "blow": {}, "ee": {}, "thirds": {}}
for a in ("qn", "no_BL_spin", "pid"):
    s11["c"][f"tth_zs_{a}"] = [r2(x) for x in cs[f"main/tth/{a}/zs"]["true"]["median"]]
s11["c"]["tth_n_defined"] = cs["main/tth/qn/zs"]["true"]["n_defined"]
s11["c"]["mh_n_defined"] = cs["main/multih/qn/zs"]["true"]["n_defined"]
s11["c"]["d1000_max_abs"] = round(max(abs(cs[f"main/{f}/{a}/d1000"]["true"]["median"][0]) for f in ("tth", "multih")
                                      for a in ("qn", "no_BL", "no_BL_spin", "pid", "species", "species_mass")), 3)
s11["c"]["scr_d10_100"] = [r2(min(cs[f"scr/drawn5/{a}/{d}"]["true"]["median"][0] for a in ("scr_qn", "scr_pid") for d in ("d10", "d100"))),
                           r2(max(cs[f"scr/drawn5/{a}/{d}"]["true"]["median"][0] for a in ("scr_qn", "scr_pid") for d in ("d10", "d100")))]
s11["c"]["ft_d10_scrsplit"] = [r2(cs[f"scr/drawn5/{a}/d10"]["true"]["median"][0]) for a in ("qn", "pid")]
bl = json.load(open(os.path.join(D, "s4b_blowups.json")))
bs = json.load(open(os.path.join(D, "s4b_blowups_summary.json")))
blown = [v for v in bl.values() if v.get("verdict") == "blew up"]
s11["blow"] = {"n": len(bl), "blew": len(blown), "scr_blew": sum(1 for k, v in bl.items() if parse(k)[0].startswith("scr") and v.get("verdict") == "blew up"),
               "by_D": {d: bs["sensitivity"]["5x"]["by D"][d] for d in ("d10", "d100", "d1000")},
               "at3x": bs["sensitivity"]["3x"]["blew up"], "at2x": bs["sensitivity"]["2x"]["blew up"],
               # evaluations counted from 1 as the text reads them (best_idx, joint are 0-based curve positions)
               "best_eval_med": float(np.median([v["best_idx"] + 1 for v in blown])), "jump_eval_med": float(np.median([v["joint"][0] + 1 for v in blown])),
               "scr_rise_max": r2(bs["scratch_joint_rise"]["max"]), "scr_rise_med": r2(bs["scratch_joint_rise"]["median"])}
# where the first joint rise falls against the learning-rate peak, and the recorded best_step (the checkpoint the run
# kept) against the rise's step, both on the blown-up cells' own val_steps (notes-editor 2026-12-19)
cv = {k: v for s_ in ("ccin2p3", "jeanzay") for k, v in json.load(open(os.path.join(D, f"s4b_curves_{s_}.json"))).items()}
rise, pk, kept_before = [], [], 0
for k, v in bl.items():
    if v.get("verdict") != "blew up":
        continue
    vs = np.asarray(cv[k]["val_steps"], float)
    rise.append(vs[v["joint"][0]] / vs[-1])
    pk.append(vs[int(np.nanargmax([np.nan if a is None else a for a in cv[k]["lr"]]))] / vs[-1])
    kept_before += cv[k]["best_step"] < vs[v["joint"][0]]
rise, pk = np.array(rise), np.array(pk)
s11["blow"]["lr_peak"] = r2(np.median(pk))
s11["blow"]["rise_over_T"] = [round(float(x), 3) for x in np.quantile(rise, (0.16, 0.5, 0.84))]
s11["blow"]["rise_before_peak_pct"] = round(100 * float((rise < pk).mean()))
s11["blow"]["kept_before_rise"] = int(kept_before)
bd = json.load(open(os.path.join(D, "s4b_build.json")))
cell = lambda a, t, d: next(v for k, v in bd.items() if k.startswith(f"s4bft_{a}_{t}_{d}_"))
W = json.load(open(os.path.join(D, "storyline4b.json")))["whole"]
s11["gg"] = {"m_qn": [r2(W["v4_gg_httx"]["qn"][0])] + [round(cell("qn", "v4_gg_httx", d)["m"], 3) for d in ("d2", "d4", "d6")],
             "mse_qn": [round(W["v4_gg_httx"]["qn"][1], 1)] + [round(cell("qn", "v4_gg_httx", d)["mse"], 4) for d in ("d2", "d4", "d6")],
             "mse_scr_qn": [round(cell("scr_qn", "v4_gg_httx", d)["mse"], 4) for d in ("d2", "d4", "d6")]}
bc = json.load(open(os.path.join(D, "s4b_blowup_curves.json")))
s11["blow"]["end_over_min_blew"] = [round(bc[f"{d}/blew up"]["end_over_min"]) for d in ("d10", "d100", "d1000")]
s11["blow"]["end_over_min_clean"] = [round(bc[f"{d}/clean"]["end_over_min"], 1) for d in ("d10", "d100", "d1000")]
cells = EEN.region_cells()
for c, v in cells.items():
    a, _, d = parse(c)
    if a != "qn":
        continue
    o = v["1000"]["obs"]["fwd_nu"]
    g = [x["med"] - y["med"] for x, y in zip(o["dsigma"], o["own"]) if min(x["n"], y["n"]) >= EEN.NMIN_FIG]
    s11["ee"][f"gap1000_{d}"] = [r2(min(g)), r2(max(g))]
    o3 = v["3000"]["obs"]["fwd_nu"]
    s11["ee"]["me3000_n"] = sum(x["n"] for x in o3["dsigma"])
    s11["ee"]["me3000_thin"] = sum(x["n"] for x, y in zip(o3["dsigma"], o3["own"]) if y["n"] < EEN.NMIN_FIG)
th = json.load(open(os.path.join(D, "s4b_partc.json")))["thirds"]
s11["thirds"]["tth_qn_d1000"] = [round(x, 3) for x in th["tth/qn/d1000"]["median_m"]]
# step 11b: D918's sets on the fine-tunes (data/s4b_copy_sets.json), part B's count, the dsigma copy test
st = json.load(open(os.path.join(D, f"s4b_copy_sets{SUF}.json")))
# the three pretrainings fig:s4b_copy_sets / fig:s4b_copy_cS draw (storyline4b.KEY_ARMS; notes-editor 2026-12-19: ranges
# over the six cited a figure of three)
sm, A6 = st["summary"], ("qn", "no_BL_spin", "pid")
pre = lambda f, a, d: sm[f"main/{f}/{a}/{d}"]["outcomes"]["pretraining"]
b = {"n": sm["main/tth/qn/zs"]["n"],
     "tth_zs": {a: pre("tth", a, "zs") for a in A6}, "tth_zs_range": [min(pre("tth", a, "zs") for a in A6), max(pre("tth", a, "zs") for a in A6)],
     "tth_d10_qn": pre("tth", "qn", "d10"), "tth_d10_max": max(pre("tth", a, "d10") for a in A6),
     "d100_max": max(pre(f, a, d) for f in ("tth", "multih") for a in A6 for d in ("d100", "d1000")),
     "mh_zs_range": [min(pre("multih", a, "zs") for a in A6), max(pre("multih", a, "zs") for a in A6)],
     "n_cS": {f: sm[f"main/{f}/qn/zs"]["n_c_S"] for f in ("tth", "multih")},
     "cos_in_tth_zs_qn": [r2(x) for x in sm["main/tth/qn/zs"]["cos_in"]], "cos_out_tth_zs_qn": [r2(x) for x in sm["main/tth/qn/zs"]["cos_out"]],
     "null_copy": {f: [sm[f"main/{f}/qn/zs"]["null_copy"], sm[f"main/{f}/qn/zs"]["null_defined"]] for f in ("tth", "multih")},
     "undecided_max": max(sm[f"main/{f}/{a}/{d}"]["outcomes"]["undecided"] for f in ("tth", "multih") for a in A6 for d in ("zs", "d10", "d100", "d1000")),
     "ov_tth_zs_qn": sm["main/tth/qn/zs"]["overlap"], "ov_chance_tth_zs_qn": round(sm["main/tth/qn/zs"]["overlap_chance"], 1),
     "ov_tth_d1000_min": min(sm[f"main/tth/{a}/d1000"]["overlap"] for a in A6),
     "cS_tth_zs_qn": [r2(x) for x in sm["main/tth/qn/zs"]["c_S"]],
     "cS_d1000_max_abs": round(max(abs(sm[f"main/{f}/{a}/d1000"]["c_S"][0]) for f in ("tth", "multih") for a in A6), 3)}
# D918's read in full (words-check 2026-12-19): the three outcome counts over all 19 and the copy verdict (the zero-shot
# read's rule, s4b_copy_read.copier) per family, arm and D, over all six pretrainings and the scratch call
from s4b_copy_read import copier
b["outcomes"] = {k: [o["outcomes"][x] for x in ("truth", "undecided", "pretraining")] for k, o in sm.items()}
b["copies"] = sorted(k for k, o in sm.items() if copier(o))
b["copies_n"] = len(b["copies"])
b["ft_copies"] = sum(1 for k in b["copies"] if k.startswith("main/") and not k.endswith("/zs"))
A_all = ("qn", "no_BL", "no_BL_spin", "pid", "species", "species_mass")
b["tth_zs_range6"] = [min(pre("tth", a, "zs") for a in A_all), max(pre("tth", a, "zs") for a in A_all)]
b["tth_d10_max6"] = max(pre("tth", a, "d10") for a in A_all)
b["d100_max6"] = max(pre(f, a, d) for f in ("tth", "multih") for a in A_all for d in ("d100", "d1000"))
b["mh_zs_range6"] = [min(pre("multih", a, "zs") for a in A_all), max(pre("multih", a, "zs") for a in A_all)]
b["mh_zs_truth_range6"] = [min(sm[f"main/multih/{a}/zs"]["outcomes"]["truth"] for a in A_all), max(sm[f"main/multih/{a}/zs"]["outcomes"]["truth"] for a in A_all)]
# the verdict's own counts (over the null-defined targets) and the from-scratch verdict per family (repo-reviewer and
# notes-editor 2026-12-19: the rule is per family; the drawn5 cell pools two)
b["outcomes_nd"] = {k: [o["outcomes_null_defined"][x] for x in ("truth", "undecided", "pretraining")] for k, o in sm.items()}
_sc = [x for x in st["rows"] if x["call"] == "scr" and x["D"] == "d10" and x["null_copy"] is not None]
b["scr_d10_fam"] = {f"{f}/{a}": [sum(x["outcome"] == k for x in _sc if x["family"] == f and x["arm"] == a)
                                 for k in ("truth", "undecided", "pretraining")] + [sum(1 for x in _sc if x["family"] == f and x["arm"] == a)]
                    for f in ("tth", "multih") for a in ("scr_qn", "scr_pid", "qn", "pid")}
b["undecided_max6"] = max(sm[f"main/{f}/{a}/{d}"]["outcomes"]["undecided"] for f in ("tth", "multih") for a in A_all for d in ("zs", "d10", "d100", "d1000"))
b["ov_tth_d1000_min6"] = min(sm[f"main/tth/{a}/d1000"]["overlap"] for a in A_all)
b["cS_d1000_max_abs6"] = round(max(abs(sm[f"main/{f}/{a}/d1000"]["c_S"][0]) for f in ("tth", "multih") for a in A_all), 3)
# the from-scratch band of fig s4b_copy_sets: share 'nearer pretraining' per input arm and family at D = 10
sr = [x for x in st["rows"] if x["call"] == "scr" and x["arm"] in ("scr_qn", "scr_pid") and x["D"] == "d10"]
b["scr_d10_share"] = {f: sorted({round(sum(x["outcome"] == "pretraining" for x in sr if x["family"] == f and x["arm"] == a) /
                                       sum(1 for x in sr if x["family"] == f and x["arm"] == a), 2) for a in ("scr_qn", "scr_pid")})
                      for f in ("tth", "multih")}
pcnt = json.load(open(os.path.join(D, f"s4b_copy_profile_count{SUF}.json")))["count"]
b["prof_tth_zs"], b["prof_tth_d1000"] = pcnt["tth/qn_zs"], pcnt["tth/qn_d1000"]
b["prof_tth_d1000_truth"] = pcnt["tth/qn_d1000"][1] - pcnt["tth/qn_d1000"][0]
b["scr_d10_tth_count"] = {a: sum(x["outcome"] == "pretraining" for x in sr if x["family"] == "tth" and x["arm"] == a) for a in ("scr_qn", "scr_pid")}
b["scr_d10_tth_n"] = sum(1 for x in sr if x["family"] == "tth" and x["arm"] == "scr_qn")
nbd = json.load(open(os.path.join(D, "s4b_copy_dsigma_nb.json")))
dsr = json.load(open(os.path.join(D, "s4b_copy_dsigma.json")))
cs_ = [c for o in dsr.values() if o.get("c") for c in o["c"].values()]
b["ds"] = {"zhh_logw_sd": nbd["dc_ssx_zhh"]["N"]["v4_bbx_hhz"]["log_w"][1],
           "resolved": {n: sum(1 for o in dsr.values() if o.get("N") == n and o.get("resolved")) for n in
                        ("v4_uux_hhwpwm", "v4_bbx_hhwpwm", "v4_epem_hhwpwm", "v4_bbx_hhz")},
           "c_min": r2(min(cs_)), "c_max": r2(max(cs_)),
           # the prediction's own distance from the truth against the truth's halves and the resolved neighbours' (cold read)
           "q_t_max": r2(max(v for o in dsr.values() if o.get("N") == "v4_uux_hhwpwm" for v in o["d_q_t"].values())),
           "halves_min": r2(min(o["d_halves"] for o in dsr.values() if o.get("N") == "v4_uux_hhwpwm")),
           "N_t_min": r2(min(o["d_N_t"] for o in dsr.values() if o.get("resolved"))),
           # |c_dsigma| <= |q - t| / |N - t| (Cauchy-Schwarz), per resolved pair and observable; the largest
           "bound": r2(max(max(o["d_q_t"].values()) / o["d_N_t"] for o in dsr.values() if o.get("resolved")))}
s11["b"] = b
out["s11"] = s11
print(json.dumps(out))
