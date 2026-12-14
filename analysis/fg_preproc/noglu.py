"""fg_preproc, trees without gluons (Joaquin 2026-12-14, "For the others, it's not clear to me what's happening still
from what you sent"): where T_g gains and loses against T_R on the held-out tree probes without an external gluon, and
why, in the catalog_v4 F_g / F_R pair.

    python analysis/fg_preproc/noglu.py where      figs/noglu_where: per probe m_g against m_R, by decay pair and pool
    python analysis/fg_preproc/noglu.py fetch      a login read on Jean Zay (both runs' catcase_read npz of PROBES) ->
                                                   data/noglu_events.json: per event t and q of each run, the pair mass
    python analysis/fg_preproc/noglu.py why        figs/noglu_why: per event T true and predicted against the pair mass
    python analysis/fg_preproc/noglu.py claims     the numbers of the hand-back, one JSON line
    python analysis/fg_preproc/noglu.py selftest

m = med|Delta|, Delta = ln(|M|^2_pred/|M|^2_true), per probe from data/pair_fgpre_v4_summary.json (pair_read.py); the
probes are fails.py's group 0 (held out, a trained process of their particle counts, no external gluon, tree). A probe
has a decay pair when two of its final fermions can be the decay of a Z (a fermion and its antifermion) or a W (a
lepton and its neutrino, or an up- and a down-type quark, of total charge +-1); its pool is Daniel's (MadEvent at
13 TeV, the DAN set) or ours (catalog_v4's, H1 H2 H7E H7c).
"""
import itertools
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, HERE]
DATA, FIGS = os.path.join(HERE, "data"), os.path.join(HERE, "figs")
import fails  # noqa: E402

Q = {1: -1 / 3, 2: 2 / 3, 3: -1 / 3, 4: 2 / 3, 5: -1 / 3, 11: -1, 12: 0, 13: -1, 14: 0, 15: -1, 16: 0}
MASS = {"Z": 91.188, "W": 80.419}
WIDTH = {"Z": 2.441404, "W": 2.0476}   # catalog_v4's card (fa-catalog-reference); the pole window is |m - M| < n Gamma, n scanned
NGAMMA = (1, 2, 5)
RUNS = {"g": "runs/fgpre_v4_targetFg_T16770_s42", "R": "runs/fgpre_v4_targetR_T16770_s42"}
# (axis, probe): the largest gain of each pool with a W and with a Z decay pair, and one probe without a pair
PROBES = [("DAN", "dc_ssx_wpemvex"), ("H2", "v4_ddx_ssxvevex")]
XKEY = {"dc_ssx_wpemvex": ("W_3_4", r"$m_{e\nu}$ [GeV]"), "v4_ddx_ssxvevex": ("sqrt_shat", r"$\sqrt{\hat s}$ [GeV]")}
PLABEL = {"dc_ssx_wpemvex": r"$s\bar s\to W^+e^-\bar\nu_e$", "v4_ddx_ssxvevex": r"$d\bar d\to s\bar s\nu_e\bar\nu_e$"}
CLASSES = [("ours", False), ("ours", True), ("DAN", False), ("DAN", True)]
CLABEL = {("ours", False): "catalog_v4, no pair", ("ours", True): r"catalog_v4, $W$/$Z$ pair",
          ("DAN", False): "MadEvent 13 TeV, no pair", ("DAN", True): r"MadEvent 13 TeV, $W$/$Z$ pair"}
CSTYLE = {("ours", False): ("grey", "o", True), ("ours", True): ("green", "o", False),
          ("DAN", False): ("grey", "s", True), ("DAN", True): ("purple", "s", False)}


def _charge(p):
    return Q[abs(p)] if p > 0 else -Q[abs(p)]


def decay_pairs(pdgs):
    """[(boson, i, j)]: final slots i < j whose fermions can be a Z or W decay (module docstring); tops excluded"""
    out = []
    fin = [(k, p) for k, p in enumerate(pdgs) if k >= 2 and abs(p) in Q]
    for (i, a), (j, b) in itertools.combinations(fin, 2):
        if a == -b:
            out.append(("Z", i, j))
        elif abs(_charge(a) + _charge(b)) == 1 and (a > 0) != (b > 0):
            la, lb = abs(a), abs(b)
            if (la > 10 and lb > 10 and (la + 1) // 2 == (lb + 1) // 2) or (la < 10 and lb < 10 and la % 2 != lb % 2):
                out.append(("W", i, j))
    return out


def probes():
    pair, S, L = fails.load()
    rows = [x for x in S["rows"] if x["lr"] is not None and x["axis"] in S["design_sets"]
            and fails.group(x, L[x["name"]]["pdgs"]) == 0]
    return [(x, ("DAN" if x["axis"] == "DAN" else "ours", bool(decay_pairs(L[x["name"]]["pdgs"])))) for x in rows]


def where(draw=True):
    P, S = probes(), json.load(open(os.path.join(DATA, "pair_fgpre_v4_summary.json")))
    th = S["probe_th"]
    recs = [{"panel": int(c[0] == "DAN"), "arm": str(c[1]), "x": x["m_R"], "y": x["m_g"]} for x, c in P]
    arms = {"True": {"label": r"$W$ or $Z$ decay pair", "color": "purple", "marker": "o", "ms": 4},
            "False": {"label": "no decay pair", "color": "grey", "marker": "o", "open": True, "ms": 4}}
    if draw:
        fails.draw({"kind": "diag", "out": os.path.join(FIGS, "noglu_where"), "arms": arms, "records": recs,
                    "panels": [{"label": "catalog v4 pools"}, {"label": "MadEvent pools, 13 TeV"}], "ncols": 2,
                    "legend_panel": 0, "same_y": True, "diag_label": "$y=x$", "xscale": "log", "yscale": "log",
                    "legend": "lower right",
                    "xlabel": r"$\mathrm{med}\,|\Delta|$, $\ln|\mathcal{M}|^2-\ln F_R$",
                    "ylabel": r"$\mathrm{med}\,|\Delta|$, $\ln|\mathcal{M}|^2-\ln F_g$"})
    out = {}
    for c in CLASSES:
        v = [x for x, k in P if k == c]
        lr = np.array([x["lr"] for x in v])
        out["/".join(map(str, c))] = {"n": len(v), "med_log10_ratio": round(float(np.median(lr)), 3),
                                      "better": int((lr < -th).sum()), "worse": int((lr > th).sum()),
                                      "med_m_g": round(float(np.median([x["m_g"] for x in v])), 3),
                                      "med_m_R": round(float(np.median([x["m_R"] for x in v])), 3)}
        print(json.dumps({"class": c, **out["/".join(map(str, c))]}))
    return out


REMOTE = r'''
import json, os, sys
import numpy as np
runs, probes = json.loads(sys.argv[1]), json.loads(sys.argv[2])
out = {}
for ax, p, pairs in probes:
    rec = {}
    for arm, run in runs.items():
        f = os.path.join(os.environ["SCRATCH"], "zz_catcase_read_" + run.replace("/", "_"), ax, p + ".npz")
        with np.load(f) as z:
            rec[arm] = {"t": z["t"].astype(np.float64), "q": z["q"].astype(np.float64), "rows": z["pool_row"].astype(np.int64),
                        "pool": str(z["pool"])}
    assert (rec["g"]["rows"] == rec["R"]["rows"]).all() and rec["g"]["pool"] == rec["R"]["pool"], (ax, p)
    a = np.load(rec["g"]["pool"], mmap_mode="r")
    n = (a.shape[1] - 1) // 5
    mom = np.asarray(a[rec["g"]["rows"]], np.float64)[:, :4 * n].reshape(-1, n, 4)
    P = mom[:, 0] + mom[:, 1]
    m = {"sqrt_shat": np.sqrt(P[:, 0] ** 2 - (P[:, 1:] ** 2).sum(1)).tolist()}
    for b, i, j in pairs:
        s = mom[:, i] + mom[:, j]
        m[f"{b}_{i}_{j}"] = np.sqrt(np.maximum(s[:, 0] ** 2 - (s[:, 1:] ** 2).sum(1), 0)).tolist()
    out[f"{ax}/{p}"] = {"pool": rec["g"]["pool"], "pair_mass": m,
                        **{f"{k}_{arm}": rec[arm][k].tolist() for arm in rec for k in ("t", "q")}}
print("NOGLU " + json.dumps(out))
'''


def fetch():
    from analysis.common.readers import site_python
    L = fails.load()[2]
    pr = [[ax, p, decay_pairs(L[p]["pdgs"])] for ax, p in PROBES]
    r = site_python(REMOTE, [f"'{json.dumps(x)}'" for x in (RUNS, pr)], "NOGLU", site="jeanzay", job=False,
                    timeout=60)   # a login read under a minute (D544): two probes' npz and their pool rows
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    json.dump({"runs": RUNS, "commit": commit, "probes": r}, open(os.path.join(DATA, "noglu_events.json"), "w"))
    print({k: (len(v["t_g"]), list(v["pair_mass"])) for k, v in r.items()})


def _binned(x, y, edges):
    """per bin of x holding events: (centre, median of y, q16, q84, count); every such bin is kept (the figure marks
    bins under 10 events open, never drops them)"""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (x >= lo) & (x < hi)
        if k.any():
            out.append((float(np.sqrt(lo * hi)), *(float(np.quantile(y[k], q)) for q in (0.5, 0.16, 0.84)), int(k.sum())))
    return out


def why(draw=True):
    """figs/noglu_why: per probe of PROBES (one panel each), the true T (binned median, 16-84% bars) and each run's
    prediction (binned median line) against XKEY's quantity (the W pair's mass, or sqrt(s_hat)), both targets; prints
    per probe and target med Delta on and off the first decay pair's pole (|m - M_V| < n Gamma_V, n in NGAMMA)"""
    E = json.load(open(os.path.join(DATA, "noglu_events.json")))["probes"]
    recs, panels, out = [], [], {}
    for i, (ax, p) in enumerate(PROBES):
        v = E[f"{ax}/{p}"]
        key, xl = XKEY[p]
        pk = next(k for k in v["pair_mass"] if k != "sqrt_shat")   # the pole read: the first decay pair
        b, mp = pk.split("_")[0], np.array(v["pair_mass"][pk])
        m = np.array(v["pair_mass"][key])
        edges = np.geomspace(max(m.min(), 1.0), m.max() * 1.0001, 60 if key != "sqrt_shat" else 25)   # the pole: finer bins
        panels.append({"label": PLABEL[p], "xlabel": xl})
        for a in "gR":
            t, q = np.array(v["t_" + a]), np.array(v["q_" + a])
            rec = {"n": int(len(t)), "sd_T_true": round(float((np.quantile(t, .84) - np.quantile(t, .16)) / 2), 3)}
            for ng in NGAMMA:   # the pole read as a scan over the window's width in units of the boson's width
                on = np.abs(mp - MASS[b]) < ng * WIDTH[b]
                rec[f"{ng}G"] = {"frac_on_pole": round(float(on.mean()), 3),
                                 "bias_on": round(float(np.median((q - t)[on])), 3) if on.any() else None,
                                 "bias_off": round(float(np.median((q - t)[~on])), 3) if (~on).any() else None}
            out[f"{p}/{a}"] = rec
            for c, med, lo, hi, k in _binned(m, t, edges):
                recs.append({"panel": i, "arm": f"true_{a}" + ("_few" if k < 10 else ""), "x": c, "y": med,
                             "yerr": [med - lo, hi - med]})
            for c, med, lo, hi, k in _binned(m, q, edges):
                recs.append({"panel": i, "arm": f"pred_{a}", "x": c, "y": med})
    arms = {"true_R": {"label": r"$T_R$ true", "color": "C1", "marker": "o", "line": "", "open": True, "ms": 3},
            "pred_R": {"label": r"$T_R$ predicted", "color": "C1", "marker": None},
            "true_g": {"label": r"$T_g$ true", "color": "C0", "marker": "o", "line": "", "ms": 3},
            "true_R_few": {"label": r"$T_R$ true, $<10$ events", "color": "C1", "marker": "x", "line": "", "ms": 3},
            "true_g_few": {"label": r"$T_g$ true, $<10$ events", "color": "C0", "marker": "x", "line": "", "ms": 3},
            "pred_g": {"label": r"$T_g$ predicted", "color": "C0", "marker": None}}
    if draw:
        fails.draw({"kind": "panels", "out": os.path.join(FIGS, "noglu_why"), "arms": arms, "records": recs,
                    "panels": panels, "sharey": False, "xscale": "log", "ylabel": r"$T=\ln|\mathcal{M}|^2-\ln F$", "panel_loc": "upper left",
                    "legend": "lower left"})
    for k, x in out.items():
        print(json.dumps({"probe_target": k, **x}))
    return out


def levels(draw=True):
    """figs/noglu_levels: per trained tree process without an external gluon, its med T over 5000 events
    (data/fg_levels.json), both targets, colourless final states apart from final states with quarks; prints each
    group's median and its 16-84% width over processes"""
    L = fails.load()[2]
    fq = lambda p: any(1 <= abs(x) <= 6 for x in p["pdgs"][2:])
    tr = [p for n, p in L.items() if "train" in p["sets"] and not n.endswith(("_loop", "_nlo")) and 21 not in p["pdgs"]]
    G = [("colourless final state", lambda p: not fq(p)), ("quarks in the final state", fq)]
    recs, out = [], {}
    for gi, (lab, sel) in enumerate(G):
        for a in "gR":
            v = [p["T_" + a][2] for p in tr if sel(p)]
            recs += [{"arm": a, "group": gi, "y": x} for x in v]
            out[f"{lab}/{a}"] = {"n": len(v), "median": round(float(np.median(v)), 2),
                                 "width_16_84": round(float(np.quantile(v, .84) - np.quantile(v, .16)), 2)}
    if draw:
        fails.draw({"kind": "box", "out": os.path.join(FIGS, "noglu_levels"), "arms": fails.ARMS,
                    "groups": [f"{lab} ({out[lab + '/g']['n']})" for lab, _ in G], "records": recs, "row_in": 0.7,
                    "legend": "upper right", "xlabel": r"$\mathrm{med}\,T$ over a process's events"})
    for k, x in out.items():
        print(json.dumps({"group_target": k, **x}))
    return out


def claims():
    print(json.dumps({"where": where(draw=False), "why": why(draw=False), "levels": levels(draw=False)}))


def selftest():
    assert [b for b, _, _ in decay_pairs([3, -3, 24, 11, -12])] == ["W"]
    assert [b for b, _, _ in decay_pairs([1, -1, 3, -3, 12, -12])] == ["Z", "Z"]
    assert decay_pairs([2, -2, 22, 22]) == [] and decay_pairs([1, 1, 22, 1, 1]) == []
    assert [b for b, _, _ in decay_pairs([2, -1, 4, -3, 23])] == ["W"]    # c sbar: an up and a down type, charge +1
    print("selftest ok")


if __name__ == "__main__":
    {"where": where, "fetch": fetch, "why": why, "levels": levels, "claims": claims, "selftest": selftest}[sys.argv[1]]()
