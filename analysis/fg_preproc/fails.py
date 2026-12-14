"""fg_preproc step 2 (Joaquin 2026-12-14, "Can you look into the processes where F_g fails or get no significant gain and
explain why?"): where the catalog_v4 F_g / F_R pair's F_g arm loses, and the target-side reason, as figures.

    python analysis/fg_preproc/fails.py offsets    figs/fails_offset, figs/fails_shape: per group, each probe's level
                                                   offset |med Delta| and spread med|Delta - med Delta|, both arms
    python analysis/fg_preproc/fails.py spread     figs/fails_spread: per group, each process's (q84-q16)/2 of T_R and T_g
    python analysis/fg_preproc/fails.py events     figs/fails_events: per-event predicted against true ln|M|^2 on
                                                   F_g's losing probes and two where it wins (data/per_event.json)
    python analysis/fg_preproc/fails.py diagrams   CPU job on CC (call again once it has ended): per process of the
                                                   training and held-out recipes, its F_g diagrams' coupling products
                                                   c_d = ln prod_v |g_v|^2 (alpha_s 0.118, dimensionful couplings at
                                                   s_hat = 1 TeV^2) -> data/fg_diagrams.json: n_diag, has_gluon, max c,
                                                   ln mean_d e^c (the gluon branch's), ln sum_d e^c (the gluon-free one)
    python analysis/fg_preproc/fails.py selftest

Delta = ln(|M|^2_pred/|M|^2_true) per event; per probe the read's 2000 events (pair_read.py fetch, data/pair_fgpre_v4b.json:
"bias" = med Delta, "shape" = med|Delta - med Delta|); trained processes on their 200 validation events of the
sigma-stage model. Probes: the design's held-out sets (pair_read.DESIGN_SETS); groups as pair_read's summary rows, the
held-out probes with a trained neighbour (d_g defined) split by whether a gluon is external. T levels and spreads from
data/fg_levels.json (5000 events per process through the run's own _physics_logF).
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA, FIGS = os.path.join(HERE, "data"), os.path.join(HERE, "figs")
DELTA = r"\Delta=\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})"
ARMS = {"g": {"label": r"$\ln|\mathcal{M}|^2-\ln F_g$", "color": "C0"},
        "R": {"label": r"$\ln|\mathcal{M}|^2-\ln F_R$", "color": "C1", "open": True}}


def load():
    pair = json.load(open(os.path.join(DATA, "pair_fgpre_v4b.json")))
    S = json.load(open(os.path.join(DATA, "pair_fgpre_v4_summary.json")))
    L = json.load(open(os.path.join(DATA, "fg_levels.json")))["processes"]
    return pair, S, L


def group(x, pdgs):
    """the group index of a summary row, None for one outside the figure (none: every row has one)"""
    g = 21 in pdgs
    if x["group"] == "held_loop":
        return 3
    if x["group"] == "held_none":
        return 2
    if x["group"] in ("held_in", "held_out"):
        return 1 if g else 0
    if x["group"] == "train_loop":
        return 6
    return 5 if g else 4


GROUPS = ["held out, no external gluon", "held out, external gluons", "held out, no trained neighbour",
          r"held out, loop-induced $gg\to ZH$", "trained, no external gluon", "trained, external gluons",
          "trained, loop-induced"]


def read(pair, x):
    side = lambda k: pair["runs"][pair[k]]
    return {a: (side(k)["val"][x["name"]] if x["axis"] == "val" else side(k)["reads"][x["axis"]][x["name"]])
            for a, k in (("g", "g"), ("R", "r"))}


def draw(spec):
    p = spec["out"] + ".spec.json"
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools/plot.py"), p], check=True)


def offsets():
    pair, S, L = load()
    rows = [x for x in S["rows"] if x["lr"] is not None and (x["axis"] == "val" or x["axis"] in S["design_sets"])]
    recs = {"bias": [], "shape": []}
    stats = {}
    for x in rows:
        gi = group(x, L[x["name"]]["pdgs"])
        r = read(pair, x)
        for k in recs:
            for a in "gR":
                v = abs(r[a][k])
                recs[k].append({"arm": a, "group": gi, "y": v})
                stats.setdefault((gi, k, a), []).append(v)
    labels = [f"{t} ({sum(1 for x in rows if group(x, L[x['name']]['pdgs']) == i)})" for i, t in enumerate(GROUPS)]
    for k, out, xl in (("bias", "fails_offset", rf"$|\mathrm{{med}}\,\Delta|$,  ${DELTA}$"),
                       ("shape", "fails_shape", rf"$\mathrm{{med}}\,|\Delta-\mathrm{{med}}\,\Delta|$,  ${DELTA}$")):
        draw({"kind": "box", "out": os.path.join(FIGS, out), "arms": ARMS, "groups": labels, "xlabel": xl,
              "xscale": "symlog", "xlinthresh": 0.01, "xlim": [0, 30], "records": recs[k], "row_in": 0.45, "legend": "upper right"})
    for (gi, k, a), v in sorted(stats.items()):
        print(json.dumps({"group": GROUPS[gi], "n": len(v), "measure": k, "arm": a, "median": round(float(np.median(v)), 4)}))


def spread():
    _, S, L = load()
    held = {x["name"] for x in S["rows"] if x["axis"] in S["design_sets"]}
    G = ["trained, no external gluon", "trained, external gluons", "held out, no external gluon",
         "held out, external gluons"]
    recs, st = [], {}
    for n, v in L.items():
        if "T_g" not in v or n.endswith("_loop"):
            continue
        tr = "train" in v["sets"]
        if not tr and n not in held:
            continue
        gi = (0 if tr else 2) + (21 in v["pdgs"])
        for a, k in (("g", "T_g"), ("R", "T_R")):
            s = (v[k][3] - v[k][1]) / 2
            recs.append({"arm": a, "group": gi, "y": s})
            st.setdefault((gi, a), []).append(s)
    labels = [f"{t} ({len(st[(i, 'g')])})" for i, t in enumerate(G)]
    arms = {"g": {"label": r"$T_g=\ln|\mathcal{M}|^2-\ln F_g$", "color": "C0"},
            "R": {"label": r"$T_R=\ln|\mathcal{M}|^2-\ln F_R$", "color": "C1", "open": True}}
    draw({"kind": "box", "out": os.path.join(FIGS, "fails_spread"), "arms": arms, "groups": labels,
          "xlabel": r"$(q_{84}-q_{16})/2$ of $T$ over a process's events", "records": recs,
          "row_in": 0.45, "legend": "upper right"})   # linear: a one-diagram process has T_g constant (spread 0)
    for gi in range(len(G)):
        g, r = np.array(st[(gi, "g")]), np.array(st[(gi, "R")])
        print(json.dumps({"group": G[gi], "n": len(g), "med_sd_g": round(float(np.median(g)), 3),
                          "med_sd_R": round(float(np.median(r)), 3),
                          "med_log10_sd_g_over_sd_R": round(float(np.median(np.log10(g / r))), 3),
                          "n_g_narrower_by_10pct": int((g < 0.9 * r).sum())}))


EVENTS = [("H2p5/v4_us_acdgh", r"$us\to\gamma cdgH$"), ("H2p5/v4_udx_dxguzz", r"$u\bar d\to\bar d g u ZZ$"),
          ("H5/v4_gg_zh_loop", r"$gg\to ZH$ (one loop)"), ("DAN/dc_gs_swpwm", r"$gs\to sW^+W^-$"),
          ("H2p5/v4_epem_aaavmvmx", r"$e^+e^-\to\gamma\gamma\gamma\nu_\mu\bar\nu_\mu$"),
          ("DAN/dc_ddx_zzz", r"$d\bar d\to ZZZ$")]


def events():
    D = json.load(open(os.path.join(DATA, "per_event.json")))["probes"]
    recs = []
    for i, (k, _) in enumerate(EVENTS):
        v = D[k]
        for a in "gR":
            recs += [{"panel": i, "arm": a, "x": t, "y": q} for t, q in zip(v["lnM2"], v["pred_" + a])]
        print(json.dumps({"probe": k, **{f"med_delta_{a}": round(float(np.median(np.subtract(v["pred_" + a], v["lnM2"]))), 3)
                                         for a in "gR"}}))
    arms = {"g": {"label": r"$\ln|\mathcal{M}|^2-\ln F_g$", "color": "C0", "marker": ".", "ms": 1.5},
            "R": {"label": r"$\ln|\mathcal{M}|^2-\ln F_R$", "color": "C1", "marker": ".", "ms": 1.5}}
    draw({"kind": "diag", "out": os.path.join(FIGS, "fails_events"), "arms": arms, "records": recs,
          "panels": [{"label": t} for _, t in EVENTS], "diag_label": r"$y=x$",
          "xlabel": r"$\ln|\mathcal{M}|^2_{\rm true}$", "ylabel": r"$\ln|\mathcal{M}|^2_{\rm pred}$"})


DIAG = r'''
import json, math, os, sys, logging
import numpy as np
from omegaconf import OmegaConf, open_dict
from scipy.special import logsumexp
logging.disable(logging.WARNING)
import experiment as X
sys.path.insert(0, "tools")
import target_fg
cfg0, sets = OmegaConf.load(sys.argv[1]), json.loads(sys.argv[2])
lgs2, lshat = math.log(4 * math.pi * 0.118), math.log(1000.0 ** 2)
out = {}
for tag, recipe in sets:
    cfg = cfg0.copy()
    with open_dict(cfg):
        cfg.data.processes_file = os.path.abspath(recipe)
        cfg.data.source = "recipes"
    e = X.AmplitudeExperiment(cfg)
    X.resolve_target_keys(e.cfg)
    X.resolve_model_block(e.cfg)
    e._resolve_recipe_config()
    for name in e.cfg.data.dataset:
        if name in out:
            out[name]["sets"].append(tag)
            continue
        r = {"sets": [tag]}
        try:
            pdgs, path = e._fg_legs_path(name)
            proc = target_fg.load_process(name, registry_pdgs=tuple(pdgs), path=path, card=target_fg.run_card(e, name))
            c = np.array([dg["lc2"] + dg["ngs"] * lgs2 - dg["ndim"] * lshat for dg in proc["diagrams"]])
            r.update({"n_diag": int(len(c)), "has_gluon": bool(proc["has_gluon"]), "max_c": float(c.max()),
                      "ln_mean": float(logsumexp(c) - math.log(len(c))), "ln_sum": float(logsumexp(c)),
                      "n_lead": int((c >= c.max() - 1).sum())})
        except Exception as err:
            r["error"] = f"{type(err).__name__}: {str(err)[:200]}"
        out[name] = r
print("FGDIAG " + json.dumps(out))
'''


def diagrams():
    sys.path[:0] = [ROOT, HERE]
    from fg_levels import HELD, SMOKE, TRAIN
    from analysis.common.readers import site_python
    sets = [["train", TRAIN]] + [[k, v] for k, v in HELD.items()]
    res = site_python(DIAG, [SMOKE, "'" + json.dumps(sets) + "'"], "FGDIAG", job=True, timeout=600, job_timeout=3600)
    json.dump({"config": SMOKE, "processes": res}, open(os.path.join(DATA, "fg_diagrams.json"), "w"), indent=0)
    print(len(res), "processes,", sum("error" in v for v in res.values()), "errors")


def selftest():
    assert group({"group": "held_in"}, [21, 2, 2, 21]) == 1 and group({"group": "held_out"}, [1, -1, 23]) == 0
    assert group({"group": "held_none"}, [21]) == 2 and group({"group": "train_other"}, [21, 21]) == 5
    assert group({"group": "train_loop"}, [21, 21, 23, 23]) == 6 and group({"group": "held_loop"}, [21]) == 3
    print("selftest ok")


if __name__ == "__main__":
    {"offsets": offsets, "spread": spread, "events": events, "diagrams": diagrams, "selftest": selftest}[sys.argv[1]]()
