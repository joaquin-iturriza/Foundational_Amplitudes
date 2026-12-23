"""fg_preproc step 2 (Joaquin 2026-12-14, "Can you look into the processes where F_g fails or get no significant gain and
explain why?"): where the catalog_v4 F_g / F_R pair's F_g arm loses, and the target-side reason, as figures.

    python analysis/fg_preproc/fails.py offsets    figs/fails_offset, figs/fails_shape: per group, each probe's level
                                                   offset |med Delta| and spread med|Delta - med Delta|, both arms
    python analysis/fg_preproc/fails.py pairs      per held-out group: probes where F_g's |med Delta| is smaller than F_R's; prints
    python analysis/fg_preproc/fails.py level      figs/fails_level: per held-out group, the median |med Delta| of
                                                   both runs, and how far the content fit misses med T
    python analysis/fg_preproc/fails.py summary    per group: m_g, m_R, log10(m_g/m_R), probes worse/better, offset-dominated
    python analysis/fg_preproc/fails.py content    prints each held-out group's (tree, one loop) rank correlation of its level offset med Delta
                                                   with its med T minus the level a linear fit of the trained
                                                   processes' med T on particle content (species counts) gives it
    python analysis/fg_preproc/fails.py parts      figs/fails_parts: per group, the coupling and propagator parts of
                                                   ln F_R - ln F_g (data/fg_factors.json)
    python analysis/fg_preproc/fails.py spread     figs/fails_spread: per group, each process's (q84-q16)/2 of T_R and T_g
    python analysis/fg_preproc/fails.py diagrams   CPU job on CC (call again once it has ended): per process of the
                                                   training and held-out recipes, its F_g diagrams' coupling products
                                                   c_d = ln prod_v |g_v|^2 (alpha_s 0.118, dimensionful couplings at
                                                   s_hat = 1 TeV^2) -> data/fg_diagrams.json: n_diag, has_gluon, max c,
                                                   ln mean_d e^c (the gluon branch's), ln sum_d e^c (the gluon-free one)
    python analysis/fg_preproc/fails.py factors    CPU job on CC (call again once it has ended): per process, on its
                                                   first 500 events (fg_levels.py's pools), ln F_g - ln F_R split by
                                                   target_fg._factors into the propagator part ln F_P - ln F_R (F_P: F_R's
                                                   coupling powers with F_g's propagators) and the coupling part
                                                   ln F_g - ln F_P (the vertex values in place of the powers); their
                                                   2/16/50/84/98% quantiles -> data/fg_factors.json
                                                   (also ln X_P, F_g's propagator sum, and ln F_P - ln F_R - ln X_P,
                                                   minus F_R's antenna where no gluon is external)
    python analysis/fg_preproc/fails.py claims     the numbers of docs/results.tex's paragraph, one JSON line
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
    sys.path.insert(0, HERE)
    from pair_read import refixed   # the 13 TeV g g -> Z H read with its order features (6a06a45d1)
    pair = refixed(json.load(open(os.path.join(DATA, "pair_fgpre_v4b.json"))))
    S = json.load(open(os.path.join(DATA, "pair_fgpre_v4_summary.json")))
    L = json.load(open(os.path.join(DATA, "fg_levels.json")))["processes"]
    return pair, S, L


def group(x, pdgs):
    """the group index of a summary row (every row has one)"""
    g = 21 in pdgs
    if x["group"] == "held_loop":
        return 4
    if x["axis"] != "val" and x["name"].endswith("_nlo"):
        return 3
    if x["group"] == "held_none":
        return 2
    if x["group"] in ("held_in", "held_out"):
        return 1 if g else 0
    if x["group"] == "train_loop":
        return 7
    return 6 if g else 5


GROUPS = ["held out, no external gluon", "held out, external gluons", "held out, no trained neighbour",
          "held out, one loop", r"held out, loop-induced $gg\to ZH$", "trained, no external gluon",
          "trained, external gluons", "trained, loop-induced"]


def process(pdgs):
    """one key per process: a process read at two energy windows or cuts, or in two sets, has one"""
    return tuple(sorted(pdgs[:2])), tuple(sorted(pdgs[2:]))


def read(pair, x):
    side = lambda k: pair["runs"][pair[k]]
    return {a: (side(k)["val"][x["name"]] if x["axis"] == "val" else side(k)["reads"][x["axis"]][x["name"]])
            for a, k in (("g", "g"), ("R", "r"))}


DRAW = True   # claims() only computes: the figures are drawn by their own commands


def draw(spec):
    if not DRAW:
        return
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
              "xscale": "log", "records": recs[k], "row_in": 0.45, "legend": "upper right", "mark_n": 2})
    for (gi, k, a), v in sorted(stats.items()):
        print(json.dumps({"group": GROUPS[gi], "n": len(v), "measure": k, "arm": a, "median": round(float(np.median(v)), 4)}))


def pairs():
    """per held-out group, |med Delta| of the F_g run beside the F_R run's, probe by probe"""
    pair, S, L = load()
    rows = [x for x in S["rows"] if x["lr"] is not None and x["axis"] in S["design_sets"]]
    recs = []
    for x in rows:
        gi = group(x, L[x["name"]]["pdgs"])
        r = read(pair, x)
        recs.append({"panel": gi, "proc": process(L[x["name"]]["pdgs"]), "x": abs(r["R"]["bias"]), "y": abs(r["g"]["bias"])})
    lo = min(v for d in recs for v in (d["x"], d["y"]) if v > 0)
    for d in recs:   # shortcut: an exact zero offset (none in the pair's reads) would vanish on log axes
        assert d["x"] > 0 and d["y"] > 0, (d, lo)
    for i in range(5):   # per panel: probes, how many F_g's offset is smaller, median log10 of the offsets' ratio g/R
        r = [d for d in recs if d["panel"] == i]
        print(json.dumps({"panel": i, "n": len(r), "n_processes": len({d["proc"] for d in r}), "g_smaller": sum(d["y"] < d["x"] for d in r),
                          "med_log10_g_over_R": round(float(np.median([np.log10(d["y"] / d["x"]) for d in r])), 3)}))


def summary():
    """per group: median m_g and m_R (m = med|Delta|), median log10(m_g/m_R), probes beyond the seed band (0.21, the
    summary's probe_th) worse and better, and of the worse ones how many have |med Delta| > med|Delta - med Delta| (F_g)"""
    pair, S, L = load()
    rows = [x for x in S["rows"] if x["lr"] is not None and (x["axis"] == "val" or x["axis"] in S["design_sets"])]
    th = S["probe_th"]
    for i, g in enumerate(GROUPS):
        rr = [x for x in rows if group(x, L[x["name"]]["pdgs"]) == i]
        lr = np.array([x["lr"] for x in rr])
        w = [read(pair, x)["g"] for x in rr if x["lr"] > th]
        print(json.dumps({"group": g, "n": len(rr), "med_m_g": round(float(np.median([x["m_g"] for x in rr])), 3),
                          "med_m_R": round(float(np.median([x["m_R"] for x in rr])), 3),
                          "med_log10_ratio": round(float(np.median(lr)), 3), "worse": int((lr > th).sum()),
                          "better": int((lr < -th).sum()),
                          "worse_offset_dominated": int(sum(abs(r["bias"]) > r["shape"] for r in w))}))


def _species(p):
    a = abs(p)
    return ("g" if a == 21 else "q" if a <= 4 else "b" if a == 5 else "t" if a == 6 else "a" if a == 22 else "z" if a == 23
            else "w" if a == 24 else "h" if a == 25 else "l" if a in (11, 13, 15) else "n" if a in (12, 14, 16) else "x")


def content_features(pdgs):
    """a process's particle content: final-state species counts, beam species counts, its multiplicity, 1"""
    fin, ini = [_species(x) for x in pdgs[2:]], [_species(x) for x in pdgs[:2]]
    return np.array([fin.count(k) for k in "gqbtazwhlnx"] + [ini.count(k) for k in "gqbl"] + [len(pdgs), 1], float)


def content_fit(L, k):
    """the level a learner of particle content alone would give: a linear fit (ridge 0.1) of the trained processes'
    med T other than the loop-induced (k = T_g or T_R; trees and one-loop _nlo alike) on content_features; returns
    the weights, the fit's rms on them and their count"""
    tr = [v for n, v in L.items() if k in v and "train" in v["sets"] and not n.endswith("_loop")]
    X = np.array([content_features(v["pdgs"]) for v in tr])
    y = np.array([v[k][2] for v in tr])
    w = np.linalg.solve(X.T @ X + 0.1 * np.eye(X.shape[1]), X.T @ y)
    return w, float(np.sqrt(np.mean((y - X @ w) ** 2))), len(tr)


def content():
    """per held-out probe of groups 0-3 (tree probes and one-loop probes), the arm's level offset med Delta and how far
    its med T lies from the particle-content fit of the trained processes' levels: per group and target, the median
    distance and the two's rank correlation; returns the records {panel (0 F_g, 1 F_R), arm (the group), x, y}"""
    pair, S, L = load()
    rows = [x for x in S["rows"] if x["lr"] is not None and x["axis"] in S["design_sets"]
            and group(x, L[x["name"]]["pdgs"]) in (0, 1, 2, 3, 4)]
    from scipy.stats import spearmanr
    recs, out = [], {}
    for i, (a, k) in enumerate((("g", "T_g"), ("R", "T_R"))):
        w, rms, n_fit = content_fit(L, k)
        for x in rows:
            u = L[x["name"]][k][2] - content_features(L[x["name"]]["pdgs"]) @ w
            recs.append({"panel": i, "arm": str(group(x, L[x["name"]]["pdgs"])), "x": float(u), "y": read(pair, x)[a]["bias"]})
        for gi in (0, 1, 2, 3):
            r = [d for d in recs if d["panel"] == i and d["arm"] == str(gi)]
            out[(k, gi)] = {"target": k, "group": GROUPS[gi], "n": len(r), "fit_rms_trained": round(rms, 3), "n_fit": n_fit,
                            "med_abs_x": round(float(np.median([abs(d["x"]) for d in r])), 3),
                            "rho_x_offset": round(float(spearmanr([d["x"] for d in r], [d["y"] for d in r]).statistic), 3)}
    for v in out.values():
        print(json.dumps(v))
    return recs


def level():
    """figs/fails_level, medians with error bars (Joaquin 2026-12-23 on such a scatter: "It's not clear at all what's going
    on here") in place of the one-marker-per-process fails_offset_pairs and fails_content. Left: per held-out group, the
    median |med Delta| of each run. Right: the median distance of med T from the content fit, tree and one-loop probes:
    the fit holds no loop-induced process, so gg -> ZH has none."""
    from pair_why import med_err
    pair, S, L = load()
    rows = [x for x in S["rows"] if x["lr"] is not None and x["axis"] in S["design_sets"]]
    of = {gi: [x for x in rows if group(x, L[x["name"]]["pdgs"]) == gi] for gi in range(5)}
    fit = content()
    recs = []
    for gi, xs in of.items():
        for i, (a, dy) in enumerate((("g", 0.13), ("R", -0.13))):
            sets = [(0, [abs(read(pair, x)[a]["bias"]) for x in xs])]
            if gi < 4:
                sets.append((1, [abs(d["x"]) for d in fit if d["panel"] == i and d["arm"] == str(gi)]))
            for panel, v in sets:
                m, e = med_err(v, [process(L[x["name"]]["pdgs"]) for x in xs])
                recs.append({"panel": panel, "arm": a, "x": m, "y": gi + dy, "xerr": e, "yerr": 0})
    row = ["no gluon, trained neighbour", "gluon, trained neighbour", "no trained neighbour", "one loop", r"loop-induced $gg\to ZH$"]
    lab = [f"{t} ({len(of[i])})" for i, t in enumerate(row)]
    ax = {"label": "", "ylabel": "", "ylim": [4.5, -1.7], "yticks": list(range(5))}
    draw({"kind": "panels", "out": os.path.join(FIGS, "fails_level"), "records": recs, "sharey": False, "fixed_y": True,
          "arms": {a: {"label": f"$F_{a}$", "color": c, "marker": m, "line": ""} for a, c, m in (("R", "C1", "s"), ("g", "C0", "o"))},
          "legend": "upper right",
          "panels": [{**ax, "yticklabels": lab, "xlabel": r"$\mathrm{med}\,|\mathrm{med}_\mathrm{events}\ln(|\mathcal{M}|^2_\mathrm{pred}/|\mathcal{M}|^2_\mathrm{true})|$"},
                     {**ax, "yticks": list(range(4)), "yticklabels": lab[:4], "xlabel": r"$\mathrm{med}\,|\hat L-L|$, $L=\mathrm{med}_\mathrm{events}\ln(|\mathcal{M}|^2/F)$"}]})


def group_box(out, arms, value, xlabel, **kw):
    """a box figure over GROUPS (A's groups, the same processes): per process of each group, one value per arm,
    value(name, arm); prints per group and arm n, median, 10% and 90% quantiles"""
    _, S, L = load()
    rows = {x["name"]: x for x in S["rows"] if x["lr"] is not None and (x["axis"] == "val" or x["axis"] in S["design_sets"])}
    recs, st = [], {}
    for n, x in rows.items():
        gi = group(x, L[n]["pdgs"])
        for a in arms:
            v = value(n, a)
            recs.append({"arm": a, "group": gi, "y": v})
            st.setdefault((gi, a), []).append(v)
    a0 = next(iter(arms))
    labels = [f"{t} ({len(st.get((i, a0), []))})" for i, t in enumerate(GROUPS)]
    draw({"kind": "box", "out": os.path.join(FIGS, out), "arms": arms, "groups": labels, "xlabel": xlabel,
          "records": recs, "row_in": 0.45, "legend": "upper right", **kw})
    for (gi, a), v in sorted(st.items()):
        print(json.dumps({"group": GROUPS[gi], "arm": a, "n": len(v), "median": round(float(np.median(v)), 3),
                          "q10": round(float(np.quantile(v, .1)), 3), "q90": round(float(np.quantile(v, .9)), 3)}))
    return st


def parts():
    """figs/fails_parts: per process, the median over its events of the two parts of ln F_R - ln F_g = T_g - T_R
    (data/fg_factors.json): couplings ln F_P - ln F_g and propagators ln F_R - ln F_P"""
    Fa = json.load(open(os.path.join(DATA, "fg_factors.json")))["processes"]
    arms = {"c": {"label": r"$\ln F_P-\ln F_g$", "color": "orange", "hatch": "////", "median_marker": "D"},
            "p": {"label": r"$\ln F_R-\ln F_P$", "color": "sky", "hatch": "....", "median_marker": "D"}}   # hatched: not the runs' filled/open
    group_box("fails_parts", arms, lambda n, a: -Fa[n]["coup" if a == "c" else "prop"][2],
              r"$\mathrm{med}\,(\ln F_P-\ln F_g)$,  $\mathrm{med}\,(\ln F_R-\ln F_P)$",
              xscale="symlog", xlinthresh=1.0, xlim=[-30, 30], xticks=[-10, -1, 0, 1, 10],
              xticklabels=["$-10$", "$-1$", "$0$", "$1$", "$10$"], mark_n=2)


def spread():
    """figs/fails_spread: per process, (q84 - q16)/2 of T_g and T_R over its 5000 events (data/fg_levels.json)"""
    _, _, L = load()
    st = group_box("fails_spread", ARMS, lambda n, a: (L[n]["T_" + a][3] - L[n]["T_" + a][1]) / 2,
                   r"$(q_{84}(T)-q_{16}(T))/2$", mark_n=2)   # linear: a one-diagram process has T_g constant (spread 0)
    for gi, t in enumerate(GROUPS):
        g, r = np.array(st[(gi, "g")]), np.array(st[(gi, "R")])
        print(json.dumps({"group": t, "n": len(g), "med_log10_sd_g_over_sd_R": round(float(np.median(np.log10(g / r))), 3),
                          "n_g_narrower_by_10pct": int((g < 0.9 * r).sum())}))


def site_job(script, marker, out, extra=(), job_timeout=3600):
    """a CPU job on CC over the training and every held-out recipe (fg_levels.py's sets, the launch smoke's config);
    the result to data/<out>"""
    sys.path[:0] = [ROOT, HERE]
    from fg_levels import HELD, SMOKE, TRAIN
    from analysis.common.readers import site_python
    sets = [["train", TRAIN]] + [[k, v] for k, v in HELD.items()]
    res = site_python(script, [SMOKE, *extra, "'" + json.dumps(sets) + "'"], marker, job=True, timeout=600,
                      job_timeout=job_timeout)
    json.dump({"config": SMOKE, "args": list(extra), "processes": res}, open(os.path.join(DATA, out), "w"), indent=0)
    return res


def diagrams():
    res = site_job(DIAG, "FGDIAG", "fg_diagrams.json")
    print(len(res), "processes,", sum("error" in v for v in res.values()), "errors")


FACT = r'''
import json, os, sys, logging
import numpy as np
from omegaconf import OmegaConf, open_dict
logging.disable(logging.WARNING)
import experiment as X
from analysis.common.readers import find_pool, split_pool
from data_mmap import load_alphas
sys.path.insert(0, "tools")
import target_fg
cfg0, NEV, sets = OmegaConf.load(sys.argv[1]), int(sys.argv[2]), json.loads(sys.argv[3])
Q = [0.02, 0.16, 0.5, 0.84, 0.98]
res = {}
for tag, recipe in sets:
    cfg = cfg0.copy()
    with open_dict(cfg):
        cfg.data.processes_file = os.path.abspath(recipe)
        cfg.data.source = "recipes"
    e = X.AmplitudeExperiment(cfg)
    X.resolve_target_keys(e.cfg)
    X.resolve_model_block(e.cfg)
    e._resolve_recipe_config()
    e._slot_pdgs_by_name = {}
    specs = {s["name"]: s for s in e._recipe_specs}
    for name in e.cfg.data.dataset:
        if name in res:
            res[name]["sets"].append(tag)
            continue
        r = {"sets": [tag]}
        try:
            sq = tuple(specs[name]["sqrts"]) if specs[name].get("sqrts") else None
            roles = ["val", "test"] if tag == "train" else ["test", "val"]
            pool = next((p for ro in roles for p in [find_pool(name, sqrts=sq, role=ro, any_window=True)] if p), None)
            rows = np.load(pool, mmap_mode="r")
            n = (rows.shape[1] - 1) // 5
            mom, pid, amp = split_pool(np.asarray(rows[:NEV]), n)
            al = np.asarray(load_alphas(pool), dtype=np.float64)[:len(amp)]
            e._slot_pdgs_by_name[name] = [int(x) for x in pid[0]]
            e._fg_inner = True
            try:
                lnFR = -np.asarray(e._physics_logF(name, mom, alphas=al), dtype=np.float64)
            finally:
                e._fg_inner = False
            pdgs, path = e._fg_legs_path(name)
            proc = target_fg.load_process(name, registry_pdgs=tuple(pdgs), path=path, card=target_fg.run_card(e, name))
            f = target_fg._factors(e, name, np.asarray(mom, np.float64), al, lnFR, pdgs, proc)
            lnFg_run = -np.asarray(e._physics_logF(name, mom, alphas=al), dtype=np.float64)
            # ln F_P - ln F_R = ln X_P - [no external gluon] ln R: split into F_g's propagator sum X_P (couplings 1)
            # and the antenna R of F_R, which F_P drops only where no gluon is external
            lnXP = np.asarray(target_fg.log_X(np.asarray(mom, np.float64), al, proc, couplings="orders"), np.float64)
            r.update({"xp": [float(x) for x in np.quantile(lnXP, Q)],
                      "ant": [float(x) for x in np.quantile(f["F_P"] - f["F_R"] - lnXP, Q)]})
            r.update({"n": int(len(amp)), "has_gluon": bool(proc["has_gluon"]),
                      "check_max": float(np.abs(f["F_g"] - lnFg_run).max()),   # _factors' F_g against the run's
                      "prop": [float(x) for x in np.quantile(f["F_P"] - f["F_R"], Q)],
                      "coup": [float(x) for x in np.quantile(f["F_g"] - f["F_P"], Q)],
                      "total": [float(x) for x in np.quantile(f["F_g"] - f["F_R"], Q)]})
        except Exception as err:
            r["error"] = f"{type(err).__name__}: {str(err)[:200]}"
        res[name] = r
print("FGFACT " + json.dumps(res))
'''


def factors():
    res = site_job(FACT, "FGFACT", "fg_factors.json", extra=("500",), job_timeout=10800)
    bad = [k for k, v in res.items() if "error" in v or v["check_max"] > 1e-6]
    print(len(res), "processes;", len(bad), "with an error or _factors' F_g off the run's:", bad[:10])


GKEY = ["nog", "glu", "none", "loop1", "zh", "tr_nog", "tr_glu", "tr_loop"]   # short keys of GROUPS
NAMED = ["v4_us_acdgh", "v4_uux_addxgz", "v4_udx_dxguzz", "v4_gg_zh_loop", "hd_gg_zh_loop"]


def claims():
    """the numbers docs/results.tex quotes, as one JSON object (its last line): each command's printed lines keyed
    by group (GKEY), plus the named probes' coupling part and F_g level offset"""
    import contextlib
    import io
    global DRAW
    DRAW = False
    out = {}
    for name, fn in (("offsets", offsets), ("summary", summary), ("spread", spread), ("content", content),
                     ("parts", parts), ("pairs", pairs)):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            fn()
        for line in buf.getvalue().splitlines():
            if not line.startswith("{"):
                continue
            d = json.loads(line)
            if "panel" in d:
                key = [f"p{d['panel']}"]
            else:
                key = [d.pop("target")] if "target" in d else []
                key.append(GKEY[GROUPS.index(d.pop("group"))])
                for k in ("measure", "arm"):
                    if k in d:
                        key.append(d.pop(k))
            o = out.setdefault(name, {})
            for k in key[:-1]:
                o = o.setdefault(k, {})
            o.setdefault(key[-1], {}).update(d)
    Fa = json.load(open(os.path.join(DATA, "fg_factors.json")))["processes"]
    pair, S, L = load()
    rows = {x["name"]: x for x in S["rows"] if x["axis"] != "val"}
    out["probe"] = {n: {"coup": round(-Fa[n]["coup"][2], 2), "prop": round(-Fa[n]["prop"][2], 2) + 0.0,
                        "dT": round(L[n]["T_g"][2] - L[n]["T_R"][2], 2),
                        "low_g": round(-read(pair, rows[n])["g"]["bias"], 2)} for n in NAMED}
    for a, k in (("g", "T_g"), ("R", "T_R")):   # the content fit's miss med T - T_hat of each named probe
        w = content_fit(L, k)[0]
        for n in NAMED:
            out["probe"][n]["miss_" + a] = round(float(L[n][k][2] - content_features(L[n]["pdgs"]) @ w), 2)
    print(json.dumps(out))


def selftest():
    h = lambda g, n="p": {"group": g, "axis": "H1", "name": n}
    assert group(h("held_in"), [21, 2, 2, 21]) == 1 and group(h("held_out"), [1, -1, 23]) == 0
    assert group(h("held_none"), [21]) == 2 and group(h("held_none", "v4_ddx_ag_nlo"), [1, -1, 22, 21]) == 3
    assert group({"group": "train_other", "axis": "val", "name": "v4_x_nlo"}, [21, 21]) == 6
    assert group({"group": "train_loop", "axis": "val", "name": "q_loop"}, [21, 21, 23, 23]) == 7
    assert group(h("held_loop", "v4_gg_zh_loop"), [21]) == 4
    print("selftest ok")


if __name__ == "__main__":
    {"offsets": offsets, "pairs": pairs, "level": level, "claims": claims, "summary": summary, "content": content, "parts": parts, "spread": spread, "diagrams": diagrams, "factors": factors, "selftest": selftest}[sys.argv[1]]()
