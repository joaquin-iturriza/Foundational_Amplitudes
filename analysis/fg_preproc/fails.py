"""fg_preproc step 2 (Joaquin 2026-12-14, "Can you look into the processes where F_g fails or get no significant gain and
explain why?"): where the catalog_v4 F_g / F_R pair's F_g arm loses, and the target-side reason, as figures.

    python analysis/fg_preproc/fails.py offsets    figs/fails_offset, figs/fails_shape: per group, each probe's level
                                                   offset |med Delta| and spread med|Delta - med Delta|, both arms
    python analysis/fg_preproc/fails.py summary    per group: m_g, m_R, log10(m_g/m_R), probes worse/better, offset-dominated
    python analysis/fg_preproc/fails.py content    figs/fails_content: each held-out tree probe's level offset med Delta
                                                   against its med T minus the level a linear fit of the trained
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
    """the level a learner of particle content alone would give: a linear fit (ridge 0.1) of the trained tree
    processes' med T (k = T_g or T_R) on content_features; returns the weights and the fit's rms on them"""
    tr = [v for n, v in L.items() if k in v and "train" in v["sets"] and not n.endswith("_loop")]
    X = np.array([content_features(v["pdgs"]) for v in tr])
    y = np.array([v[k][2] for v in tr])
    w = np.linalg.solve(X.T @ X + 0.1 * np.eye(X.shape[1]), X.T @ y)
    return w, float(np.sqrt(np.mean((y - X @ w) ** 2)))


def content():
    """figs/fails_content: per held-out tree probe, the arm's level offset med Delta against how far its med T lies from
    the particle-content fit of the trained processes' levels, one panel per target"""
    pair, S, L = load()
    rows = [x for x in S["rows"] if x["lr"] is not None and x["axis"] in S["design_sets"]
            and group(x, L[x["name"]]["pdgs"]) in (0, 1, 2)]
    from scipy.stats import spearmanr
    recs, out = [], {}
    for i, (a, k) in enumerate((("g", "T_g"), ("R", "T_R"))):
        w, rms = content_fit(L, k)
        for x in rows:
            u = L[x["name"]][k][2] - content_features(L[x["name"]]["pdgs"]) @ w
            recs.append({"panel": i, "arm": str(group(x, L[x["name"]]["pdgs"])), "x": float(u), "y": read(pair, x)[a]["bias"]})
        for gi in (0, 1, 2):
            r = [d for d in recs if d["panel"] == i and d["arm"] == str(gi)]
            out[(k, gi)] = {"target": k, "group": GROUPS[gi], "n": len(r), "fit_rms_trained": round(rms, 3),
                            "med_abs_x": round(float(np.median([abs(d["x"]) for d in r])), 3),
                            "rho_x_offset": round(float(spearmanr([d["x"] for d in r], [d["y"] for d in r]).statistic), 3)}
    arms = {str(gi): {"label": GROUPS[gi], "color": c, "marker": m, "line": "", "ms": 3}
            for gi, c, m in ((0, "C1", "s"), (1, "C0", "o"), (2, "C2", "^"))}
    draw({"kind": "panels", "out": os.path.join(FIGS, "fails_content"), "arms": arms, "records": recs,
          "panels": [{"label": r"$T_g=\ln|\mathcal{M}|^2-\ln F_g$"}, {"label": r"$T_R=\ln|\mathcal{M}|^2-\ln F_R$"}],
          "xlabel": r"$\mathrm{med}\,T-\hat T(n_{\rm species})$", "ylabel": rf"$\mathrm{{med}}\,\Delta$,  ${DELTA}$",
          "panel_loc": "upper right", "legend": "lower left"})
    for v in out.values():
        print(json.dumps(v))


def parts():
    """figs/fails_parts: per group, each process's median over its events of the two parts of
    ln F_R - ln F_g = T_g - T_R (data/fg_factors.json): couplings ln F_P - ln F_g and propagators ln F_R - ln F_P"""
    pair, S, L = load()
    Fa = json.load(open(os.path.join(DATA, "fg_factors.json")))["processes"]
    rows = {x["name"]: x for x in S["rows"] if x["lr"] is not None and (x["axis"] == "val" or x["axis"] in S["design_sets"])}
    keep = {5: 0, 6: 1, 7: 2, 2: 3, 4: 4}   # trained no gluon, gluons, loop-induced; held out: no neighbour, gg->ZH
    recs, st = [], {}
    for n, x in rows.items():
        gi = keep.get(group(x, L[n]["pdgs"]))
        if gi is None:
            continue
        for a, k in (("c", "coup"), ("p", "prop")):
            v = -Fa[n][k][2]
            recs.append({"arm": a, "group": gi, "y": v})
            st.setdefault((gi, a), []).append(v)
    G = [GROUPS[i] for i in sorted(keep, key=keep.get)]
    labels = [f"{t} ({len(st[(i, 'c')])})" for i, t in enumerate(G)]
    arms = {"c": {"label": r"$\ln F_P-\ln F_g$", "color": "C2"}, "p": {"label": r"$\ln F_R-\ln F_P$", "color": "C4", "open": True}}
    draw({"kind": "box", "out": os.path.join(FIGS, "fails_parts"), "arms": arms, "groups": labels,
          "xlabel": r"$\mathrm{med}\,(\ln F_P-\ln F_g)$,  $\mathrm{med}\,(\ln F_R-\ln F_P)$",
          "xscale": "symlog", "xlinthresh": 0.1, "xlim": [-30, 30], "records": recs,
          "row_in": 0.45, "legend": "upper right"})
    for (gi, a), v in sorted(st.items()):
        print(json.dumps({"group": G[gi], "part": a, "n": len(v), "median": round(float(np.median(v)), 3),
                          "q10": round(float(np.quantile(v, .1)), 3), "q90": round(float(np.quantile(v, .9)), 3)}))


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


def selftest():
    h = lambda g, n="p": {"group": g, "axis": "H1", "name": n}
    assert group(h("held_in"), [21, 2, 2, 21]) == 1 and group(h("held_out"), [1, -1, 23]) == 0
    assert group(h("held_none"), [21]) == 2 and group(h("held_none", "v4_ddx_ag_nlo"), [1, -1, 22, 21]) == 3
    assert group({"group": "train_other", "axis": "val", "name": "v4_x_nlo"}, [21, 21]) == 6
    assert group({"group": "train_loop", "axis": "val", "name": "q_loop"}, [21, 21, 23, 23]) == 7
    assert group(h("held_loop", "v4_gg_zh_loop"), [21]) == 4
    print("selftest ok")


if __name__ == "__main__":
    {"offsets": offsets, "summary": summary, "content": content, "parts": parts, "spread": spread, "diagrams": diagrams, "factors": factors, "selftest": selftest}[sys.argv[1]]()
