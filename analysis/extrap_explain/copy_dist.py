#!/usr/bin/env python3
"""extrap_explain, the copy question on the kinematic distributions in plain distances (Joaquin 2026-11-28, D632: "is it
just mimicking a close example?"; 2026-12-21 on fig s11c_c: "No clue what this is showing").

Per held-out target (step 11c's 22 t t~ H targets, their MadEvent test events) and per observable and energy, three
normalised 10-bin histograms on the same events: the truth, the network's prediction (the events reweighted by
|M|^2_pred/|M|^2_true) and the closest trained process P* (its |M|^2 on the target's events mapped at fixed
sum m_f/sqrt(s), s11c.label). d(a, b) = sqrt(mean over bins of (ln a_i - ln b_i)^2). P* is, per target, the labelled
trained candidate with the smallest d(truth, P), median over the target's (energy, observable) cells. A prediction
that copies P* has d(pred, P*) < d(pred, truth).
    python analysis/extrap_explain/copy_dist.py hist_fetch   (local; 4 CC CPU jobs, call again) every state's
        predicted histograms (six pretrainings zero shot and at D = 10, 100, 1000; from scratch on the two targets
        with those networks) -> data/copy_dist_hist.json
    python analysis/extrap_explain/copy_dist.py read            -> data/copy_dist.json
    python analysis/extrap_explain/copy_dist.py draw            -> figs/copy_dist.png/.pdf
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis"), HERE]

# the two t t~ H targets of step 10 with from-scratch networks (storyline4b draw; s4bft_scr_* sweeps), read on the
# same MadEvent events as the fine-tunes (storyline4b FT_DSIGMA)
SCR_TARGETS = ("v4_ddx_httx", "v4_gg_httx")
# every pretraining of s11c_c zero shot and fine-tuned at D = 10, 100, 1000 (step 15, repo-reviewer FIX 22255d589);
# from scratch where it exists: the all-QN and PDG id, token inputs on SCR_TARGETS
ARMS6 = ("qn", "no_BL", "no_BL_spin", "pid", "species", "species_mass")
FT_ARMS = ARMS6
DS = ("zs", "d10", "d100", "d1000")
ALL = [f"{a}_zs" for a in ARMS6] + [f"{a}_{d}" for a in FT_ARMS for d in DS[1:]]   # qn_zs first: the events come from it
SCR_ALL = [f"scr_{a}_{d}" for a in ("qn", "pid") for d in DS[1:]]
HIST_SRC = r"""
import json, sys
sys.path.insert(0, "analysis/extrap_explain")
import copy_dist
print("CHIST " + json.dumps(copy_dist.hist(sys.argv[1:])))
# FT_ARMS = ARMS6 (step 15): this line changes the command, so site_python does not read the earlier two-arm result
"""


def lnh(h):
    import numpy as np
    h = np.asarray(h, float)
    return np.log(h / h.sum())


def dist(a, b):
    import numpy as np
    return float(np.sqrt(np.mean((lnh(a) - lnh(b)) ** 2)))


def pool(t):
    """the candidates P* is chosen from: S_true (the trained processes within the truth's spread of its closest, by the
    |M|^2 profile measure) and P_top (the closest trained top process), none of them chosen by a prediction
    (repo-reviewer 2026-12-21: the zero-shot S_pred members also labelled in s11c would let the prediction under test
    pick its own P*)"""
    v = json.load(open(os.path.join(HERE, "data", "s11c_v3diff.json")))[t]
    return set(v["S_true_v3"]) | ({v["P_top"]} if v["P_top"] else set())


def cells(rec, keep):
    """{(energy, observable): {truth, pred, P: {candidate: hist}}} over the candidates in keep passing s11c's Kish and
    window gates at that energy, cells with an empty bin in the truth or P left out"""
    import numpy as np
    import s11c
    out = {}
    for P, x in rec["P"].items():
        if "error" in x or P not in keep:
            continue
        for E, er in x["energies"].items():
            if er["kish"] < s11c.KISH_MIN or er["outside_window"] > s11c.WIN_MAX:
                continue
            for o, ob in er["obs"].items():
                if min(ob["truth"]) <= 0 or min(ob["P"]) <= 0:
                    continue
                c = out.setdefault((E, o), {"truth": ob["truth"], "pred": ob["pred"], "P": {}})
                c["P"][P] = ob["P"]
    return out


def closest(cs):
    """P*: among candidates present in every cell, the smallest median d(truth, P); (P*, that distance)"""
    import numpy as np
    Ps = set.intersection(*[set(c["P"]) for c in cs.values()])
    if not Ps:
        return None, None
    dP = {P: float(np.median([dist(c["truth"], c["P"][P]) for c in cs.values()])) for P in sorted(Ps)}
    P = min(dP, key=dP.get)
    return P, dP[P]


def per_target(lab, states):
    """per target with P* read: P*, d(truth, P*) and, for each state of `states` the target has, the medians over its
    cells of d(prediction, truth) and d(prediction, P*)"""
    import numpy as np
    res = {}
    for t, rec in lab.items():
        if "error" in rec:
            continue
        cs = cells(rec, pool(t))
        P, dTP = closest(cs) if cs else (None, None)
        if P is None:
            continue
        r = {"P": P, "d_truth_P": dTP, "n_cells": len(cs)}
        for st in states:
            if all(st in c["pred"] for c in cs.values()):
                r[st] = {"d_truth": float(np.median([dist(c["pred"][st], c["truth"]) for c in cs.values()])),
                         "d_P": float(np.median([dist(c["pred"][st], c["P"][P]) for c in cs.values()]))}
        res[t] = r
    return res


def hist(targets):
    """(CC, CPU) per target: every state's predicted histogram on the truth's equal-population bins of s11c.label (the
    same events, observables, energies and edges, rebuilt here; read() checks the truth against s11c_label's), with the
    edges in the observable's units (outer edges the events' min and max) for drawing"""
    import numpy as np
    import s11c
    import storyline4b as S
    import mimic_measure as M
    out = {}
    for t in targets:
        try:
            s11c.STATES = ALL + (SCR_ALL if t in SCR_TARGETS else [])
            rd = s11c._reads(t)
            z0 = rd[s11c.STATES[0]]
            mom, pdg, sh = S.read_momenta(z0)
            obs = {"shat": sh, **S.observables(mom, pdg[0, 2:], S.family(t))}
            kx, _ = M.kin(mom)
            obs.update({"sum_m_over_sqrt_s": kx[:, 0], "ln_y_min": kx[:, 1], "ln_t_min": kx[:, 2]})
            ee = s11c.POOLS[t].startswith("ee4_")
            rec = {}
            for E in (np.unique(np.round(sh)) if ee else [None]):
                sel = np.round(sh) == E if ee else np.ones(len(sh), bool)
                for o, v in obs.items():
                    v = np.asarray(v)[sel]
                    if np.unique(v).size < s11c.NB:
                        continue
                    e = np.quantile(v, np.linspace(0, 1, s11c.NB + 1))
                    e[0], e[-1] = -np.inf, np.inf
                    tr = np.histogram(v, e)[0].tolist()   # read() checks it against s11c_label's
                    ed = e.copy()
                    ed[0], ed[-1] = v.min(), v.max()
                    rec.setdefault(str(E), {})[o] = {
                        "edges": ed.tolist(), "truth": tr,
                        "pred": {st: np.histogram(v, e, weights=np.exp(np.asarray(z["q"], float) - np.asarray(z["t"], float))[sel])[0].tolist()
                                 for st, z in rd.items()}}
            out[t] = rec
        except Exception as ex:   # listed by name, never dropped
            out[t] = {"error": f"{type(ex).__name__}: {ex}"}
    return out


def hist_fetch():
    """(local; a CC CPU job, call again) hist on the 22 targets -> data/copy_dist_hist.json"""
    from analysis.common.readers import site_python
    os.environ.setdefault("SITE_PYTHON_ITEM", "extrap_explain")
    lab = json.load(open(os.path.join(HERE, "data", "s11c_label.json")))
    d, pend = {}, 0
    for k in range(4):   # four CPU jobs: one output line each stays a few hundred kB
        try:
            d.update(site_python(HIST_SRC + f"# shard {k}\n", sorted(lab)[k::4], "CHIST", job_timeout=3 * 3600))
        except SystemExit as e:   # submitted or not ended yet: the call again reads it
            if "runs as a CPU job" not in str(e.code):
                raise
            pend += 1
    if pend:
        return print(f"{pend} of 4 shards not ended; call again")
    json.dump(d, open(os.path.join(HERE, "data", "copy_dist_hist.json"), "w"))
    print({t: v.get("error", "ok") for t, v in d.items()})


def boot_median(v, rng, n=2000):
    import numpy as np
    v = np.asarray(v, float)
    bs = [np.median(rng.choice(v, len(v))) for _ in range(n)]
    return [float(np.median(v)), *map(float, np.quantile(bs, [0.025, 0.975]))]


GROUPS = ("tth", "multih", "scr")   # the t t~ H + X family, the H H t t~ family, the two targets with from-scratch networks


def group_stat(v, rng):
    """the design (step 13 revision): more than 2 targets the median with its 95% bootstrap over targets; 2 the mean, bars spanning both"""
    import numpy as np
    return boot_median(v, rng) if len(v) > 2 else [float(np.mean(v)), float(min(v)), float(max(v))]


def merged():
    """s11c_label with every state's predicted histograms of data/copy_dist_hist.json in place of its own (the truth
    histograms checked equal, cell by cell); a target whose hist job failed refuses (no silent fallback to s11c_label's
    states, design-reviewer 2026-12-21)"""
    lab = json.load(open(os.path.join(HERE, "data", "s11c_label.json")))
    H = json.load(open(os.path.join(HERE, "data", "copy_dist_hist.json")))
    bad = {t: v["error"] for t, v in H.items() if "error" in v and "error" not in lab[t]}
    assert not bad and set(H) == set(lab), ("hist failed or missing", bad, set(lab) - set(H))
    for t, rec in lab.items():
        if "error" in rec:
            continue
        for x in rec["P"].values():
            for E, er in x.get("energies", {}).items():
                for o, ob in er["obs"].items():
                    h = H[t][E][o]
                    assert ob["truth"] == h["truth"], (t, E, o, "truth histogram differs from s11c_label's")
                    ob["pred"] = h["pred"]
    return lab, H, bad


def read():
    import numpy as np
    import storyline4b as S
    lab, H, bad = merged()
    res = per_target(lab, ALL + SCR_ALL)
    rng = np.random.default_rng(0)
    members = {"tth": [t for t in res if S.family(t) == "tth"], "multih": [t for t in res if S.family(t) == "multih"],
               "scr": [t for t in SCR_TARGETS if t in res]}
    summ = {"hist_errors": bad}
    for g, ts in members.items():
        sg = {"targets": ts, "d_truth_P": group_stat([res[t]["d_truth_P"] for t in ts], rng)}
        for st in ALL + (SCR_ALL if g == "scr" else []):
            have = [t for t in ts if st in res[t]]
            if not have:
                continue
            # every point of a group over the same targets (design-reviewer 2026-12-21), the scratch states on theirs
            assert have == ts, (g, st, "targets differ from the group's", sorted(set(ts) - set(have)))
            sg[st] = {k: group_stat([res[t][st][k] for t in have], rng) for k in ("d_truth", "d_P")}
            sg[st]["nearer_P"], sg[st]["n"] = int(sum(res[t][st]["d_P"] < res[t][st]["d_truth"] for t in have)), len(have)
        summ[g] = sg
    out = {"per_target": res, "summary": summ}
    json.dump(out, open(os.path.join(HERE, "data", "copy_dist.json"), "w"), indent=1)
    print(json.dumps({g: {st: (v["nearer_P"], v["n"]) for st, v in sg.items() if isinstance(v, dict) and "n" in v}
                      for g, sg in summ.items() if g in GROUPS}))
    return out


XT = {"zs": 0, "d10": 1, "d100": 2, "d1000": 3}
ARMN = {"qn": "all quantum numbers", "no_BL": "without $B$, $L$", "no_BL_spin": "without $B$, $L$, spin",
        "pid": "PDG id, token", "species": "PDG id, linear", "species_mass": "PDG id + mass, linear"}
ARMS = {"pt_truth": {"label": r"pretrained: $d$(prediction, truth)", "color": "blue", "marker": "o"},
        "pt_P": {"label": r"pretrained: $d$(prediction, $P^*$)", "color": "orange", "marker": "s"},
        "scr_truth": {"label": r"from scratch: $d$(prediction, truth)", "color": "blue", "marker": "o",
                      "open": True, "line": "--"},
        "scr_P": {"label": r"from scratch: $d$(prediction, $P^*$)", "color": "orange", "marker": "s",
                  "open": True, "line": "--"},
        "ref": {"label": r"$d$(truth, $P^*$)", "color": "grey", "marker": None, "line": ":"}}


def glabel(g, sg):
    import storyline4b as S
    from mimic_figs import tex
    if g == "scr":
        return r"$\,{\rm and}\,$".join(tex(t) for t in sg["targets"])
    return {"tth": S.FAMILIES["tth"], "multih": r"$HHt\bar t$"}[g] + f", {len(sg['targets'])} targets"


def draw_zs():
    """figs/copy_dist_zs: zero shot, per family (t t~ H + X, H H t t~) and pretraining, d(prediction, truth),
    d(prediction, P*) and d(truth, P*) (15 targets: median and 95% bootstrap over targets; 2: mean, bars spanning both)"""
    from tools.plot import draw as pdraw
    s = json.load(open(os.path.join(HERE, "data", "copy_dist.json")))["summary"]
    recs, heads = [], []
    for g in ("tth", "multih"):
        for i, a in enumerate(ARMS6):
            row = f"{g}/{a}"
            if i == 0:
                heads.append([row, glabel(g, s[g])])
            for k, arm in (("d_truth", "pt_truth"), ("d_P", "pt_P")):
                m, lo, hi = s[g][f"{a}_zs"][k]
                recs.append({"arm": arm, "row": row, "label": ARMN[a], "x": m, "xerr": [m - lo, hi - m]})
            m, lo, hi = s[g]["d_truth_P"]
            recs.append({"arm": "ref_pt", "row": row, "label": ARMN[a], "x": m, "xerr": [m - lo, hi - m]})
    base = os.path.join(HERE, "figs", "copy_dist_zs")
    pdraw({"kind": "ranked", "out": base, "order": "given", "legend": "lower right", "records": recs, "headings": heads,
           "xscale": "log", "xticks": [0.05, 0.1, 0.2, 0.5], "h_mult": 2.0, "xlabel": r"$d(a,b)=\sqrt{\langle(\ln h_a-\ln h_b)^2\rangle_{\rm bins}}$, zero shot",
           "arms": {"pt_truth": dict(ARMS["pt_truth"], label=r"$d$(prediction, truth)"),
                    "pt_P": dict(ARMS["pt_P"], label=r"$d$(prediction, $P^*$)"),
                    "ref_pt": {"label": r"$d$(truth, $P^*$)", "color": "grey", "marker": "x"}}})
    return base


def draw():
    """figs/copy_dist: one panel per (target group, input): rows the t t~ H + X family, the two targets with
    from-scratch networks and the H H t t~ family; columns the six pretrainings; in each d(prediction,
    truth) and d(prediction, P*) against D (zero shot, fine-tuned at 10, 100, 1000), d(truth, P*) dotted, and in the
    second row the from-scratch network with the same input"""
    from tools.plot import draw as pdraw
    s = json.load(open(os.path.join(HERE, "data", "copy_dist.json")))["summary"]
    recs, panels = [], []
    tk = {"xticks": [0, 1, 2, 3], "xticklabels": ["zero shot", "10", "100", "1000"]}
    for g in ("tth", "scr", "multih"):   # the from-scratch targets (2 of the 15) under the 15 (cold read 2)
        st = "median, 95% interval" if len(s[g]["targets"]) > 2 else "mean, range of the 2"
        for a in FT_ARMS:
            i = len(panels)
            panels.append({"label": glabel(g, s[g]) + f"\n{st}\n" + ARMN[a], **tk})
            for src, pre in (("pt", ""), ("scr", "scr_")):
                for d in DS:
                    v = s[g].get(f"{pre}{a}_{d}")
                    if v is None:
                        continue
                    for k, kk in (("d_truth", "truth"), ("d_P", "P")):
                        m, lo, hi = v[k]
                        recs.append({"panel": i, "arm": f"{src}_{kk}", "x": XT[d], "y": m, "yerr": [m - lo, hi - m]})
            recs += [{"panel": i, "arm": "ref", "x": x, "y": s[g]["d_truth_P"][0]} for x in (-0.3, 3.3)]
    base = os.path.join(HERE, "figs", "copy_dist")
    pdraw({"kind": "panels", "out": base, "panels": panels, "records": recs, "yscale": "log", "legend_spare": True,
           "ncols": len(FT_ARMS), "panel_loc": "lower left", "xlabel": r"$D$, events of the target in training",
           "ylabel": r"$d(a,b)=\sqrt{\langle(\ln h_a-\ln h_b)^2\rangle_{\rm bins}}$", "arms": ARMS})
    return base


EX = {"P": (r"$P^*$, the closest trained process", "orange", "-"),
      "qn_zs": ("pretrained, zero shot", "blue", "-"), "qn_d10": ("pretrained, fine-tuned on $D=10$", "purple", "-"),
      "qn_d1000": ("pretrained, fine-tuned on $D=1000$", "green", "-"),
      "scr_qn_d10": ("from scratch, $D=10$", "purple", "--"), "scr_qn_d1000": ("from scratch, $D=1000$", "green", "--")}


def ex_targets(pt):
    """the example targets: of t t~ H + X the median and the most copy-like (largest d(pred, truth) - d(pred, P*)
    zero shot), of H H t t~ the most copy-like, and g g -> t t~ H (from-scratch networks)"""
    import storyline4b as S
    g = lambda t: pt[t]["qn_zs"]["d_truth"] - pt[t]["qn_zs"]["d_P"]
    tth = sorted((t for t in pt if S.family(t) == "tth"), key=g)
    hh = sorted((t for t in pt if S.family(t) == "multih"), key=g)
    out = [("median target", tth[(len(tth) - 1) // 2]), ("target nearest $P^*$", tth[-1]), ("target nearest $P^*$", hh[-1])]
    return out + [("with from scratch", "v4_gg_httx")] if all(t != "v4_gg_httx" for _, t in out) else out


def draw_ex():
    """figs/copy_dist_ex_<k>: per example target the (energy, observable) cell at its median of d(pred, truth) -
    d(pred, P*) zero shot: the truth's, P*'s and the predictions' histograms over the truth's ten
    equal-population bins as (1/N) dN/dx, each normalised to unit area, with the ratio to the truth below"""
    import numpy as np
    import storyline4b as S
    from mimic_figs import tex
    from tools.plot import draw as pdraw
    lab, H, _ = merged()
    pt = json.load(open(os.path.join(HERE, "data", "copy_dist.json")))["per_target"]
    nm = {"shat": r"$\sqrt{\hat s}$ [GeV]", "sum_m_over_sqrt_s": r"$\sum m_f/\sqrt{s}$", "ln_y_min": r"$\ln y_{\min}$",
          "ln_t_min": r"$\ln t_{\min}$", **S.XLAB}
    bases = []
    for k, (role, t) in enumerate(ex_targets(pt)):
        P, cs = pt[t]["P"], cells(lab[t], pool(t))
        # the cell at the target's median of d(pred, truth) - d(pred, P*) zero shot: the observable that represents
        # the target's choice (cold read 2026-12-21: the worst cell of a target picked as nearest P* showed no copy)
        gap = lambda kv: dist(kv[1]["pred"]["qn_zs"], kv[1]["truth"]) - dist(kv[1]["pred"]["qn_zs"], kv[1]["P"][P])
        srt = sorted(cs.items(), key=gap)
        (E, o), c = srt[(len(srt) - 1) // 2]
        ed = np.asarray(H[t][E][o]["edges"], float)
        w = np.diff(ed)
        dens = lambda h: (np.asarray(h, float) / np.sum(h) / w).tolist()
        tr = dens(c["truth"])
        recs = [{"arm": a, "edges": ed.tolist(), "truth": tr, "pred": dens(c["P"][P] if a == "P" else c["pred"][a])}
                for a in EX if a == "P" or a in c["pred"]]
        msys = r"$m_{t\bar t}$ [GeV]" if S.family(t) == "tth" else r"$m_{HH}$ [GeV]"
        en = "" if E == "None" else f", $\\sqrt{{s}}={float(E):g}$ GeV"
        base = os.path.join(HERE, "figs", f"copy_dist_ex_{k}")
        pdraw({"kind": "truepred", "out": base, "records": recs, "legend_cell": True,
               "xscale": "log" if o in S.LOGX and ed[0] > 0 else None,
               "xlabel": msys if o == "msys" else nm.get(o, o), "ylabel": r"$(1/N)\,dN/dx$",
               "ratio_label": r"$h/h_{\rm truth}$", "legend_title": f"{role}: {tex(t)}{en}",
               "arms": {a: {"label": (r"$P^*$ = " + tex(P)) if a == "P" else v[0], "color": v[1], "line": v[2]}
                        for a, v in EX.items() if any(r["arm"] == a for r in recs)}})
        bases.append(base)
    return bases


def claims():
    """the numbers docs/results.tex quotes from data/copy_dist.json, one JSON line: per group its target count,
    d(truth, P*) and per state [centre, lo, hi] of d(prediction, truth) and d(prediction, P*) and the count nearer P*;
    per from-scratch target its states' [d(prediction, truth), d(prediction, P*)]"""
    d = json.load(open(os.path.join(HERE, "data", "copy_dist.json")))
    r = lambda x: round(x, 2) if abs(x) >= 0.1 else round(x, 3)
    out = {}
    for g in GROUPS:
        sg = d["summary"][g]
        out[g] = {"n": len(sg["targets"]), "d_truth_P": [r(x) for x in sg["d_truth_P"]]}
        for st, v in sg.items():
            if isinstance(v, dict):
                out[g][st] = {"d_truth": [r(x) for x in v["d_truth"]], "d_P": [r(x) for x in v["d_P"]], "nearer_P": v["nearer_P"]}
    out["scratch"] = {t: {"P": d["per_target"][t]["P"], "d_truth_P": r(d["per_target"][t]["d_truth_P"]),
                          **{st: [r(v["d_truth"]), r(v["d_P"])] for st, v in d["per_target"][t].items() if isinstance(v, dict)}}
                      for t in SCR_TARGETS if t in d["per_target"]}
    # every target's zero-shot pair, for the examples the text names (notes-editor 2026-12-21)
    out["zs"] = {t: [r(v["qn_zs"]["d_truth"]), r(v["qn_zs"]["d_P"])] for t, v in d["per_target"].items()}
    print(json.dumps(out))


def selftest():
    import numpy as np
    assert dist([1, 2, 3], [2, 4, 6]) == 0   # normalised: a scale is no distance
    c = np.log(0.5 * (1 + np.e ** 2))   # ln(h_a/h_b) per bin after normalising: c, c - 2
    assert abs(dist([1, 1], [1, np.e ** 2]) - np.sqrt((c ** 2 + (c - 2) ** 2) / 2)) < 1e-12
    cs = {("None", "x"): {"truth": [1, 1], "pred": {}, "P": {"a": [1, 2], "b": [1, 1.1]}}}
    assert closest(cs)[0] == "b"
    print("selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["hist_fetch", "read", "draw", "selftest", "claims"])
    {"hist_fetch": hist_fetch, "read": read, "draw": lambda: (draw_zs(), draw(), draw_ex()), "selftest": selftest, "claims": claims}[ap.parse_args().cmd]()
