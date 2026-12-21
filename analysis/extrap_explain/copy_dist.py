#!/usr/bin/env python3
"""extrap_explain, the copy question on the kinematic distributions in plain distances (Joaquin 2026-11-28, D632: "is it
just mimicking a close example?"; 2026-12-21 on fig s11c_c: "No clue what this is showing").

Per held-out target (step 11c's 22 t t~ H targets, their MadEvent test events) and per observable and energy, three
normalised 10-bin histograms on the same events: the truth, the network's prediction (the events reweighted by
|M|^2_pred/|M|^2_true) and the closest trained process P* (its |M|^2 on the target's events mapped at fixed
sum m_f/sqrt(s), s11c.label). d(a, b) = sqrt(mean over bins of (ln a_i - ln b_i)^2). P* is, per target, the labelled
trained candidate with the smallest d(truth, P), median over the target's (energy, observable) cells. A prediction
that copies P* has d(pred, P*) < d(pred, truth).
    python analysis/extrap_explain/copy_dist.py scratch_fetch   (local; a CC CPU job, call again) the from-scratch
        and D = 100 states on the two targets with from-scratch networks -> data/copy_dist_scratch_label.json
    python analysis/extrap_explain/copy_dist.py read            -> data/copy_dist.json
    python analysis/extrap_explain/copy_dist.py draw            -> figs/copy_dist.png/.pdf
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis"), HERE]

# the two t t~ H targets of step 10 with from-scratch networks (storyline4b draw; s4bft_scr_qn_* sweeps), read on the
# same MadEvent events as the fine-tunes (storyline4b FT_DSIGMA)
SCR_TARGETS = ("v4_ddx_httx", "v4_gg_httx")
# qn_zs first: s11c.label takes the events from the first state
SCR_STATES = ["qn_zs", "qn_d10", "qn_d100", "qn_d1000", "scr_qn_d10", "scr_qn_d100", "scr_qn_d1000"]
MAIN = ["qn_zs", "qn_d10", "qn_d1000"]
SRC = r"""
import json, sys
sys.path.insert(0, "analysis/extrap_explain")
import s11c, copy_dist
s11c.STATES = copy_dist.SCR_STATES
c = json.loads(sys.argv[1])
print("CDIST " + json.dumps(s11c.label(c)))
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
            r[st] = {"d_truth": float(np.median([dist(c["pred"][st], c["truth"]) for c in cs.values()])),
                     "d_P": float(np.median([dist(c["pred"][st], c["P"][P]) for c in cs.values()]))}
        res[t] = r
    return res


def scratch_fetch():
    from analysis.common.readers import site_python
    os.environ.setdefault("SITE_PYTHON_ITEM", "extrap_explain")
    lab = json.load(open(os.path.join(HERE, "data", "s11c_label.json")))
    pt = per_target({t: lab[t] for t in SCR_TARGETS}, MAIN)
    c = {t: [pt[t]["P"]] for t in SCR_TARGETS}
    d = site_python(SRC, ["'" + json.dumps(c) + "'"], "CDIST", job_timeout=3 * 3600)
    json.dump(d, open(os.path.join(HERE, "data", "copy_dist_scratch_label.json"), "w"))
    print({t: v.get("error") or {P: x.get("error", "ok") for P, x in v["P"].items()} for t, v in d.items()})


def boot_median(v, rng, n=2000):
    import numpy as np
    v = np.asarray(v, float)
    bs = [np.median(rng.choice(v, len(v))) for _ in range(n)]
    return [float(np.median(v)), *map(float, np.quantile(bs, [0.025, 0.975]))]


def read():
    import numpy as np
    lab = json.load(open(os.path.join(HERE, "data", "s11c_label.json")))
    res = per_target(lab, MAIN)
    rng = np.random.default_rng(0)
    summ = {"d_truth_P": boot_median([r["d_truth_P"] for r in res.values()], rng), "n": len(res)}
    for st in MAIN:
        summ[st] = {k: boot_median([r[st][k] for r in res.values()], rng) for k in ("d_truth", "d_P")}
        summ[st]["nearer_P"] = int(sum(r[st]["d_P"] < r[st]["d_truth"] for r in res.values()))
    out = {"per_target": res, "summary": summ}
    f = os.path.join(HERE, "data", "copy_dist_scratch_label.json")
    if os.path.exists(f):
        sl = json.load(open(f))
        for t in SCR_TARGETS:   # the rerun's truth and P* histograms are the main run's (same events, same map)
            a, b = cells(sl[t], pool(t)), cells(lab[t], pool(t))
            P = res[t]["P"]
            for k, c in a.items():
                assert c["truth"] == b[k]["truth"] and np.allclose(c["P"][P], b[k]["P"][P], rtol=1e-9), (t, k)
        out["scratch"] = per_target({t: sl[t] for t in SCR_TARGETS}, SCR_STATES)
    json.dump(out, open(os.path.join(HERE, "data", "copy_dist.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))
    return out


XT = {"qn_zs": 0, "qn_d10": 1, "qn_d100": 2, "qn_d1000": 3, "scr_qn_d10": 1, "scr_qn_d100": 2, "scr_qn_d1000": 3}
ARMS = {"pt_truth": {"label": r"pretrained: $d$(prediction, truth)", "color": "blue", "marker": "o"},
        "pt_P": {"label": r"pretrained: $d$(prediction, $P^*$)", "color": "orange", "marker": "s"},
        "scr_truth": {"label": r"from scratch: $d$(prediction, truth)", "color": "blue", "marker": "o",
                      "open": True, "line": "--"},
        "scr_P": {"label": r"from scratch: $d$(prediction, $P^*$)", "color": "orange", "marker": "s",
                  "open": True, "line": "--"},
        "ref": {"label": r"$d$(truth, $P^*$)",
                "color": "grey", "marker": None, "line": ":"}}


def draw():
    """figs/copy_dist: (a) the targets with P* read (17 of 22), median over targets (95% bootstrap over targets) of d(prediction, truth) and
    d(prediction, P*) for the all-QN pretraining at zero shot and fine-tuned on D = 10, 1000 events; (b) the two targets
    with from-scratch networks, their mean, bars spanning the two, fine-tuned and from scratch at D = 10, 100, 1000; the
    dotted line d(truth, P*) in each"""
    import numpy as np
    from tools.plot import draw as pdraw
    d = json.load(open(os.path.join(HERE, "data", "copy_dist.json")))
    s, recs = d["summary"], []
    for st in MAIN:
        for k, arm in (("d_truth", "pt_truth"), ("d_P", "pt_P")):
            m, lo, hi = s[st][k]
            recs.append({"panel": 0, "arm": arm, "x": XT[st], "y": m, "yerr": [m - lo, hi - m]})
    recs += [{"panel": 0, "arm": "ref", "x": x, "y": s["d_truth_P"][0]} for x in (-0.3, 3.3)]
    sc = d.get("scratch")
    if sc:
        for st in SCR_STATES:
            for k, kk in (("d_truth", "truth"), ("d_P", "P")):
                v = [sc[t][st][k] for t in SCR_TARGETS]
                arm = ("scr_" if st.startswith("scr_") else "pt_") + kk
                recs.append({"panel": 1, "arm": arm, "x": XT[st], "y": float(np.mean(v)),
                             "yerr": [float(np.mean(v) - min(v)), float(max(v) - np.mean(v))]})
        ref = float(np.mean([sc[t]["d_truth_P"] for t in SCR_TARGETS]))
        recs += [{"panel": 1, "arm": "ref", "x": x, "y": ref} for x in (-0.3, 3.3)]
    tk = {"xticks": [0, 1, 2, 3], "xticklabels": ["zero shot", "10", "100", "1000"], "xlabel": r"$D$, events of the target in training"}
    panels = [{"label": f"{s['n']} unseen $t\\bar tH$ processes", **tk}]
    if sc:
        panels.append({"label": r"$d\bar d\to t\bar tH$ and $gg\to t\bar tH$", **tk})
    base = os.path.join(HERE, "figs", "copy_dist")
    pdraw({"kind": "panels", "out": base, "panels": panels, "records": recs, "yscale": "log", "legend_spare": True,
           "panel_loc": "lower left",
           "ylabel": r"$d(a,b)=\sqrt{\langle(\ln h_a-\ln h_b)^2\rangle_{\rm bins}}$",
           "arms": {k: v for k, v in ARMS.items() if sc or not k.startswith("scr")}})
    return base


EX = {"truth": ("truth", "k", "--"), "P": (r"$P^*$, the closest trained process", "orange", None),
      "qn_zs": ("pretrained, zero shot", "blue", None), "qn_d10": ("pretrained, fine-tuned on $D=10$", "vermillion", None),
      "qn_d1000": ("pretrained, fine-tuned on $D=1000$", "green", None)}


def draw_ex():
    """figs/copy_dist_ex: the histograms behind figs/copy_dist on two targets: the median target by d(pred, truth) - d(pred, P*)
    zero shot, then the one where it is largest (the zero shot most nearer P* than the truth);
    per target the (energy, observable) cell where the zero-shot prediction differs most from the truth; each histogram over the truth's ten
    equal-population bins as (N/N_tot)/(N_t/N_t,tot) against the truth's cumulative fraction F_t"""
    import numpy as np
    import storyline4b as S
    from mimic_figs import tex
    from tools.plot import draw as pdraw
    lab = json.load(open(os.path.join(HERE, "data", "s11c_label.json")))
    pt = json.load(open(os.path.join(HERE, "data", "copy_dist.json")))["per_target"]
    g = lambda t: pt[t]["qn_zs"]["d_truth"] - pt[t]["qn_zs"]["d_P"]
    ts = sorted(pt, key=g)
    recs, panels = [], []
    for i, t in enumerate([ts[(len(ts) - 1) // 2], ts[-1]]):
        P, cs = pt[t]["P"], cells(lab[t], pool(t))
        (E, o), c = max(cs.items(), key=lambda kv: dist(kv[1]["truth"], kv[1]["pred"]["qn_zs"]))
        tr = np.asarray(c["truth"], float) / np.sum(c["truth"])
        F = list(np.arange(len(tr) + 1) / len(tr))
        for arm in EX:
            h = c["truth"] if arm == "truth" else c["P"][P] if arm == "P" else c["pred"][arm]
            y = list(np.asarray(h, float) / np.sum(h) / tr)
            recs += [{"panel": i, "arm": arm, "x": float(f), "y": float(v)} for f, v in zip(F, y + y[-1:])]
        en = "" if E == "None" else f", $\\sqrt{{s}}={float(E):g}$ GeV"
        nm = {"shat": r"$\sqrt{\hat s}$", "msys": r"$m_{t\bar t}$" if S.family(t) == "tth" else r"$m_{HH}$",
              "sum_m_over_sqrt_s": r"$\sum m_f/\sqrt{s}$", "ln_y_min": r"$\ln y_{\min}$", "ln_t_min": r"$\ln t_{\min}$",
              **{k: v.replace(" [GeV]", "") for k, v in S.XLAB.items()}}
        panels.append({"label": ("median target" if i == 0 else "most copy-like target") + f"\n{tex(t)}{en}\n$P^*$: " + tex(P).replace(" ($m_t", "\n($m_t"),
                       "xlabel": r"$F_{\rm truth}(" + nm.get(o, o).strip("$") + ")$"})
    base = os.path.join(HERE, "figs", "copy_dist_ex")
    pdraw({"kind": "panels", "out": base, "panels": panels, "records": recs, "yscale": "log", "panel_loc": "upper left",
           "legend_spare": True, "ylabel": r"$h/h_{\rm truth}$",
           "arms": {k: {"label": v[0], "color": v[1], "step": True, **({"linestyle": v[2], "zorder": 5} if v[2] else {})}
                    for k, v in EX.items()}})
    return base


def claims():
    """the numbers docs/results.tex quotes from data/copy_dist.json, one JSON line"""
    d = json.load(open(os.path.join(HERE, "data", "copy_dist.json")))
    r = lambda x: round(x, 2) if abs(x) >= 0.1 else round(x, 3)
    s, sc = d["summary"], d["scratch"]
    out = {"n": s["n"], "d_truth_P": [r(x) for x in s["d_truth_P"]]}
    for st in MAIN:
        out[st] = {"d_truth": [r(x) for x in s[st]["d_truth"]], "d_P": [r(x) for x in s[st]["d_P"]], "nearer_P": s[st]["nearer_P"]}
    out["scratch"] = {t: {"P": v["P"], "d_truth_P": r(v["d_truth_P"]),
                          **{st: [r(v[st]["d_truth"]), r(v[st]["d_P"])] for st in SCR_STATES}} for t, v in sc.items()}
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
    ap.add_argument("cmd", choices=["scratch_fetch", "read", "draw", "selftest", "claims"])
    {"scratch_fetch": scratch_fetch, "read": read, "draw": lambda: (draw(), draw_ex()), "selftest": selftest, "claims": claims}[ap.parse_args().cmd]()
