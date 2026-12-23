"""fg_preproc [14]: six pretrainings, the factor F of the target ln(|M|^2/F) (F_R, F_g, or F_g with its gluon rule for
every process, data.target_physics_fg_one_rule) times the training catalogue (as it was, or with 10 processes added,
added_recipe.py), on held-out processes: what adding the processes and what the one rule change. The outcome rule is
the design's (design_added_2026-12-24.txt), coded here before any run.

    python analysis/fg_preproc/added_read.py noise      the seed noise of each group's median (seed_noise.RUNS)
    python analysis/fg_preproc/added_read.py fetch      the six reads on CC (pair_read.REMOTE) to data/added_reads.json
    python analysis/fg_preproc/added_read.py analyse    numbers, labels, figs/added_level
    python analysis/fg_preproc/added_read.py claims | selftest

Level error of a process: e = med_events ln(|M|^2_pred/|M|^2_true); a group's E = med over its samples of |e|.
"""
import json
import os
import sys
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, HERE]
import fails as F  # noqa: E402
import pair_why as W  # noqa: E402
import seed_noise as S  # noqa: E402
from added_recipe import ADD  # noqa: E402
from tg_read import species  # noqa: E402

DATA, FIGS = os.path.join(HERE, "data"), os.path.join(HERE, "figs")
RUNS = {("R", 0): "runs/fgpre_v4_targetR_T16770_s42", ("g", 0): "runs/fgpre_v4_targetFg_T16770_s42",
        ("one", 0): "runs/fgpre_v4_targetFg1rule_T16770_s42", ("R", 1): "runs/fgpre_v4plus10_targetR_T16770_s42",
        ("g", 1): "runs/fgpre_v4plus10_targetFg_T16770_s42", ("one", 1): "runs/fgpre_v4plus10_targetFg1rule_T16770_s42"}
TH = 0.30      # the largest difference between two of the four older seeds in E over the 13 (0.29) or the 14 (0.19), rounded up
TH_KEEP = 0.05  # twice the same over the two groups with a trained final state (0.025)


def groups():
    """{group: [held-out processes]} and {process: its key for resampling}"""
    rows, grp, _, _ = W.level_data()
    L = F.load()[2]
    cls = {species(L[n]["pdgs"]) for n in ADD}
    glu = {n: 21 in L[n]["pdgs"] for n in rows}
    p27 = [n for n in rows if grp[n] == 2 and glu[n]]
    jump = W.gluon_added(rows, L)
    g = {"gain": [n for n in p27 if species(L[n]["pdgs"]) in cls], "rest": [n for n in p27 if species(L[n]["pdgs"]) not in cls],
         "jump": [n for n in p27 if n in jump], "other": [n for n in p27 if n not in jump], "all27": p27,
         "glu": [n for n in rows if grp[n] == 1], "nog": [n for n in rows if grp[n] == 0]}
    assert [len(g[k]) for k in ("gain", "rest", "jump", "other")] == [13, 14, 9, 18] and not set(ADD) & set(rows)
    return g, {n: F.process(L[n]["pdgs"]) for n in rows}, {n: rows[n]["axis"] for n in rows}


def need(n):
    """the fewest of n processes closer whose one-sided sign test is below 5%"""
    return next(k for k in range(n + 1) if sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n < 0.05)


def change(a, b, th):
    """the label of going from errors |e| a to b (same processes): improves, worse or not shown"""
    a, b = np.abs(a), np.abs(b)
    d, k = float(np.median(b) - np.median(a)), need(len(a))
    lab = "improves" if d < -th and (b < a).sum() >= k else "worse" if d > th and (b > a).sum() >= k else "not shown"
    return {"from": round(float(np.median(a)), 3), "to": round(float(np.median(b)), 3), "change": round(d, 3),
            "closer": int((b < a).sum()), "of": len(a), "need": k, "label": lab}


def labels(e, g):
    """the design's outcomes in its order, from e[(arm, added)][process]"""
    v = lambda a, k: np.array([e[a][n] for n in g[k]])
    E = lambda a, k: float(np.median(np.abs(v(a, k))))
    out = {"A": {}, "B": {}, "C": {}}
    for f in ("g", "R", "one"):                                   # A: adding the processes, per factor
        out["A"][f] = {k: change(v((f, 0), k), v((f, 1), k), TH) for k in ("gain", "rest", "all27", "jump", "other")}
    a = out["A"]
    x = a["g"]["gain"]
    out["A_reaches_FR"] = x["label"] == "improves" and x["to"] <= E(("R", 1), "gain") + TH
    out["A_why"] = None if x["label"] != "improves" else \
        "2->5 processes in training" if a["g"]["rest"]["label"] == "improves" else \
        "same final-state counts" if x["change"] < a["g"]["rest"]["change"] - TH else "not separated"
    out["A_more_than_FR"] = x["change"] < a["R"]["gain"]["change"] - TH
    for k in ("all27", "jump", "other", "gain", "rest"):          # B: the one rule, same catalogue
        out["B"][k] = change(v(("g", 0), k), v(("one", 0), k), TH)
        out["B"][k]["reaches_FR"] = out["B"][k]["label"] == "improves" and E(("one", 0), k) <= E(("R", 0), k) + TH
    for k in ("glu", "nog"):                                      # its price where F_g was good
        out["B"][k] = change(v(("g", 0), k), v(("one", 0), k), TH_KEEP)
        out["B"][k]["FR"] = round(E(("R", 0), k), 3)
    out["C"] = {k: change(v(("g", 0), k), v(("one", 1), k), TH) for k in ("all27", "other")}     # both
    out["other18"] = "the form" if out["B"]["other"]["label"] == "improves" else \
        "the missing processes" if a["g"]["other"]["label"] == "improves" else "cause open"
    return out


def noise():
    g, _, ax = groups()
    lev = lambda r, n: float(np.median(np.subtract(*(np.load(p)[k].astype(float) for k in "qt")))) \
        if os.path.exists(p := os.path.join(S.SR, r, ax[n], n + ".npz")) else None
    for k, ns in g.items():
        e = {r: {n: lev(r, n) for n in ns} for r in S.RUNS}
        ns = [n for n in ns if all(e[r][n] is not None for r in S.RUNS)]
        m = [float(np.median([abs(e[r][n]) for n in ns])) for r in S.RUNS] if ns else []
        print(json.dumps({"noise": k, "n": len(ns), "E_per_seed": [round(x, 3) for x in m], "max_diff": round(max(m) - min(m), 3) if m else None}))


def fetch():
    from analysis.common.readers import site_python
    from pair_read import REMOTE
    r = site_python(REMOTE, list(RUNS.values()), "PAIRREAD", job=True, job_timeout=1200)
    json.dump(r, open(os.path.join(DATA, "added_reads.json"), "w"), indent=0)
    for k, v in RUNS.items():
        print(k, {a: len(x) for a, x in r[v]["reads"].items()})


def errors(stat="bias"):
    r = json.load(open(os.path.join(DATA, "added_reads.json")))
    _, _, ax = groups()
    return {k: {n: r[v]["reads"][ax[n]][n][stat] for n in ax} for k, v in RUNS.items()}


def analyse(draw=True):
    g, proc, _ = groups()
    e = errors()
    lab = labels(e, g)
    print(json.dumps(lab, indent=1))
    for stat in ("med", "mse"):
        x = errors(stat)
        print(json.dumps({stat: {k: {f"{a}{'+10' if p else ''}": round(float(np.median([x[(a, p)][n] for n in ns])), 4)
                                     for a, p in RUNS} for k, ns in g.items()}}))
    recs = []
    order = [("gain", "gluon, new final state,\nsame counts among the 10 added"), ("rest", "gluon, new final state,\nnot among the 10 added"),
             ("glu", "gluon, trained final state"), ("nog", "no gluon, trained final state")]
    arms = {"R": ("$F_R$", "vermillion", "s"), "g": ("$F_g$", "blue", "o"), "one": ("$F_g$, one rule", "green", "D")}
    for i, (k, _) in enumerate(order):
        for j, (a, p) in enumerate((a, p) for a in arms for p in (0, 1)):
            m, err = W.med_err([abs(e[(a, p)][n]) for n in g[k]], [proc[n] for n in g[k]])
            recs.append({"panel": 0, "arm": f"{a}{p}", "x": m, "y": i + (j - 2.5) * 0.13, "xerr": err, "yerr": 0})
    if draw:
        W.draw({"kind": "panels", "out": os.path.join(FIGS, "added_level"), "records": recs,
                "arms": {f"{a}{p}": {"label": f"{l}, {'10 processes added' if p else 'catalogue as it was'}", "color": c, "marker": m,
                                     "line": "", "open": not p} for a, (l, c, m) in arms.items() for p in (0, 1)},
                "panels": [{"label": "", "ylabel": "", "ylim": [3.6, -2.4], "yticks": list(range(4)),
                            "yticklabels": [f"{l} ({len(g[k])})" for k, l in order],
                            "xlabel": r"$\mathrm{med}_\mathrm{processes}\,|\,\mathrm{med}_\mathrm{events}\ln(|\mathcal{M}|^2_\mathrm{pred}/|\mathcal{M}|^2_\mathrm{true})|$"}],
                "fixed_y": True, "legend": "upper right"})
    return lab


def selftest():
    assert (need(13), need(14), need(9), need(18), need(27)) == (10, 11, 8, 13, 19)
    n = [str(i) for i in range(20)]
    g = {k: n for k in ("gain", "rest", "jump", "other", "all27", "glu", "nog")}
    flat = lambda x: dict.fromkeys(n, x)
    e = {("R", 0): flat(.4), ("g", 0): flat(-2.), ("one", 0): flat(.5), ("R", 1): flat(.4), ("g", 1): flat(1.9), ("one", 1): flat(.4)}
    r = labels(e, g)
    assert r["A"]["g"]["gain"]["label"] == "not shown" and r["B"]["other"]["label"] == "improves" and r["other18"] == "the form"
    assert r["B"]["all27"]["reaches_FR"] and not r["A_reaches_FR"] and r["B"]["nog"]["label"] == "improves"
    e[("g", 1)] = flat(.5)
    r = labels({**e, ("one", 0): flat(2.5)}, g)
    assert r["A_reaches_FR"] and r["A_why"] == "2->5 processes in training" and r["other18"] == "the missing processes"
    assert r["B"]["all27"]["label"] == "worse" and r["A_more_than_FR"]
    print("selftest ok")


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "analyse"
    {"noise": noise, "fetch": fetch, "analyse": analyse, "claims": lambda: analyse(draw=False), "selftest": selftest}[a]()
