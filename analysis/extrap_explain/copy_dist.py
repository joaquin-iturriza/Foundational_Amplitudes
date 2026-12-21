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


def cells(rec):
    """{(energy, observable): {truth, pred, P: {candidate: hist}}} over the candidates passing s11c's Kish and window
    gates at that energy, cells with an empty bin in the truth or P left out"""
    import numpy as np
    import s11c
    out = {}
    for P, x in rec["P"].items():
        if "error" in x:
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
        cs = cells(rec)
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
            a, b = cells(sl[t]), cells(lab[t])
            P = res[t]["P"]
            for k, c in a.items():
                assert c["truth"] == b[k]["truth"] and np.allclose(c["P"][P], b[k]["P"][P], rtol=1e-9), (t, k)
        out["scratch"] = per_target({t: sl[t] for t in SCR_TARGETS}, SCR_STATES)
    json.dump(out, open(os.path.join(HERE, "data", "copy_dist.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["scratch_fetch", "read", "draw"])
    {"scratch_fetch": scratch_fetch, "read": read, "draw": lambda: draw()}[ap.parse_args().cmd]()
