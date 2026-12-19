#!/usr/bin/env python3
"""extrap_explain step 11 part A read (design analysis/extrap_explain/step11_copy_design.txt @22ff8d676, reviewed
2026-12-18): does a fine-tune copy its closest trained process? The copy fraction per target and arm,
    c = (D2(pred, true) + D2(true, P) - D2(pred, P)) / (2 D2(true, P)),
the projection of the prediction's profile error (q - t) onto the direction from the truth to the candidate P (P - t),
D2 being one quadratic form on the R1 bins the truth and the prediction share (same events): c = 0, the error is
orthogonal to P; c = 1, the prediction sits where P's shape is along that direction. P = P_true (the truth's closest
trained process) and P = the pretraining's zero-shot P_pred. Replicate: the same on R2 against each candidate's other
half. c is undefined when D2(true, P) <= noise + resolution (P as near the truth as its own other half): counted apart.

    fetch   (local; a CC CPU job, call again) the five $SCRATCH/mimic_measure_rw_s4b_<p0..p3|scr>_v2.json, each probe's
            candidate lists kept only at the candidates any arm or the truth names -> data/s4b_copy_v2.json
    read    -> data/s4b_copy_read.json, figs/s4b_copy_c (c against D per family, all six pretrainings, and c against
            m for the five drawn targets with the from-scratch arms)
    selftest
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

DATA = os.path.join(HERE, "data", "s4b_copy_v2.json")
OUT = os.path.join(HERE, "data", "s4b_copy_read.json")
PARTS = ("p0", "p1", "p2", "p3", "scr")
DS = ("zs", "d10", "d100", "d1000")
NBOOT, SEED = 2000, 0

FETCH_SRC = r"""
import json, os, sys
from analysis.extrap_explain.mimic_measure import null_copy
parts = sys.argv[1:]
ds = {p: json.load(open(os.path.join(os.environ["SCRATCH"], f"mimic_measure_rw_s4b_{p}_v2.json"))) for p in parts}
keep = {}
for d in ds.values():   # every candidate any arm or the truth names, per probe, over all parts
    for pr, v in d["probes"].items():
        if "error" not in v:
            keep.setdefault(pr, set()).update([v["P_true"]] + [v[a]["P_pred"] for a in d["reads"] if a in v])
out = {}
for p, d in ds.items():
    names = d["candidate_names"]["all"]
    for pr, v in d["probes"].items():
        if "error" in v:
            continue
        idx = sorted(names.index(n) for n in keep[pr])
        v["kept"] = [names[i] for i in idx]
        v["null_copy"] = null_copy(v["noise"], v["true_replicate"], v["resolution"])   # needs every candidate
        for k in ("true", "true_replicate"):
            v[k] = [v[k][i] for i in idx]
        for a in d["reads"]:
            if a in v:
                for k in ("cand", "cand_rep"):
                    v[a][k] = [v[a][k][i] for i in idx]
        v.pop("per_obs", None)
    d.pop("candidate_class", None)
    d["candidate_names"] = {"n_all": len(names)}
    out[p] = d
print("S4BCOPY " + json.dumps(out))
"""


def fetch():
    from analysis.common.readers import site_python
    os.environ.setdefault("SITE_PYTHON_ITEM", "extrap_explain")
    d = site_python(FETCH_SRC, list(PARTS), "S4BCOPY", job_timeout=600)
    json.dump(d, open(DATA, "w"))
    print({p: len(v["probes"]) for p, v in d.items()}, "->", DATA)


def cfrac(d_pt, d_tp, d_pp):
    """the copy fraction from the three D2s (pred-truth, truth-P, pred-P)"""
    return (d_pt + d_tp - d_pp) / (2 * d_tp)


def copy_rows(v, arm, P):
    """c on R1 and on R2 for probe record v, arm, candidate P; None when undefined (P within the truth's noise, or a
    D2 not finite)"""
    i = v["kept"].index(P)
    a = v[arm]
    tp, tp2 = v["true"][i], v["true_replicate"][i]
    vals = [a["D_pred_truth"], tp, a["cand"][i], a["D_pred_truth_R2"], tp2, a["cand_rep"][i]]
    defined = all(np.isfinite(vals)) and tp > v["noise"] + v["resolution"]
    return {"c": cfrac(*vals[:3]) if defined else None, "c_R2": cfrac(*vals[3:]) if defined else None,
            "D_true_P": tp, "floor": v["noise"] + v["resolution"]}


def boot_median(x, rng):
    x = np.asarray(x, float)
    if not len(x):
        return None
    b = np.median(x[rng.integers(0, len(x), (NBOOT, len(x)))], 1)
    return [float(np.median(x)), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def read():
    import storyline4b as S
    from mimic_measure import outcome
    d = json.load(open(DATA))
    probes = {}
    for p in PARTS:
        for pr, v in d[p]["probes"].items():
            if "error" in v:
                probes.setdefault(pr, {})["error_" + p] = v["error"]
                continue
            rec = probes.setdefault(pr, {})
            if "P_true" in rec:   # the scratch part re-reads the five drawn targets: same split, same truth
                assert rec["P_true"] == v["P_true"] and np.isclose(rec["noise"], v["noise"]), pr
            for k in ("P_true", "noise", "resolution", "D_true_Ptrue", "P_true_replicate", "null_copy"):
                rec[k] = v[k]
            rec.setdefault("v", {}).update({a: v for a in d[p]["reads"] if a in v})
    m = {}
    for s in ("ccin2p3", "jeanzay"):
        for k, x in json.load(open(os.path.join(HERE, "data", f"s4bft_m_{s}.json"))).items():
            if "m" in x:
                arm, t, D = __import__("s4b_copy").parse(k)
                m[(arm, t, D)] = x["m"]
    rows, errors = [], {pr: {k: x for k, x in r.items() if k.startswith("error")} for pr, r in probes.items()
                        if any(k.startswith("error") for k in r)}
    for pr, r in sorted(probes.items()):
        if "v" not in r:
            continue
        for full, v in r["v"].items():
            arm, D = full.rsplit("_", 1)
            zs = "qn_zs" if arm == "scr_qn" else "pid_zs" if arm == "scr_pid" else arm + "_zs"
            Pz = r["v"][zs][zs]["P_pred"] if zs in r["v"] else None
            row = {"target": pr, "family": S.family(pr), "arm": arm, "D": D, "m": m.get((arm, pr, D)),
                   "P_true": r["P_true"], "P_pred": v[full]["P_pred"], "P_zs": Pz,
                   "outcome": outcome(v, full), "true": copy_rows(v, full, r["P_true"])}
            if Pz is not None:
                row["zs_pred"] = copy_rows(v, full, Pz)
            rows.append(row)
    rng = np.random.default_rng(SEED)
    summ = {}
    for fam in ("tth", "multih"):
        for arm in S.ARMS6 + ("scr_qn", "scr_pid"):
            for D in DS:
                sel = [x for x in rows if x["family"] == fam and x["arm"] == arm and x["D"] == D]
                if not sel:
                    continue
                o = {"n": len(sel)}
                for P in ("true", "zs_pred"):
                    c = [x[P]["c"] for x in sel if P in x and x[P]["c"] is not None]
                    o[P] = {"median": boot_median(c, rng), "n_defined": len(c),
                            "n_undefined": sum(P in x and x[P]["c"] is None for x in sel)}
                o["outcomes"] = {k: sum(x["outcome"] == k for x in sel) for k in ("truth", "undecided", "pretraining")}
                o["P_pred_is_P_true"] = sum(x["P_pred"] == x["P_true"] for x in sel)
                summ[f"{fam}/{arm}/{D}"] = o
    nulls = {pr: r["null_copy"] for pr, r in probes.items() if "v" in r}
    out = {"src": "data/s4b_copy_v2.json (mimic_measure compute @f244f94f4, FA-ccin2p3-6da1beaa fe14a93e 7eadba5f "
                  "b49032b9 ca47a1fd)", "n_targets": sum("v" in r for r in probes.values()), "errors": errors,
           "null_copy": nulls, "summary": summ, "rows": rows}
    json.dump(out, open(OUT, "w"), indent=1)
    for k, o in summ.items():
        t = o["true"]["median"]
        print(f"{k:28s} n {o['n']:2d}  c(P_true) {('%.3f [%.3f, %.3f]' % tuple(t)) if t else '-':24s} "
              f"undef {o['true']['n_undefined']:2d}  outcomes {o['outcomes']}")
    print("->", OUT)


def selftest():
    from mimic_measure import Profile, D2
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 1, (4000, 3))
    E = [np.linspace(0.1, 0.9, 9)] * 3
    t = np.sin(3 * x[:, 0]) + x[:, 1]
    P = Profile(x, t + 0.5 * x[:, 2] ** 2, E)
    w = Profile(x, np.zeros(len(x)), E).n.astype(float)
    for k in (0.0, 0.3, 1.0):   # a prediction moved a share k of the way to P plus an orthogonal-ish error
        q = t + k * 0.5 * x[:, 2] ** 2 + 0.05 * np.cos(7 * x[:, 0])
        T, Q = Profile(x, t, E), Profile(x, q, E)
        c = cfrac(D2(Profile(x, q - t, E), None, w), D2(T, P, w), D2(Q, P, w))
        # the direct projection: <q - t, P - t> / |P - t|^2 in D2's weighted, level-removed form, per observable
        num = den = 0.0
        for j in range(3):
            ww = w[j] / w[j].sum()
            a, b = Q.m[j] - T.m[j], P.m[j] - T.m[j]
            a, b = a - (ww * a).sum(), b - (ww * b).sum()
            num, den = num + (ww * a * b).sum(), den + (ww * b * b).sum()
        assert np.isclose(c, num / den), (k, c, num / den)
    assert abs(c - 1) < 0.1
    v = {"kept": ["A", "B"], "true": [1.0, 0.01], "true_replicate": [1.1, 0.02], "noise": 0.02, "resolution": 0.01,
         "x": {"cand": [0.5, 1.0], "cand_rep": [0.6, 1.0], "D_pred_truth": 0.5, "D_pred_truth_R2": 0.6}}
    assert np.isclose(copy_rows(v, "x", "A")["c"], 0.5) and copy_rows(v, "x", "B")["c"] is None
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "read", "selftest"])
    {"fetch": fetch, "read": read, "selftest": selftest}[ap.parse_args().cmd]()
