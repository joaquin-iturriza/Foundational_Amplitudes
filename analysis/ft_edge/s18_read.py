"""ft_edge step 18 read (design analysis/ft_edge/step18_design.txt @8d9c03616), e+e- -> t t~ one loop (V/B), D_train
3162, seeds 42-44: the mean trained on its squared error (training.heterosc_mu_only=true, sigma without gradient until
the sigma stage) for the fitted-head fine-tune (LPmu), the parent's-head fine-tune (Cmu) and both from-scratch networks
(Smu, SPmu), beside step 17's LP, C, S, SP on the Gaussian NLL (the same launch path on CC; LP is this commit's
control, step18_design.txt).

  start   the design's k_r: the first read step at which an arm's training median |ln((V/B)_pred/(V/B)_true)| (all
          3162 training events, data/step18r_traj.json) exceeds its step-1 value x max(s_1, 2.38), s_1 the 3-seed
          max/min at step 1; per arm and step the seed geometric mean
  first   the first update of LPmu (data/h8_read_s18.json, step 1 -> 2): cos(d, -g_mse), g_mse . d, the training MSE
          (standardized) at step 1 and along theta_1 + a d, a = 0.5, 1, 2; medians over the seeds as h8_summary
  end     validation median at theta_8500 (trajectories) and the test median, MSE(ln V/B) and four regions at theta_sel
          (s8_dist.measures, the s18r reread); pairs classed by readout.pair_class on max(s, 2.38)
    python3 analysis/ft_edge/s18_read.py [--claims]   -> data/s18_read.json
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import readout as R  # noqa: E402
from s17_read import ARMS as A17  # noqa: E402

# step 17's names, colours and markers; the arm on the squared error dashed with open markers
LOSS = {"": "NLL", "mu": "MSE"}   # the caption defines both: the Gaussian NLL, the mean on its squared error
ARMS = {a + m: (f"{A17[a][0]}; {LOSS[m]}", A17[a][1], A17[a][2], "--" if m else "-")
        for a in ("S", "SP", "C", "LP") for m in ("", "mu")}
BAND = R.band(3162)
g = lambda x: float(np.exp(np.mean(np.log(x))))
r3 = lambda x: float("%.3g" % x)


def by_arm():
    t = json.load(open(os.path.join(HERE, "data", "step18r_traj.json")))
    by = {}
    for r in json.load(open(os.path.join(HERE, "data", "step18r_runs.json"))):
        by.setdefault(r["arm"], []).append(t[r["run_dir"]])
    assert set(by) == set(ARMS) and all(len(v) == 3 for v in by.values()), {a: len(v) for a, v in by.items()}
    return by


def at(runs, k, f):
    v = [f(next(s for s in x["steps"] if s["step"] == k)) for x in runs]
    assert all(y > 0 for y in v), (k, v)
    return g(v), max(v) / min(v)


def start(by):
    out = {}
    for a, runs in by.items():
        steps = sorted({s["step"] for s in runs[0]["steps"]} - {0})
        tr = {k: at(runs, k, lambda s: s["train"]["med_r"]) for k in steps}
        thr = tr[1][0] * max(tr[1][1], BAND)
        out[a] = {"train_1": r3(tr[1][0]), "s_1": r3(tr[1][1]), "threshold": r3(thr),
                  "k_r": next((k for k in steps if tr[k][0] > thr), None),
                  "train": {str(k): r3(tr[k][0]) for k in steps if k <= 885},
                  # the design's "train MSE reported beside it": the squared error of ln(V/B) on all training events
                  "train_mse": {str(k): r3(at(runs, k, lambda s: s["train"]["mse"])[0]) for k in steps if k <= 885}}
        k = out[a]["k_r"]
        out[a]["train_at_k_r"] = r3(tr[k][0]) if k else None
    return out


def first():
    rs = [r for r in json.load(open(os.path.join(HERE, "data", "h8_read_s18.json")))["runs"] if r["run_dir"][-2] == "1"]
    assert len(rs) == 3 and all(r["heterosc_mu_only"] for r in rs), [r["run_dir"] for r in rs]   # LPmu, trial 1151<seed>
    med = lambda f: r3(np.median([f(r) for r in rs]))
    u = lambda r: r["update"]["1"]["all"]
    line = lambda r, a: next(p["mse"] for p in u(r)["line"] if p["alpha"] == a)
    return {"to_step": rs[0]["update"]["1"]["to_step"],
            "cos_d_neg_gmse": med(lambda r: u(r)["cos_d_neg_gmse"]),
            "cos_d_neg_gmse_range": [r3(min(u(r)["cos_d_neg_gmse"] for r in rs)), r3(max(u(r)["cos_d_neg_gmse"] for r in rs))],
            "gmse_dot_d": med(lambda r: u(r)["gmse_dot_d"]),
            "mse_1": med(lambda r: next(s for s in r["steps"] if s["step"] == 1)["mse"]),
            "mse_line": {str(a): med(lambda r, a=a: line(r, a)) for a in (0.5, 1.0, 2.0)},
            "mse_2": med(lambda r: next(s for s in r["steps"] if s["step"] == 2)["mse"]),
            # step 19's per-group read: d_1 restricted to one group, L_MSE(theta_1 + a d_1,group) / L_MSE(theta_1)
            "line_groups": {gr: {str(a): med(lambda r, a=a, gr=gr: next(
                p["mse"] for p in r["update"]["1"][gr]["line"] if p["alpha"] == a) / next(
                s["mse"] for s in r["steps"] if s["step"] == 1)) for a in (0.5, 1.0, 2.0)}
                for gr in rs[0]["update"]["1"] if gr != "to_step"},
            "rises_at_half": all(line(r, 0.5) > next(s for s in r["steps"] if s["step"] == 1)["mse"] for r in rs),
            "ln_sigma": {str(k): med(lambda r, k=k: next(s for s in r["steps"] if s["step"] == k)["ln_sigma"])
                         for k in (1, 43, 92)}}


def line():
    """per arm the seed geometric mean of L_MSE(theta_1 + a d_1) / L_MSE(theta_1), a = 0.5, 1, 2 (fig. s18_start)"""
    from h8_summary import ARM, ARM18
    rs = json.load(open(os.path.join(HERE, "data", "h8_read.json")))["runs"] + \
        json.load(open(os.path.join(HERE, "data", "h8_read_s18.json")))["runs"]
    by = {}
    for r in rs:
        a = (ARM if "ftedge_s17_" in r["run_dir"] else ARM18)[r["run_dir"][-2]]
        if a in ARMS:
            m1 = next(s["mse"] for s in r["steps"] if s["step"] == 1)
            by.setdefault(a, []).append({str(q["alpha"]): q["mse"] / m1 for q in r["update"]["1"]["all"]["line"]})
    assert set(by) == set(ARMS) and all(len(v) == 3 for v in by.values())
    return {a: {al: r3(g([x[al] for x in v])) for al in v[0]} for a, v in by.items()}


def pair(A, B):
    q, s = A[0] / B[0], max(A[1], B[1])
    return {"ratio": r3(q), "s": r3(s), "class": R.pair_class(q, s)}


PAIRS = [("LPmu", "Smu"), ("LPmu", "LP"), ("Cmu", "C"), ("Smu", "S"), ("SPmu", "SP"), ("Cmu", "LPmu"),
         ("LPmu", "SPmu"), ("Cmu", "Smu"), ("Cmu", "SPmu"), ("LP", "S"), ("C", "S"), ("SPmu", "Smu"),
         ("LP", "Smu"), ("C", "Smu")]   # the measures caption: no fine-tune separated from Smu


def end(by):
    import s8_dist
    val = {a: at(runs, 8500, lambda s: s["val"]["med_r"]) for a, runs in by.items()}
    T = s8_dist.measures("s18r")
    test = {a: {m: (g(v), max(v) / min(v), len(v)) for m, v in d.items()} for a, d in T.items()}
    assert all(test[a]["all"][2] == 3 for a in ARMS), {a: test[a]["all"][2] for a in test}
    return {"val_8500": {a: {"g": r3(v[0]), "s": r3(v[1])} for a, v in val.items()},
            "test": {a: {m: {"g": r3(v[0]), "s": r3(v[1])} for m, v in d.items()} for a, d in test.items()},
            "pairs_val_8500": {f"{A}/{B}": pair(val[A], val[B]) for A, B in PAIRS},
            "pairs_test": {f"{A}/{B}": {m: pair(test[A][m], test[B][m]) for m in test[A]} for A, B in PAIRS}}


def main():
    by = by_arm()
    res = {"band": r3(BAND), "start": start(by), "first_update_LPmu": first(), "line": line(), **end(by)}
    json.dump(res, open(os.path.join(HERE, "data", "s18_read.json"), "w"), indent=1)
    print(json.dumps(res if "--claims" in sys.argv else {a: (v["k_r"], v["threshold"]) for a, v in res["start"].items()}))


if __name__ == "__main__":
    main()
