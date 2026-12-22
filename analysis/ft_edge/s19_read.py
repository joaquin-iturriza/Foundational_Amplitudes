"""ft_edge step 19 read (analysis/ft_edge/step19_design.txt, revision 2 and its review FIX 2026-12-22): the outcome per
fitted-head seed from h8_read.py --step1's H19 lines.

  exact    the replay of the step-1 gradient recovered from the checkpoints' moments against d_1, per optimizer kind
           (relative error; the read stops above h8_read.EXACT_TOL), and cos(g1, g_full), |g1 - g_full| / |g_full|
  r(x)     L_MSE(theta_1 + d) / L_MSE(theta_1) at alpha 1 for direction x; the rescaled reads (per kind to |d_1|) decide
  B        [min, max] of r over d_1 and the K mini-batch replays (rescaled)
  curv     per run and direction, the absolute training-MSE line L(theta_1 + a d) - L(theta_1) = a s |d| + a^2 c |d|^2 / 2
           fitted on a = 0.25, 0.5, 1, 2 (least squares): s the slope along the unit direction, c the curvature there
           (standardized MSE per squared parameter norm). u = neg_g_scaled is -g_full rescaled per optimizer kind to
           |d_1| there, so a direction other than -g (repo-review FIX 2026-12-22): curv_u, and step_over_opt_u = |d_1|
           over the best step -s/c along u, are of u, never of g; grad is the exact |g_full| of L_MSE at step 1 from the
           step-18 read (data/h8_read_s18.json grad.1.all.norm_mse; the squared-error arms only, LP's g is the NLL's);
           mse_1 the start's L_MSE; per arm [min, max] over the seeds (random directions: over all draws)
  outcome  per LPmu seed, the first that holds: (a) H7 noise: r(full) and r(full_both) below min(B) and below 1;
           (b) H6' direction: r(-g) below 1; (c) H6 size: otherwise; the seeds agree, else (d) mixed
    python3 analysis/ft_edge/s19_read.py [--log <job log> ...]   -> data/h19_read.json (from the logs), data/s19_read.json
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARM = {"1151": "LPmu", "1152": "Cmu", "1153": "Smu", "1130": "LP"}   # trial number without its seed digit
r3 = lambda x: float("%.3g" % x)


def ratio(rec, name, a=1.0):
    return next(p["mse"] for p in rec["dirs"][name]["line"] if p["alpha"] == a) / rec["mse_1"]


def one(rec):
    if "error" in rec:
        return {"error": rec["error"], **({"exact": rec["exact"]} if "exact" in rec else {})}
    minis = sorted(k for k in rec["dirs"] if k.startswith("mini") and k.endswith("_scaled"))
    B = [ratio(rec, k) for k in minis] + [ratio(rec, "d1")]
    r = {k: r3(ratio(rec, k)) for k in rec["dirs"] if k == "d1" or k.endswith("_scaled") or k in ("full", "full_both")}
    lo = min(B)
    if r["full_scaled"] < lo and r["full_both_scaled"] < lo and max(r["full_scaled"], r["full_both_scaled"]) < 1:
        oc = "a"
    elif r["neg_g_scaled"] < 1:
        oc = "b"
    else:
        oc = "c"
    return {"exact": {k: r3(v) for k, v in rec["exact"].items()}, "B": [r3(lo), r3(max(B))], "r": r,
            "rand_scaled": [r[k] for k in sorted(r) if k.startswith("rand")], "outcome": oc,
            "moved_at_lr0": rec.get("moved_at_lr0")}


def curv(rec, gnorm=None):
    """slope s and curvature c of the absolute MSE line along each direction's unit vector (see the docstring)"""
    out = {}
    for k, v in rec["dirs"].items():
        if k == "d1" or k == "neg_g_scaled" or k.startswith("rand"):
            n = float(np.hypot(v["norm_muon"], v["norm_adamw"]))
            a = np.array([p["alpha"] for p in v["line"]])
            (s1, s2), *_ = np.linalg.lstsq(np.c_[a, a ** 2], np.array([p["mse"] for p in v["line"]]) - rec["mse_1"], rcond=None)
            out[k] = {"norm": n, "slope": s1 / n, "curv": 2 * s2 / n ** 2}
    u = out["neg_g_scaled"]
    res = {"mse_1": rec["mse_1"], "curv_u": u["curv"], "curv_d1": out["d1"]["curv"],
           "curv_rand": [out[k]["curv"] for k in sorted(out) if k.startswith("rand")],
           "step_over_opt_u": out["d1"]["norm"] / (-u["slope"] / u["curv"])}
    if rec["heterosc_mu_only"] and gnorm is not None:   # g is the MSE's own gradient only then (LP's is the NLL's)
        res["grad"] = gnorm
    return res


def gnorms():
    """exact |g_full| of L_MSE at step 1 per run (the step-18 read of the same run dirs)"""
    p = os.path.join(HERE, "data", "h8_read_s18.json")
    return {os.path.basename(r["run_dir"].rstrip("/")): r["grad"]["1"]["all"]["norm_mse"] for r in json.load(open(p))["runs"]}


def curv_summary(runs):
    by, G = {}, gnorms()
    for rec in runs:
        if "error" not in rec:
            t = os.path.basename(rec["run_dir"].rstrip("/"))
            by.setdefault(ARM[t[6:10]], []).append(curv(rec, G.get(t)))
    rng = lambda v: [r3(min(v)), r3(max(v))]
    return {a: {"n": len(cs), **{k: rng([c[k] for c in cs]) for k in ("mse_1", "curv_u", "curv_d1", "step_over_opt_u")},
                "curv_rand": rng([x for c in cs for x in c["curv_rand"]]),
                **({"grad": rng([c["grad"] for c in cs])} if "grad" in cs[0] else {})}
            for a, cs in by.items()}


def outcome(out):
    """the LPmu outcome; "check failed" (no outcome) when any run of any arm failed the exact check or errored"""
    bad = {t: v.get("exact") for a in out.values() for t, v in a.items() if "error" in v}
    if bad:
        return {"check failed": bad}
    oc = {v["outcome"] for v in out.get("LPmu", {}).values()}
    return oc.pop() if len(oc) == 1 else "d"


def main():
    p = os.path.join(HERE, "data", "h19_read.json")
    if "--log" in sys.argv:
        runs = []
        for f in sys.argv[sys.argv.index("--log") + 1:]:
            runs += [json.loads(l.split("H19 ", 1)[1]) for l in open(f) if l.startswith("H19 ")]
        json.dump({"runs": runs}, open(p, "w"), indent=1)
    runs = json.load(open(p))["runs"]
    out = {}
    for rec in runs:
        t = os.path.basename(rec["run_dir"].rstrip("/"))   # trial_1151<seed digit>
        out.setdefault(ARM[t[6:10]], {})[t] = one(rec)
    res = {"per_run": out, "outcome_LPmu": outcome(out), "curv": curv_summary(runs)}
    json.dump(res, open(os.path.join(HERE, "data", "s19_read.json"), "w"), indent=1)
    print(json.dumps(res if "--claims" in sys.argv else {"outcome_LPmu": res["outcome_LPmu"],
                     "exact": {t: v.get("exact") for a in out.values() for t, v in a.items()}}))


if __name__ == "__main__":
    main()
