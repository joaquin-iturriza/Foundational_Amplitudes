"""ft_edge step 19 read (analysis/ft_edge/step19_design.txt, revision 2 and its review FIX 2026-12-22): the outcome per
fitted-head seed from h8_read.py --step1's H19 lines.

  exact    the replay of the step-1 gradient recovered from the checkpoints' moments against d_1, per optimizer kind
           (relative error; the read stops above h8_read.EXACT_TOL), and cos(g1, g_full), |g1 - g_full| / |g_full|
  r(x)     L_MSE(theta_1 + d) / L_MSE(theta_1) at alpha 1 for direction x; the rescaled reads (per kind to |d_1|) decide
  B        [min, max] of r over d_1 and the K mini-batch replays (rescaled)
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
    res = {"per_run": out, "outcome_LPmu": outcome(out)}
    json.dump(res, open(os.path.join(HERE, "data", "s19_read.json"), "w"), indent=1)
    print(json.dumps(res if "--claims" in sys.argv else {"outcome_LPmu": res["outcome_LPmu"],
                     "exact": {t: v.get("exact") for a in out.values() for t, v in a.items()}}))


if __name__ == "__main__":
    main()
