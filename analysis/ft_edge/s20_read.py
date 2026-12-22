"""ft_edge step 20 Part A read (analysis/ft_edge/step20_design.txt, revision 2 and its review FIX 2026-12-22) from
h8_read.py --hess's H20 lines: per LPmu/Cmu seed pair (seed i with seed i) the outcome on the Gauss-Newton operator's
top eigenvalue, and the stiff directions' group shares apart.

  check    per LPmu run: v^T H v against the loss's central second difference along g and d_1, relative gap <= CHECK_TOL,
           else "check failed" (no outcome); converged: the true relative residuals |Gv - lambda v|/|lambda| of lambda_1..3 < RES_TOL (reported)
  ratio    lambda_1(G) LPmu_i / Cmu_i; threshold T = max(2.38, s_LPmu x s_Cmu), s the arm's max/min of lambda_1(G) over
           its seeds (2.38 borrowed from par:ladder_relmeasure; the predicted ~13x against a null ~1x separate at any T
           between ~2.4 and ~6)
  outcome  (a) every pair's ratio above T: the fitted head sets the body's curvature (through its norm); (b) every pair's
           ratio at or below T: the curvature is the parent body's; else "mixed"
  tv       total-variation distance of the top-5 span's group shares (each Ritz vector's per-group squared share weighted
           by lambda_j / sum lambda; groups embedding, blocks, head mean and sigma rows) between LPmu_i and Cmu_i, against
           the largest within-arm TV between seeds: "moved" when every pair is above it (the head's direction, not only
           its norm, moves the stiff directions), else "not moved"
  summary  per arm, the range over seeds (the numbers the text cites, --claims): lambda_1..5 of H and G, the top-5 span's
           group shares (as tv), the top-5 span's share of g and d_1, |cos(top-1, g)|, the Rayleigh quotients of g and
           d_1 under H, the head mean row's norm |w_mu| (data/h8_read_s18.json, the same run dirs), |g|, and the SGD step
           bound 0.5 / lambda_1(H) of step 20's Part B
    python3 analysis/ft_edge/s20_read.py [--log <job log> ...] [--claims]   -> data/h20_read.json, data/s20_read.json
"""
import itertools, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
CHECK_TOL = 0.10   # source: step 20 design revision 2 (the 10% stop)
RES_TOL = 1e-2     # source: step 20 design review 2026-12-22 (residual estimate threshold)
BAND = 2.38        # source: par:ladder_relmeasure (borrowed; see the docstring)
ARM = {"1151": "LPmu", "1152": "Cmu"}
r3 = lambda x: float("%.3g" % x)


def shares(op):
    lam = op["lambda"]; tot = sum(lam)
    keys = [k for k in op["groups"][0] if k not in ("muon", "adamw", "all")]
    return {k: sum(l / tot * gr[k] for l, gr in zip(lam, op["groups"])) for k in keys}


def tv(a, b):
    return 0.5 * sum(abs(a[k] - b.get(k, 0.0)) for k in a)


def check(rec):
    return all(abs(rec["rq"][k]["rq_H"] - rec["rq"][k]["second_diff"]) <= CHECK_TOL * abs(rec["rq"][k]["second_diff"])
               for k in ("g", "d1"))


def read(runs):
    by = {}
    for r in runs:
        t = os.path.basename(r["run_dir"].rstrip("/"))
        by.setdefault(ARM[t[6:10]], {})[int(t[-1])] = r
    bad = {f"{a}{i}": r.get("error", "check failed") for a, rs in by.items() for i, r in rs.items()
           if "error" in r or (a == "LPmu" and not check(r))}
    if bad:
        return {"check failed": bad}
    # the true residual |Gv - lambda v| / |lambda|: the Ritz estimate cannot see a finite-difference operator's noise (repo-review FIX 261c903f4)
    unconv = {f"{a}{i}": r["G"]["resid"][0] for a, rs in by.items() for i, r in rs.items() if r["G"]["resid"][0] >= RES_TOL}
    if unconv:   # an unconverged lambda_1(G) decides nothing (design re-review 2026-12-22)
        return {"unconverged": unconv}
    lp, cm = by["LPmu"], by["Cmu"]
    seeds = sorted(set(lp) & set(cm))
    sp = lambda rs: max(r["G"]["lambda"][0] for r in rs.values()) / min(r["G"]["lambda"][0] for r in rs.values())
    T = max(BAND, sp(lp) * sp(cm))
    ratio = {i: lp[i]["G"]["lambda"][0] / cm[i]["G"]["lambda"][0] for i in seeds}
    oc = "a" if all(v > T for v in ratio.values()) else "b" if all(v <= T for v in ratio.values()) else "mixed"
    sh = {a: {i: shares(r["G"]) for i, r in rs.items()} for a, rs in by.items()}
    within = max(tv(s[i], s[j]) for s in sh.values() for i, j in itertools.combinations(sorted(s), 2))
    pair_tv = {i: tv(sh["LPmu"][i], sh["Cmu"][i]) for i in seeds}
    conv = {f"{a}{i}": {o: all(x < RES_TOL for x in r[o]["resid"][:3]) for o in ("H", "G")} for a, rs in by.items() for i, r in rs.items()}
    return {"outcome": oc, "T": r3(T), "spread_G": {"LPmu": r3(sp(lp)), "Cmu": r3(sp(cm))}, "ratio_G": {i: r3(v) for i, v in ratio.items()},
            "ratio_H": {i: r3(lp[i]["H"]["lambda"][0] / cm[i]["H"]["lambda"][0]) for i in seeds},
            "tv_pair": {i: r3(v) for i, v in pair_tv.items()}, "tv_within": r3(within),
            "tv": "moved" if all(v > within for v in pair_tv.values()) else "not moved", "converged": conv}


def head_norms():
    p = os.path.join(HERE, "data", "h8_read_s18.json")
    return {os.path.basename(r["run_dir"].rstrip("/")): r["update"]["1"]["head_mu"]["norm_base"] for r in json.load(open(p))["runs"]}


def summary(runs):
    hn, by = head_norms(), {}
    for r in runs:
        t = os.path.basename(r["run_dir"].rstrip("/"))
        by.setdefault(ARM[t[6:10]], []).append((r, hn[t]))
    rng = lambda v: [r3(min(v)), r3(max(v))]
    out = {}
    for a, rs in by.items():
        sh = [shares(r["G"]) for r, _ in rs]
        o = {f"lam_{op}": [rng([r[op]["lambda"][j] for r, _ in rs]) for j in range(5)] for op in ("H", "G")}
        o.update({f"share_{v}": rng([r["G"]["top_share"][v] for r, _ in rs]) for v in ("g", "d1")})
        o.update({f"rq_{v}": rng([r["rq"][v]["rq_H"] for r, _ in rs]) for v in ("g", "d1")})
        o.update({"cos1_g": rng([abs(r["G"]["top1_cos"]["g"]) for r, _ in rs]),
                  "groups": {k: rng([x[k] for x in sh]) for k in sh[0]},
                  "w_mu": rng([w for _, w in rs]), "grad": rng([r["grad_norm"] for r, _ in rs]),
                  "check_gap": r3(max(abs(r["rq"][k]["rq_H"] - r["rq"][k]["second_diff"]) / abs(r["rq"][k]["second_diff"])
                                      for r, _ in rs for k in ("g", "d1"))),
                  "check_gap_g": r3(max(abs(r["rq"]["g"]["rq_H"] - r["rq"]["g"]["second_diff"]) / abs(r["rq"]["g"]["second_diff"]) for r, _ in rs)),
                  "eps_gap": r3(max(abs(r["rq"][k]["rq_H"] - r["rq"][k]["rq_H_eps2"]) / abs(r["rq"][k]["rq_H"]) for r, _ in rs for k in ("g", "d1"))),
                  "resid_13": r3(max(x for r, _ in rs for o in ("H", "G") for x in r[o]["resid"][:3])),
                  "resid_45": r3(max(x for r, _ in rs for o in ("H", "G") for x in r[o]["resid"][3:5])),
                  "sgd_lr": rng([0.5 / r["H"]["lambda"][0] for r, _ in rs]), "n": len(rs)})
        out[a] = o
    return out


def main():
    p = os.path.join(HERE, "data", "h20_read.json")
    if "--log" in sys.argv:
        runs = []
        for f in sys.argv[sys.argv.index("--log") + 1:]:
            if f.startswith("--"):
                break
            runs += [json.loads(l.split("H20 ", 1)[1]) for l in open(f) if l.startswith("H20 ")]
        json.dump({"runs": runs}, open(p, "w"), indent=1)
    runs = json.load(open(p))["runs"]
    res = read(runs)
    if "outcome" in res:
        res["summary"] = summary(runs)
    json.dump(res, open(os.path.join(HERE, "data", "s20_read.json"), "w"), indent=1)
    print(json.dumps(res if "--claims" in sys.argv else {k: v for k, v in res.items() if k != "summary"}))


if __name__ == "__main__":
    main()
