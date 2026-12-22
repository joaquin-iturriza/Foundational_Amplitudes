"""ft_edge step 21 read (step21_design.txt revision 2): S, SPatS, SP, LP, C at 34000 steps (T = 4 x 8500) against
their 8500-step runs (step 17's S, SP, LP, C; step 11's SP config = SPatS), one-loop e+e- -> t t~ (V/B), seeds 42-44.
  R1  per arm X(34000)/X(8500) of the test median |ln| at theta_sel (data/step21_read.json, step17r_read.json,
      step11_read.json per_run "all"; the squared error "mse" beside it), geometric means over seeds; its band
      exp(2 sigma), sigma^2 = var_ln(34k)/n + var_ln(8.5k)/n (per-seed ln, ddof 1), the design's estimate replaced
  R2  q2 = [X(34k)/S(34k)] / [X(8.5k)/S(8.5k)] for X = SPatS, SP; band exp(2 sigma), sigma^2 the four arms' var_ln / n
      summed; outcome per the design's labels (pace, floor, converged, unresolved at these seeds (the design: "at 3 seeds"), HP confound)
  R3  each fine-tune over SPatS, SP and S at both horizons, readout.pair_class (max(s, 2.38))
  R4  val median and val/train at matched k/T (trajectory reads of both horizons)
  R5  per-group distance from theta_0 (dist_rel), update size (step_rel), optimizer norm, and the output-to-feature gap
      val/refit at matched k/T; k_close = the first checkpoint from which val/refit stays <= 1; its ratio 34k/8.5k
      (4: the schedule sets when, 1: a number of steps; both at the last checkpoint: not resolved by the grid)
    python3 analysis/ft_edge/s21_read.py [--claims]   -> data/s21_read.json
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import readout as R  # noqa: E402

ARMS = ("S", "SPatS", "SP", "LP", "C")
KEYS = ("all", "mse", "val_T")   # test median and MSE(ln) at theta_sel; val median at the final step
FT = ("LP", "C")
ONE_X = {"S": ("17r", "S"), "SP": ("17r", "SP"), "LP": ("17r", "LP"), "C": ("17r", "C"), "SPatS": ("11", "SP")}
KT = (0.0047, 0.0104, 0.0490, 0.104, 0.221, 0.686, 1.0)   # k/T of step 17's checkpoints 40/8500 ... 8500 (x4: 160 ... 34000)
BAND = R.band(3162)
g = lambda v: float(np.exp(np.mean(np.log(v))))
r3 = lambda x: float("%.3g" % x)
vln = lambda v: float(np.var(np.log(v), ddof=1))
se2 = lambda v: vln(v) / len(v)   # the squared standard error of a seed mean of ln


def per_run(st, arm, key):
    """{seed: value} at theta_sel from step<st>_read.json; key "val_T": the val median at the last step T (the final
    weights, a fixed-step trajectory read), for the runs whose theta_sel is not their last step (best_vs_final)"""
    if key == "val_T":
        return {sd: rows[max(rows)]["val"]["med_r"] for sd, rows in traj(st, arm).items()}
    pr = json.load(open(os.path.join(HERE, "data", f"step{st}_read.json")))["ee_ttbar_nlo"]["arms"]["per_run"]
    out = {int(k.split("|s")[-1]): v[key] for k, v in pr.items() if k.split("|")[3].rsplit("_t", 1)[0] == arm}
    assert len(out) >= 3, (st, arm, out)   # S, SPatS at 34000: seeds 42-47 once the second batch is read
    return out


def traj(st, arm):
    """the three seeds' trajectories {seed: {step: row}}"""
    t = json.load(open(os.path.join(HERE, "data", f"step{st}_traj.json")))
    out = {r["seed"]: {s["step"]: s for s in t[r["run_dir"]]["steps"]}
           for r in json.load(open(os.path.join(HERE, "data", f"step{st}_runs.json")))
           if r["arm"] == arm and r.get("rid") and r["target"] == "ee_ttbar_nlo" and r["run_dir"] in t}   # a run not yet read waits
    assert len(out) >= 3, (st, arm, len(out))
    return out


def at_kt(steps, kt, T):
    """the checkpoint nearest k = kt T (log distance)"""
    k = min((s for s in steps if s > 0), key=lambda s: abs(np.log(s / (kt * T))))
    return steps[k], k


def k_close(steps):
    ks = sorted(s for s in steps if s > 0)
    gap = [steps[k]["val"]["med_r"] / steps[k]["refit_val"]["med_r"] for k in ks]
    for i, k in enumerate(ks):
        if all(x <= 1 for x in gap[i:]):
            return k
    return None


def main():
    out = {"band": r3(BAND), "R1": {}, "R2": {}, "R3": {}, "R4": {}, "R5": {}, "blown": {}}
    te = {}
    for a in ARMS:
        for key in KEYS:
            v34, v8 = per_run("21", a, key), per_run(*ONE_X[a], key)
            te[(a, key, 34)], te[(a, key, 8)] = list(v34.values()), list(v8.values())
        for key in KEYS:
            x34, x8 = te[(a, key, 34)], te[(a, key, 8)]
            q, sig = g(x34) / g(x8), np.sqrt(se2(x34) + se2(x8))
            b = float(np.exp(2 * sig))
            out["R1"].setdefault(a, {})[key] = {"34k": r3(g(x34)), "8.5k": r3(g(x8)), "ratio": r3(q), "band": r3(b),
                                                "class": "falls" if q < 1 / b else "rises" if q > b else "within",
                                                "seeds_34k": [r3(x) for x in x34], "seeds_8.5k": [r3(x) for x in x8]}
    moved = lambda a, key: out["R1"][a][key]["class"] != "within"
    labels = {}
    for x in ("SPatS", "SP"):
        for key in KEYS:
            xs = [te[(x, key, 34)], te[("S", key, 34)], te[(x, key, 8)], te[("S", key, 8)]]
            q2 = (g(xs[0]) / g(xs[1])) / (g(xs[2]) / g(xs[3]))
            b = float(np.exp(2 * np.sqrt(sum(se2(v) for v in xs))))
            if q2 < 1 / b:
                lab = "pace"
            elif q2 <= b:
                # order (step21_design.txt note 2026-12-22): converged, then unresolved (leans to pace), then floor
                lab = ("converged" if not any(moved(y, key) for y in ("S", "SP", "SPatS")) else "unresolved at these seeds" if q2 < 1 / 1.5
                       else "floor" if out["R1"]["S"][key]["class"] == "falls" else "unresolved at these seeds")
            else:
                lab = "cost grows"
            out["R2"].setdefault(x, {})[key] = {"ratio_34k": r3(g(xs[0]) / g(xs[1])), "ratio_8.5k": r3(g(xs[2]) / g(xs[3])),
                                                "q2": r3(q2), "band": r3(b), "label": lab}
    for key in KEYS:   # the design's outcome on "all"; the same rule on the other measures beside it
        L = {x: out["R2"][x][key]["label"] for x in ("SPatS", "SP")}
        out["R2"].setdefault("outcome", {})[key] = (
            L["SP"] if L["SP"] == L["SPatS"] else "HP confound" if {L["SP"], L["SPatS"]} & {"pace", "floor"}
            else f"SPatS {L['SPatS']}, SP {L['SP']}")
    # design review of step 22 (2026-12-22): do the two pairs' shrinks differ? q2(SPatS)/q2(SP), S cancels; band from
    # the four terms. SPatS/S with step 11's S as its 1x S (the same launch path as SPatS's 1x seeds). The horizon at
    # which the cost reaches 1, cost(T) = cost(34k) (T/34000)^-beta, beta = -ln q2 / ln 4, as a multiple of 34000, at the
    # point estimate and at q2's lower two-sigma end q2/band (none when q2 >= 1)
    for key in ("all", "val_T"):
        xs = [te[("SPatS", key, 34)], te[("SPatS", key, 8)], te[("SP", key, 34)], te[("SP", key, 8)]]
        q = (g(xs[0]) / g(xs[1])) / (g(xs[2]) / g(xs[3]))
        out["R2"].setdefault("pairs", {})[key] = {"q2_SPatS_over_q2_SP": r3(q),
                                                 "band": r3(float(np.exp(2 * np.sqrt(sum(se2(v) for v in xs)))))}
        s11 = list(per_run("11", "S", key).values()) if key != "val_T" else [r[max(r)]["val"]["med_r"] for r in traj("11", "S").values()]
        c8 = g(te[("SPatS", key, 8)]) / g(s11)
        c34 = out["R2"]["SPatS"][key]["ratio_34k"]
        q = c34 / c8
        b = float(np.exp(2 * np.sqrt(sum(se2(v) for v in (te[("SPatS", key, 34)], te[("S", key, 34)], te[("SPatS", key, 8)], s11)))))
        out["R2"].setdefault("SPatS_s11S", {})[key] = {"ratio_8.5k": r3(c8), "q2": r3(q), "band": r3(b)}
        for x in ("SPatS", "SP"):
            r = out["R2"][x][key]
            reach = lambda qq: None if qq >= 1 else r3(r["ratio_34k"] ** (np.log(4) / -np.log(qq)))
            r["reach_S_x34k"] = {"point": reach(r["q2"]), "two_sigma": reach(r["q2"] / r["band"])}
    spr = lambda v: max(v) / min(v)
    for f in FT:
        for ref in ("SPatS", "SP", "S"):
            for h in (34, 8):
                for key in KEYS:
                    A, B = te[(f, key, h)], te[(ref, key, h)]
                    q, s = g(A) / g(B), max(spr(A), spr(B))
                    out["R3"].setdefault(f"{f}/{ref}", {}).setdefault(f"{h}k" if h == 34 else "8.5k", {})[key] = {
                        "ratio": r3(q), "s": r3(s), "class": R.pair_class(q, s)}
        # (c): a fine-tune over SPatS falls beyond noise with compute: its ratio of ratios against both horizons' spreads
        A34, B34, A8, B8 = te[(f, "all", 34)], te[("SPatS", "all", 34)], te[(f, "all", 8)], te[("SPatS", "all", 8)]
        q = (g(A34) / g(B34)) / (g(A8) / g(B8))
        b = float(np.exp(2 * np.sqrt(sum(se2(v) for v in (A34, B34, A8, B8)))))
        out["R3"][f"{f}/SPatS"]["change"] = {"q": r3(q), "band": r3(b), "pulls_ahead": bool(q < 1 / b)}
    for a in ARMS:
        t34, t8 = traj("21", a), traj(*ONE_X[a])
        rows = {}
        for kt in KT:
            for h, tt, T in ((34, t34, 34000), (8, t8, 8500)):
                picks = [at_kt(s, kt, T) for s in tt.values()]
                rows.setdefault(str(kt), {})["34k" if h == 34 else "8.5k"] = {
                    "k": picks[0][1], "val": r3(g([p["val"]["med_r"] for p, _ in picks])),
                    "val_over_train": r3(max(p["val"]["med_r"] / p["train"]["med_r"] for p, _ in picks)),
                    "gap": r3(g([p["val"]["med_r"] / p["refit_val"]["med_r"] for p, _ in picks])),
                    "dist_rel": {k: r3(g([p["dist_rel"][k] for p, _ in picks])) for k in picks[0][0]["dist_rel"]},
                    "step_rel_median": r3(g([np.median(list(p["step_rel"].values())) for p, _ in picks])),
                    "optimizer_norm": picks[0][0].get("optimizer_norm") and r3(g([_onorm(p) for p, _ in picks]))}
        out["R4"][a] = {kt: {h: {k: v[k] for k in ("k", "val", "val_over_train")} for h, v in d.items()} for kt, d in rows.items()}
        kc34 = [k_close(s) for s in t34.values()]
        kc8 = [k_close(s) for s in t8.values()]
        both = all(kc34) and all(kc8)
        rr = float(np.median(kc34) / np.median(kc8)) if both else None
        out["R5"][a] = {"by_kt": {kt: {h: {k: v[k] for k in ("k", "gap", "dist_rel", "step_rel_median", "optimizer_norm")}
                                       for h, v in d.items()} for kt, d in rows.items()},
                        "k_close_34k": kc34, "k_close_8.5k": kc8, "k_close_ratio": rr and r3(rr),
                        # both at the last checkpoint: closed inside the last interval (k/T 0.686 -> 1) at both horizons,
                        # which the checkpoint grid does not resolve
                        "reading": None if rr is None else "last interval at both horizons (unresolved by the grid)"
                        if set(kc34) == {34000} and set(kc8) == {8500} else "schedule (same k/T)" if rr > 2 else "pace (same k)"}
    # a run that blew up: the log's 'Training diverged ... at step N' as step2_read.blowups reads it (its step2_read
    # "blown", by run id: the step), for the 34000-step runs and their 1x points (step 11's F seed 42 is no arm here)
    ids = {r["rid"]: (r["arm"], r["seed"]) for st in ("21", "17r", "11")
           for r in json.load(open(os.path.join(HERE, "data", f"step{st}_runs.json"))) if r.get("rid")}
    for st in ("21", "17r", "11"):
        for rid, k in json.load(open(os.path.join(HERE, "data", f"step{st}_read.json"))).get("blown", {}).items():
            if ids[rid][0] in ARMS and (st != "11" or ids[rid][0] == "SP"):
                out["blown"][f"{ids[rid][0]} s{ids[rid][1]} ({rid})"] = k
    # the runs whose theta_sel reads above the final weights (best_vs_final.py 21: val median at theta_sel over the
    # final's); 1.05: above the 0.3-0.8% that two forward passes of the same weights differ by (step 17's sigma_mu_check)
    bvf = json.load(open(os.path.join(HERE, "data", "best_vs_final.json")))["21"]
    out["early_sel"] = {r["run"].rsplit("_", 1)[-1]: r3(r["best_over_final"]) for r in bvf if r["best_over_final"] > 1.05}
    json.dump(out, open(os.path.join(HERE, "data", "s21_read.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("R1", "R2", "blown")}, indent=0)[:6000])
    print(json.dumps(out["R3"])[:3000])
    print(json.dumps({a: {k: v[k] for k in ("k_close_34k", "k_close_8.5k", "k_close_ratio", "reading")} for a, v in out["R5"].items()}))


def _onorm(p):
    o = p["optimizer_norm"]
    return o if isinstance(o, (int, float)) else float(np.sqrt(sum(x ** 2 for x in o.values() if isinstance(x, (int, float)))))


if __name__ == "__main__":
    main()
    if "--claims" in sys.argv:   # the last {...} line, read by tools/verify_claims.py
        print(json.dumps(json.load(open(os.path.join(HERE, "data", "s21_read.json")))))
