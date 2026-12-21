"""ft_edge step 16 read (design analysis/ft_edge/step16_design.txt @8d93e6437): the head and body arms C (FatS's control,
CC, today's commit), LP (mu head fitted on the frozen parent), HR (head zeroed), SR (sigma row zeroed), FZ (blocks 0-7
frozen) beside step 11's FatS and S and step 13r's SP, on e+e- -> t t~ one loop (V/B), D_train 3162.

From data/step16r_traj.json (trajectory.py, 24 log-spaced checkpoints) and data/best_vs_final.json ('16r'): per arm and
read k in (885, 1882, 5830, 8500) the geometric mean over seeds and the seed spread (max/min) of the val median, of the
ridge refit on the frozen features and of their ratio, the gap = val / refit; each arm against C, SP and S classed by
readout.pair_class (t = max(s, band 2.38)); the design's pre-stated outcomes read off those classes.
Figures: ft_edge_s16_traj (val, refit, gap, distance from the start; seed geometric mean with min-max bars, D254) and
ft_edge_s16_arms (val median at the selected checkpoint theta_sel and at the final weights theta_8500).
    python3 analysis/ft_edge/s16_read.py [--claims]   -> data/s16_read.json, data/s16_{traj,arms}_spec.json, figs
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import readout as R  # noqa: E402

FT = "fine-tuned, batch 385, lr 0.0018"
# arm: (legend, colour, marker); from scratch first, then the control and the four arms
ARMS = {"S": (r"from scratch, target's own $\mu$, $\sigma$", "blue", "o"),
        "SP": (r"from scratch, parent's $\mu$, $\sigma$", "vermillion", "s"),
        "FatS": ("fine-tuned, batch 385, lr 0.0018, earlier runs", "green", "D"),   # named as in s15r's figures
        "C": ("fine-tuned, batch 385, lr 0.0018, rerun", "grey", "P"),
        "LP": ("rerun, head fitted on frozen parent", "sky", "v"),
        "HR": ("rerun, head zeroed", "orange", "^"),
        "SR": (r"rerun, head's $\sigma$ output zeroed", "#882255", "<"),   # wine: purple is s15r's batch-285 fine-tune
        "FZ": ("rerun, blocks 0-7 frozen", "yellow", ">")}
READS = (885, 1882, 5830, 8500)
# arms whose models/ best checkpoint is not their trained network: LP's sigma stage re-ran fine_tune.linear_probe on the
# trained trunk and replaced the mu row by the ridge read-out (FA-ccin2p3-6ed409e2 log l.614; fixed at 3753205c0), and
# promote_final_model put that model in models/; so its theta_sel reads (best_vs_final's alpha-1 point, the test
# predictions) are dropped. Its step checkpoints (the trajectory, theta_8500) are its training's and stand.
SEL_INVALID = ("LP",)
g = lambda x: float(np.exp(np.mean(np.log(x))))
r3 = lambda x: float("%.3g" % x)
Q = {"val": lambda s: s["val"]["med_r"], "refit": lambda s: s["refit_val"]["med_r"],
     "gap": lambda s: s["val"]["med_r"] / s["refit_val"]["med_r"],
     "dist": lambda s: float(np.sqrt(sum(v ** 2 for v in s["dist_rel"].values() if v)))}   # None: a group without a start norm
MED = r"$\mathrm{med}_{\rm val}\,|\ln((V/B)_{\rm pred}/(V/B)_{\rm true})|$"
YL = {"val": MED, "refit": r"$\mathrm{med}_{\rm val}\,|\ln((V/B)_{\rm ridge}/(V/B)_{\rm true})|$",
      "gap": r"$\mathrm{med}_{\rm val}|r|\,/\,\mathrm{med}_{\rm val}|r_{\rm ridge}|$",   # r = ln((V/B)_pred/(V/B)_true), in the caption
      "dist": r"$\left(\sum_g \|\theta_{k,g}-\theta_{0,g}\|^2/\|\theta_{0,g}\|^2\right)^{1/2}$"}


def runs_by_arm():
    d = json.load(open(os.path.join(HERE, "data", "step16r_traj.json")))
    by = {}
    for r in json.load(open(os.path.join(HERE, "data", "step16r_runs.json"))):
        by.setdefault(r["arm"], []).append((r["seed"], d.get(r["run_dir"], {"missing": "not in step16r_traj.json"})))
    return by


APART = []   # (arm, quantity, step, seed values left out of a geometric mean: zero, NaN or no start norm)


def series(by):   # dup-ok: s15_traj.series finds runs by run-dir prefix and keeps no seed count; this takes step16r_runs.json's arms
    """{arm: {q: [(step, gmean, min, max, n)]}} over the seeds present at each step (step 0 left out of the log x)"""
    out = {}
    for a, rs in by.items():
        runs = [x for _, x in rs if x.get("steps")]
        steps = sorted({s["step"] for x in runs for s in x["steps"] if s["step"] > 0})
        for q, f in Q.items():
            rows = []
            for k in steps:
                v = [f(s) for x in runs for s in x["steps"] if s["step"] == k]
                if any(not y > 0 for y in v):
                    APART.append({"arm": a, "q": q, "step": k, "values": [y if y == y else "nan" for y in v if not y > 0]})
                v = [y for y in v if y > 0]
                if v:
                    rows.append((k, g(v), min(v), max(v), len(v)))
            out.setdefault(a, {})[q] = rows
    return out


def read(s, bvf):
    """per arm and read: gmean and spread of val, refit, gap; each arm against C, SP, S (and C against FatS) classed"""
    at = {a: {q: {k: (m, hi / lo, n) for k, m, lo, hi, n in s[a][q]} for q in ("val", "refit", "gap")} for a in s}
    out = {"arms": {a: {f"{q}_{k}": r3(at[a][q][k][0]) for q in at[a] for k in READS if k in at[a][q]} |
                    {f"{q}_{k}_spread": r3(at[a][q][k][1]) for q in at[a] for k in READS if k in at[a][q]} |
                    {"n_8500": at[a]["val"].get(8500, (0, 0, 0))[2]} for a in at}, "pairs": {}}
    pairs = [("C", "FatS")] + [(a, b) for a in ("LP", "HR", "SR", "FZ") for b in ("C", "SP", "S")] + [("C", "SP"), ("C", "S")]
    for A, B in pairs:
        row = {}
        for q in ("val", "refit", "gap"):
            for k in READS:
                if k in at[A][q] and k in at[B][q]:
                    ratio, sp = at[A][q][k][0] / at[B][q][k][0], max(at[A][q][k][1], at[B][q][k][1])
                    row[f"{q}_{k}"] = {"ratio": r3(ratio), "s": r3(sp), "class": R.pair_class(ratio, sp)}
        out["pairs"][f"{A}/{B}"] = row
    # the selected checkpoint against the final weights, val median (best_vs_final.json '16r')
    rd = {r["run_dir"]: r["arm"] for r in json.load(open(os.path.join(HERE, "data", "step16r_runs.json")))}
    sel = {}
    for x in bvf:
        if x["best_over_final"] is not None and x["last_step"] == 8500:
            sel.setdefault(rd[x["run"]], []).append((None if rd[x["run"]] in SEL_INVALID else x["best_val_med"],
                                                     x["final_val_med"]))
    og = lambda v: r3(g(v)) if None not in v else None
    osp = lambda v: r3(max(v) / min(v)) if None not in v else None
    out["selection"] = {a: {"sel": og([b for b, _ in v]), "final": og([f for _, f in v]),
                            "sel_spread": osp([b for b, _ in v]), "final_spread": osp([f for _, f in v]), "n": len(v),
                            "sel_over_final_seeds": [r3(b / f) if b else None for b, f in v]} for a, v in sel.items()}
    for A, B in pairs:
        if A in sel and B in sel:
            o = {}
            for w in ("sel", "final"):
                if out["selection"][A][w] is None or out["selection"][B][w] is None:
                    continue
                q = out["selection"][A][w] / out["selection"][B][w]
                sp = max(out["selection"][A][w + "_spread"], out["selection"][B][w + "_spread"])
                o[w] = {"ratio": r3(q), "s": r3(sp), "class": R.pair_class(q, sp)}
            out["pairs"][f"{A}/{B}"]["val_sel_final"] = o   # validation median at theta_sel and theta_8500
    return out


def test_measures():
    """per arm at theta_sel, the test median |r| (all, the four regions) and MSE(ln V/B): gmean and seed spread, from
    data/step16r_read.json (readout.py collect s16r); the design's measure (step16_design.txt)"""
    import s8_dist
    out = {}
    for a, d in s8_dist.measures("s16r").items():
        out[a] = {m: {"g": r3(g(v)), "s": r3(max(v) / min(v)), "n": len(v)} for m, v in d.items()}
    return out


def updates(by):
    """per arm and read, the gmean over seeds of the update size (sum_g step_rel_g^2)^(1/2) (the change since the previous
    checkpoint over that checkpoint's norm, trajectory.py) and of the Muon momentum buffer's norm"""
    out = {}
    for a, rs in by.items():
        for k in READS:
            st = [s for _, x in rs for s in x.get("steps", []) if s["step"] == k]
            u = [float(np.sqrt(sum(v ** 2 for v in s["step_rel"].values() if v))) for s in st]
            mo = [s["optimizer_norm"]["momentum_buffer"] for s in st if s.get("optimizer_norm")]
            out.setdefault(a, {})[str(k)] = {"step_rel": r3(g(u)) if u else None, "momentum": r3(g(mo)) if mo else None}
    return out


def figs(s, res, by):
    # two rows (cold read: eight arms crowd one row): the head's changes, then the frozen blocks and the earlier runs,
    # each beside both from-scratch networks and the rerun; curves with the seeds' min-max as a band (D254)
    rows = (("S", "SP", "C", "LP", "HR", "SR"), ("S", "SP", "FatS", "C", "FZ"))
    arms_t = {}
    for a, (lab, c, m) in ARMS.items():
        arms_t[a] = {"label": lab, "color": c, "marker": None}   # lines alone: markers on 24 checkpoints crowd (cold read)
        arms_t[a + "_b"] = {"label": None, "color": c, "band": True}
    rec = []
    for r, keep in enumerate(rows):
        for p, q in enumerate(Q):
            for a in keep:
                for k, m, lo, hi, _ in s.get(a, {}).get(q, []):
                    rec += [{"panel": 4 * r + p, "arm": a, "x": k, "y": m},
                            {"panel": 4 * r + p, "arm": a + "_b", "x": k, "lo": lo, "hi": hi}]
    proc = r"$e^{+}e^{-}\to t\bar t$, one loop"
    t = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_s16_traj", "arms": arms_t, "records": rec,
         "sharey": False, "ncols": 4, "legend_spare": True, "spare_h_mult": 0.7, "xscale": "log", "xlim": [0.8, 1.2e4],   # one k range in every panel (cold read)
         "xlabel": "training step $k$", "process": proc, "process_loc": "lower left",
         "panels": [{"label": "", "ylabel": YL[q], "yscale": "log", "vlines": [850],   # the warmup's end
                     "xtop": {"ticks": list(READS), "ticklabels": [""] * len(READS)}}   # the read steps, as ticks on top
                    for _ in rows for q in Q]}
    arms_a = {a: {"label": lab, "color": c, "marker": m, "ms": 4, "line": ""} for a, (lab, c, m) in ARMS.items()}
    rec2 = []
    for i, a in enumerate(a for a in ARMS if a in res["selection"]):
        v = res["_sel_raw"][a]
        for p, w in enumerate(("sel", "final")):
            ys = [x[p] for x in v]
            if None in ys:   # SEL_INVALID: no theta_sel point
                continue
            m = g(ys)
            rec2.append({"panel": p, "arm": a, "x": i, "y": m, "yerr": [max(m - min(ys), 0.0), max(max(ys) - m, 0.0)]})
    a2 = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_s16_arms", "arms": arms_a, "records": rec2,
          "sharey": True, "ncols": 3, "legend_spare": True, "yscale": "log", "ylabel": MED, "xscale": "linear",
          "process": proc, "process_loc": "upper left", "panel_loc": "lower right",
          "panels": [{"label": r"$\theta_{\rm sel}$", "xticks": []}, {"label": r"$\theta_{8500}$", "xticks": []}]}
    for sp, name in ((t, "s16_traj_spec.json"), (a2, "s16_arms_spec.json")):
        p = os.path.join(HERE, "data", name)
        json.dump(sp, open(p, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


def main():
    by = runs_by_arm()
    s = series(by)
    bvf = json.load(open(os.path.join(HERE, "data", "best_vs_final.json")))["16r"]
    res = read(s, bvf)
    res["apart"] = {f"{a} s{sd}": {"last_step": x["steps"][-1]["step"] if x.get("steps") else None,
                                   "last_val": x["steps"][-1]["val"]["med_r"] if x.get("steps") else None,
                                   "missing": x.get("missing")}
                    for a, rs in by.items() for sd, x in rs if not x.get("steps") or x["steps"][-1]["step"] != 8500}
    rd = {r["run_dir"]: r["arm"] for r in json.load(open(os.path.join(HERE, "data", "step16r_runs.json")))}
    res["_sel_raw"] = {}
    for x in bvf:
        if x["best_over_final"] is not None and x["last_step"] == 8500:
            res["_sel_raw"].setdefault(rd[x["run"]], []).append(
                (None if rd[x["run"]] in SEL_INVALID else x["best_val_med"], x["final_val_med"]))
    # the start and the warmup: val median per arm at steps 1, 92, 416 (inside the 850-step warmup) and 885
    res["test"] = test_measures()
    res["test_pairs"] = {f"{A}/{B}": {m: {"ratio": r3(res["test"][A][m]["g"] / res["test"][B][m]["g"]),
                                          "s": r3(max(res["test"][A][m]["s"], res["test"][B][m]["s"])),
                                          "class": R.pair_class(res["test"][A][m]["g"] / res["test"][B][m]["g"],
                                                                max(res["test"][A][m]["s"], res["test"][B][m]["s"]))}
                                      for m in res["test"][A]}
                         for A, B in [("C", "FatS")] + [(a, b) for a in ("LP", "HR", "SR", "FZ", "C") for b in ("C", "SP", "S") if a != b]
                         if A in res["test"] and B in res["test"]}   # SEL_INVALID arms have no test read
    res["sel_invalid"] = {a: "models/ best replaced by the sigma stage's linear-probe refit (3753205c0)" for a in SEL_INVALID}
    res["update"] = updates(by)
    res["apart_points"] = APART
    res["dist_groups"] = {a: sorted({gg for _, x in by[a] for st in x.get("steps", []) for gg, v in st["dist_rel"].items() if v})
                          for a in by}   # HR's head starts at norm 0: its distance sums the other groups
    res["early"] = {a: {str(k): r3(m) for k, m, *_ in s[a]["val"] if k in (1, 92, 416, 885)} for a in s}
    # per parameter group, the geometric mean over seeds of the relative distance from the start at the stall's ends
    res["groups"] = {a: {k: {gg: r3(g([st["dist_rel"][gg] for _, x in by[a] for st in x["steps"] if st["step"] == k]))
                             for gg in next(st for st in by[a][0][1]["steps"] if st["step"] == k)["dist_rel"]
                             if all(st["dist_rel"][gg] for _, x in by[a] for st in x["steps"] if st["step"] == k)}
                         for k in (885, 1882)} for a in ("C", "S", "SR")}
    if "--claims" not in sys.argv:
        figs(s, res, by)
    res.pop("_sel_raw")
    json.dump(res, open(os.path.join(HERE, "data", "s16_read.json"), "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
