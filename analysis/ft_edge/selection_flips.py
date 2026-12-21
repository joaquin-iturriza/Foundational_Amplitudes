"""ft_edge step 16 read (zero cost): does the checkpoint selection on val_loss_no_reg change the fine-tune-against-scratch
comparisons? For every set with trajectories (steps 2, 6, 10, 11, 13r, 14r, 15r) and every design pair A/B of
step2_read.PAIRS present in it, the ratio of the arms' 3-seed geometric means of the validation median |ln(pred/true)|
at the selected checkpoint (best_vs_final.json 'best_val_med', the straight line's alpha = 1 point) and at the final
weights ('final_val_med'), each classed against s = the larger of the two arms' seed spreads (max/min) on the same
quantity, as step2_read classes its pairs, against t = max(s, band 2.38): "A worse" (ratio > t), "A better"
(ratio < 1/t), "within".
A pair flips when its class differs between the two. Runs without a trajectory or that ended before the last step
(blown) are left out of both and counted.
Figures (--figs): ft_edge_selection_arms, step 15's five arms (fig:ftedge_s15_traj's names, colours and markers), the
validation median at the selected checkpoint (left) and on the final weights (right), 3-seed geometric mean with a
min-max bar (D254), seeds that blew up left out; ft_edge_selection_pairs, one point per distinct design pair, its ratio
A/B at the selected checkpoint against the same on the final weights, the pairs whose class changes marked.
    python3 analysis/ft_edge/selection_flips.py [--figs]   -> data/selection_flips.json, a line per pair
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cells  # noqa: E402

PAIRS_SRC = os.path.join(HERE, "step2_read.py")
SETS = ("2", "6", "10", "11", "13r", "14r", "15r")
g = lambda x: float(np.exp(np.mean(np.log(x))))


def pairs():
    """step2_read's PAIRS without importing it (its import reads site logs and the step's run files)"""
    import ast
    ns = {}
    for node in ast.parse(open(PAIRS_SRC).read()).body:
        if isinstance(node, ast.Assign) and any(getattr(x, "id", None) == "PAIRS" for x in node.targets):
            exec(compile(ast.Module([node], []), PAIRS_SRC, "exec"), ns)
    return ns["PAIRS"]


BAND = 2.38   # readout.band(3162) = 2.384 (every set here trains on D_train 3162); the study's criterion is max(s, band)


def cls(q, s):
    t = max(s, BAND)
    return "A worse" if q > t else "A better" if q < 1 / t else "within"


def main():
    bvf = json.load(open(os.path.join(HERE, "data", "best_vs_final.json")))
    # beside the design pairs: the batch-385 fine-tune against scratch at the parent's standardization (par:ftedge_weights)
    P = pairs() + (("FatS", "SP", "the fine-tune at scratch's HPs against scratch at the parent's standardization"),
                   ("F", "S", "the fine-tune against scratch, each at its search pick"))
    out, flips, n, seen = {}, [], 0, set()
    for S in SETS:
        if S not in bvf:
            continue
        rows = {r["run"]: r for r in bvf[S]}
        runs = cells.latest(f"step{S}_runs.json", dedup=S != "2")
        by, dropped = {}, []
        for r in runs:
            x = rows.get(r.get("run_dir"))
            why = None
            if not x or x["last_step"] is None or not x["best_val_med"]:
                why = "no trajectory"
            elif x["last_step"] != max(r.get("ckpt") or [x["last_step"]]):
                why = "blew up"   # its last finite checkpoint is before the end
            if why:
                dropped.append({"run": r.get("run_dir"), "target": r["target"], "arm": r["arm"], "seed": r.get("seed"),
                                "why": why, "last_step": x["last_step"] if x else None})
                continue
            by.setdefault((r["target"], r["arm"]), []).append(x)
        for (A, B, what) in P:
            for t in sorted({t for t, _ in by}):
                a, b = by.get((t, A)), by.get((t, B))
                if not a or not b:
                    continue
                key = (t, A, B, tuple(sorted(x["run"] for x in a)), tuple(sorted(x["run"] for x in b)))
                if key in seen:   # the same runs read again in a later set (13r, 14r and 15r share S and SP)
                    continue
                seen.add(key)
                row = {"set": S, "target": t, "pair": f"{A}/{B}", "what": what, "n": [len(a), len(b)]}
                for q in ("best_val_med", "final_val_med"):
                    va, vb = [x[q] for x in a], [x[q] for x in b]
                    s = max(max(va) / min(va), max(vb) / min(vb))
                    row[q] = {"ratio": float("%.3g" % (g(va) / g(vb))), "s": float("%.3g" % s), "class": cls(g(va) / g(vb), s)}
                row["flip"] = row["best_val_med"]["class"] != row["final_val_med"]["class"]
                out.setdefault(S, []).append(row)
                n += 1
                flips += [row] if row["flip"] else []
        out.setdefault(S, [])
        out[f"{S}_dropped"] = len(dropped)
        out[f"{S}_dropped_runs"] = dropped
    out["n_pairs"], out["n_flips"] = n, len(flips)
    json.dump(out, open(os.path.join(HERE, "data", "selection_flips.json"), "w"), indent=1)
    for S in SETS:
        for r in out.get(S, []):
            b, f = r["best_val_med"], r["final_val_med"]
            print(S, r["target"], r["pair"], "best %.3g (s %.3g, %s)" % (b["ratio"], b["s"], b["class"]),
                  "final %.3g (s %.3g, %s)" % (f["ratio"], f["s"], f["class"]), "FLIP" if r["flip"] else "")
    c = {"n_pairs": n, "n_flips": len(flips), "dropped": {S: out.get(f"{S}_dropped") for S in SETS},
         "n_fs": sum(1 for S in SETS for r in out.get(S, []) if r["pair"] == "F/S"),
         "n_fs_flips": sum(1 for r in flips if r["pair"] == "F/S"),
         "n_dropped": sum(out.get(f"{S}_dropped") or 0 for S in SETS),
         "n_dropped_distinct": len({d["run"] for S in SETS for d in out.get(f"{S}_dropped_runs", [])}),   # 15r reuses step 11's F
         "n_fs_fewer": sum(1 for S in SETS for r in out.get(S, []) if r["pair"] == "F/S" and min(r["n"]) < 3),
         "n_flips_fewer": sum(1 for r in flips if min(r["n"]) < 3),
         "n_seeds": {k: sum(1 for S in SETS for r in out.get(S, []) if min(r["n"]) == k) for k in (1, 2, 3)}}
    for S in SETS:
        for d in out.get(f"{S}_dropped_runs", []):
            print("DROPPED", S, d["target"], d["arm"], d["seed"], d["why"], "last step", d["last_step"], d["run"])
    for S in SETS:
        for r in out.get(S, []):
            if min(r["n"]) < 3:
                print("FEWER_SEEDS", S, r["target"], r["pair"], r["n"])
    for S in SETS:   # every pair by name, for the notes' claims: <set>_<target>_<A>_over_<B>.{best,final,s_best,s_final}
        for r in out.get(S, []):
            A, B = r["pair"].split("/")
            c[f"{S}_{r['target']}_{A}_over_{B}".replace("+", "p")] = {
                "best": r["best_val_med"]["ratio"], "final": r["final_val_med"]["ratio"],
                "s_best": r["best_val_med"]["s"], "s_final": r["final_val_med"]["s"]}
    print(json.dumps(c))
    if "--figs" in sys.argv:
        figs(bvf, out)


def figs(bvf, out):
    from s15_traj import ARMS
    ROOT = os.path.dirname(os.path.dirname(HERE))
    rows = {r["run"]: r for r in bvf["15r"]}
    rec = []
    for j, (a, (pre, idx, *_)) in enumerate(ARMS.items()):
        rs = [next(v for k, v in rows.items() if k.endswith(pre + i)) for i in idx]
        rs = [r for r in rs if r["last_step"] == 8500]
        for p, q in enumerate(("best_val_med", "final_val_med")):
            v = [r[q] for r in rs]
            m = g(v)
            rec.append({"panel": p, "arm": a, "x": j, "y": m, "yerr": [m - min(v), max(v) - m]})
    arms = {a: {"label": lab, "color": c, "marker": m, "ms": 4, "line": ""} for a, (_, _, lab, c, m) in ARMS.items()}
    MED = r"$\mathrm{med}_{\rm val}\,|\ln((V/B)_{\rm pred}/(V/B)_{\rm true})|$"
    spec = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_selection_arms", "arms": arms, "records": rec,
            "sharey": True, "ncols": 3, "legend_spare": True, "yscale": "log", "ylabel": MED, "xscale": "linear",
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "upper left", "panel_loc": "lower right",
            "panels": [{"label": r"$\theta_{\rm sel}$", "xticks": []}, {"label": r"$\theta_{8500}$", "xticks": []}]}
    pts, lo, hi = [], 1e9, 0
    for S in SETS:
        for r in out.get(S, []):
            x, y = r["best_val_med"]["ratio"], r["final_val_med"]["ratio"]
            pts.append({"panel": 0, "arm": ("flip" if r["flip"] else "same") + "_" + r["target"], "x": x, "y": y})
            if r["pair"] == "F/S":   # the fine-tune at its search's pick against scratch at its own: ringed
                pts.append({"panel": 0, "arm": "fs", "x": x, "y": y})
            lo, hi = min(lo, x, y), max(hi, x, y)
    pts += [{"panel": 0, "arm": "diag", "x": v, "y": v} for v in (lo / 1.5, hi * 1.5)]
    arms2 = {"same_ee_ttbar_nlo": {"label": r"$e^+e^-\to t\bar t$ one loop, verdict unchanged", "color": "blue", "marker": "o", "ms": 4, "line": ""},
             "same_bbx_zz": {"label": r"$b\bar b\to ZZ$ tree level, verdict unchanged", "color": "blue", "marker": "^", "ms": 4, "line": "", "open": True},
             "flip_ee_ttbar_nlo": {"label": r"$e^+e^-\to t\bar t$ one loop, verdict changed", "color": "vermillion", "marker": "s", "ms": 5, "line": ""},
             "flip_bbx_zz": {"label": r"$b\bar b\to ZZ$ tree level, verdict changed", "color": "vermillion", "marker": "D", "ms": 5, "line": "", "open": True},
             "fs": {"label": "search's pick, fine-tune against scratch", "color": "black", "marker": "o", "ms": 9, "line": "", "open": True},
             "diag": {"label": "equal ratios", "color": "grey", "marker": "", "line": ":"}}
    spec2 = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_selection_pairs", "arms": arms2, "records": pts,
             "sharey": False, "ncols": 2, "legend_spare": True, "xscale": "log",
             "xlabel": r"$\bar m_A(\theta_{\rm sel})/\bar m_B(\theta_{\rm sel})$",
             "panels": [{"label": "", "yscale": "log", "ylabel": r"$\bar m_A(\theta_{8500})/\bar m_B(\theta_{8500})$"}]}
    for sp, name in ((spec, "selection_arms_spec.json"), (spec2, "selection_pairs_spec.json")):
        f = os.path.join(HERE, "data", name)
        json.dump(sp, open(f, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


if __name__ == "__main__":
    main()
