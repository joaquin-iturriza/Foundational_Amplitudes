"""ft_edge step 17 read (design analysis/ft_edge/step17_design.txt @4918ddbdf), e+e- -> t t~ one loop (V/B), D_train
3162, every arm at one commit on CC, seeds 42-44: LP (mu head fitted by ridge on the frozen parent), LPH0 (that head
never moves, fine_tune.head_lr_scale 0), LPH01 (it moves at 0.1 of the lr), C (the fine-tune, batch 385, lr 0.0018),
S (from scratch, the target's own standardization), SP (from scratch, the parent's).

From data/step17r_traj.json (trajectory.py, 24 log-spaced checkpoints; refit_blocks and swap) and data/best_vs_final.json
('17r'):
  Part A  val median, refit, gap per arm at the read steps; the design's threshold (LPH0's step-1 val median times
          max(s, 2.38)) and LPH0's, LPH01's, LP's val median through step 416 against it; every arm against LP, C, SP, S
  swap    the head of the first step checkpoint on the body at k (head_k1_body_k) and the head at k on the body at k1
  Part B  per block b0..b7, q = refit_b(1882) / refit_b(885) per seed; C against S and SP by their gmean ratio over
          max(s_q) (s_q the 3-seed max/min of q): "separates" beyond it in both
Figures: ft_edge_s17_traj (val, refit, the two swaps along k), ft_edge_s17_blocks (per-block refit at 885 and 1882, q);
seed geometric mean with min-max bands or bars (D254).
    python3 analysis/ft_edge/s17_read.py [--claims]   -> data/s17_read.json, data/s17_{traj,blocks}_spec.json, figs
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import readout as R  # noqa: E402

# arm: (legend, colour, marker); from scratch first, then the fine-tune and its three fitted-head versions
ARMS = {"S": (r"from scratch, target's own $\mu$, $\sigma$", "blue", "o"),
        "SP": (r"from scratch, parent's $\mu$, $\sigma$", "vermillion", "s"),
        "C": ("fine-tuned, parent's head", "grey", "P"),
        "LP": ("fine-tuned, head fitted on frozen parent", "sky", "v"),
        "LPH01": (r"fine-tuned, fitted head at $0.1\times$ the lr", "purple", "<"),
        "LPH0": ("fine-tuned, fitted mean row frozen", "orange", "^")}
READS = (1, 92, 416, 885, 1882, 5830, 8500)
BLOCKS = tuple(f"b{i}" for i in range(8))
BAND = R.band(3162)
g = lambda x: float(np.exp(np.mean(np.log(x))))
r3 = lambda x: float("%.3g" % x)
Q = {"val": lambda s: s["val"]["med_r"], "refit": lambda s: s["refit_val"]["med_r"],
     "gap": lambda s: s["val"]["med_r"] / s["refit_val"]["med_r"],
     "swap_h1": lambda s: s["swap"]["head_k1_body_k"], "swap_b1": lambda s: s["swap"]["head_k_body_k1"]}
MED = r"$\mathrm{med}_{\rm val}\,|\ln((V/B)_{\rm pred}/(V/B)_{\rm true})|$"


def runs_by_arm():
    d = json.load(open(os.path.join(HERE, "data", "step17r_traj.json")))
    by = {}
    for r in json.load(open(os.path.join(HERE, "data", "step17r_runs.json"))):
        by.setdefault(r["arm"], []).append((r["seed"], d.get(r["run_dir"], {"missing": "not in step17r_traj.json"})))
    return by


APART = []   # (arm, quantity, step, values left out of a geometric mean: zero, NaN or absent)


def series(by):   # dup-ok: s16_read.series returns lists and fails on a missing key; this keys by step and takes the swap reads, absent before the first step checkpoint
    """{arm: {q: {step: (gmean, min, max, n)}}} over the seeds present at each step >= 1"""
    out = {}
    for a, rs in by.items():
        runs = [x for _, x in rs if x.get("steps")]
        steps = sorted({s["step"] for x in runs for s in x["steps"] if s["step"] > 0})
        for q, f in Q.items():
            for k in steps:
                v = []
                for x in runs:
                    for s in x["steps"]:
                        if s["step"] == k:
                            try:
                                v.append(f(s))
                            except (KeyError, TypeError):
                                v.append(float("nan"))
                if any(not y > 0 for y in v):
                    APART.append({"arm": a, "q": q, "step": k, "values": [y if y == y else "nan" for y in v if not y > 0]})
                v = [y for y in v if y > 0]
                if v:
                    out.setdefault(a, {}).setdefault(q, {})[k] = (g(v), min(v), max(v), len(v))
    return out


def pair(A, B):
    """A over B on gmeans, s = the larger seed spread, classed by readout.pair_class on max(s, band)"""
    q, s = A[0] / B[0], max(A[2] / A[1], B[2] / B[1])
    return {"ratio": r3(q), "s": r3(s), "class": R.pair_class(q, s)}


def part_a(s):
    out = {"arms": {a: {f"{q}_{k}": {"g": r3(v[0]), "s": r3(v[2] / v[1])} for q in ("val", "refit", "gap", "swap_h1", "swap_b1")
                        for k, v in s[a].get(q, {}).items() if k in READS} for a in s}}
    v1 = s["LPH0"]["val"][1]
    thr = v1[0] * max(v1[2] / v1[1], BAND)
    v01 = s["LPH01"]["val"][1]
    thr01 = v01[0] * max(v01[2] / v01[1], BAND)
    upto = [k for k in s["LPH0"]["val"] if k <= 416]
    out["threshold"] = {"LPH0_step1": r3(v1[0]), "LPH0_step1_s": r3(v1[2] / v1[1]), "LPH0": r3(thr),
                        "LPH01_step1": r3(v01[0]), "LPH01": r3(thr01),
                        "first_above": {a: next((k for k in upto if s[a]["val"][k][0] > (thr01 if a == "LPH01" else thr)), None)
                                        for a in ("LPH0", "LPH01", "LP", "C")},
                        "max_to_416": {a: r3(max(s[a]["val"][k][0] for k in upto)) for a in ("LPH0", "LPH01", "LP", "C")}}
    out["pairs"] = {f"{A}/{B}": {f"{q}_{k}": pair(s[A][q][k], s[B][q][k]) for q in ("val", "refit", "gap")
                                 for k in READS if k in s[A][q] and k in s[B][q]}
                    for A, B in [("LPH0", "LP"), ("LPH01", "LP"), ("LP", "C"), ("LPH0", "C"), ("LPH01", "C")]
                    + [(a, b) for a in ("LP", "LPH0", "LPH01", "C") for b in ("SP", "S")] + [("SP", "S")]}
    return out


def part_b(by):
    """per arm and block: q per seed, its gmean and spread; C against S and SP"""
    qs = {}
    for a, rs in by.items():
        for b in BLOCKS:
            v = []
            for _, x in rs:
                st = {s["step"]: s for s in x.get("steps", []) if "refit_blocks" in s}
                if 885 in st and 1882 in st:
                    v.append(st[1882]["refit_blocks"][b] / st[885]["refit_blocks"][b])
            qs.setdefault(a, {})[b] = v
    out = {"q": {a: {b: {"g": r3(g(v)), "s": r3(max(v) / min(v)), "seeds": [r3(x) for x in v]} for b, v in d.items()}
                 for a, d in qs.items()}}
    sep = {}
    for b in BLOCKS:
        row = {}
        for ref in ("S", "SP"):
            q = g(qs["C"][b]) / g(qs[ref][b])
            sq = max(max(qs["C"][b]) / min(qs["C"][b]), max(qs[ref][b]) / min(qs[ref][b]))
            row[ref] = {"ratio": r3(q), "s_q": r3(sq), "beyond": q > sq}
        row["separates"] = row["S"]["beyond"] and row["SP"]["beyond"]
        sep[b] = row
    out["C_against"] = sep
    n = sum(r["separates"] for r in sep.values())
    out["verdict"] = ("every block stalls together" if n == len(BLOCKS) else
                      "no block separates (undecided at 3 seeds)" if n == 0
                      else f"{n} of {len(BLOCKS)} blocks separate: " + ", ".join(b for b, r in sep.items() if r["separates"]))
    # the refits themselves at 885 and 1882, gmean and min/max over seeds, for the figure
    out["refit"] = {a: {k: {b: (lambda v: [r3(g(v)), r3(min(v)), r3(max(v))])(
        [s["refit_blocks"][b] for _, x in rs for s in x.get("steps", []) if s["step"] == k])
        for b in BLOCKS} for k in (1, 885, 1882, 8500)} for a, rs in by.items()}
    # each arm's range of q over the blocks (gmean over seeds), the text's summary of the q panel
    out["q_inv_range"] = {a: [r3(1 / min(v["g"] for v in q.values())), r3(1 / max(v["g"] for v in q.values()))]
                          for a, q in out["q"].items()}   # the improvement factors 1/q, largest first
    out["q_range"] = {a: [r3(min(v["g"] for v in q.values())), r3(max(v["g"] for v in q.values()))] for a, q in out["q"].items()}
    return out


def selection(bvf):
    rd = {r["run_dir"]: (r["arm"], r["seed"]) for r in json.load(open(os.path.join(HERE, "data", "step17r_runs.json")))}
    out = {}
    for x in bvf:
        a, sd = rd[x["run"]]
        out.setdefault(a, {})[f"s{sd}"] = {"sel": x["best_val_med"] and r3(x["best_val_med"]),
                                           "final": x["final_val_med"] and r3(x["final_val_med"]),
                                           "sel_over_final": x["best_over_final"] and r3(x["best_over_final"])}
    return out


def figs(s, B):
    proc = r"$e^{+}e^{-}\to t\bar t$, one loop"
    arms_t = {}
    for a, (lab, c, m) in ARMS.items():
        arms_t[a] = {"label": lab, "color": c, "marker": m, "ms": 2.5}
        arms_t[a + "_b"] = {"label": None, "color": c, "band": True}
    YL = {"val": r"$\mathrm{med}_{\rm val}|r|$", "refit": r"$\mathrm{med}_{\rm val}|r_{\rm ridge}|$",   # r defined in the caption, one notation over the four panels
          "swap_h1": r"$\mathrm{med}_{\rm val}|r|$, head at $k{=}1$ on body at $k$",
          "swap_b1": r"$\mathrm{med}_{\rm val}|r|$, head at $k$ on body at $k{=}1$"}
    rec = []
    for p, q in enumerate(YL):
        for a in ARMS:
            for k, (m, lo, hi, _) in sorted(s.get(a, {}).get(q, {}).items()):
                rec += [{"panel": p, "arm": a, "x": k, "y": m}, {"panel": p, "arm": a + "_b", "x": k, "lo": lo, "hi": hi}]
    t = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_s17_traj", "arms": arms_t, "records": rec,
         "sharey": False, "ncols": 4, "legend_spare": True, "spare_h_mult": 0.7, "xscale": "log", "xlim": [0.8, 1.2e4],
         "xlabel": "training step $k$", "process": proc, "process_loc": "lower left",
         "panels": [{"label": "", "ylabel": YL[q], "yscale": "log", "vlines": [850],
                     "xtop": {"ticks": [885, 1882, 5830, 8500], "ticklabels": ["885\n", "1882", "5830\n", "8500"]}} for q in YL]}   # staggered: 5830 and 8500 (885, 1882) collide on a log axis
    arms_b = {a: {"label": lab, "color": c, "marker": m, "ms": 4, "line": "-"} for a, (lab, c, m) in ARMS.items()}
    rec2 = []
    off = {a: 0.08 * (i - (len(ARMS) - 1) / 2) for i, a in enumerate(ARMS)}   # dodge the arms along the block axis
    for a in ARMS:
        for i, b in enumerate(BLOCKS):
            for p, k in enumerate((1, 885, 1882, 8500)):
                m, lo, hi = B["refit"][a][k][b]
                rec2.append({"panel": p, "arm": a, "x": i + off[a], "y": m, "yerr": [max(m - lo, 0.0), max(hi - m, 0.0)]})
            qv = B["q"][a][b]
            lo, hi = min(qv["seeds"]), max(qv["seeds"])
            rec2.append({"panel": 4, "arm": a, "x": i + off[a], "y": qv["g"], "yerr": [max(qv["g"] - lo, 0.0), max(hi - qv["g"], 0.0)]})
    RB = r"$\mathrm{med}_{\rm val}\,|\ln((V/B)_{\rm ridge,\ell}/(V/B)_{\rm true})|$"
    bl = {"panel": 0, "arms": arms_b, "records": rec2, "kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_s17_blocks",
          "sharey": False, "ncols": 5, "legend_spare": True, "xscale": "linear",
          "xlabel": r"block depth $\ell$ (0 at the input)", "process": proc, "process_loc": "upper left",
          "panels": [{"label": "$k = 1$", "ylabel": RB, "yscale": "log", "xticks": list(range(8)), "xticklabels": [str(i) for i in range(8)]},
                     {"label": "$k = 885$", "ylabel": RB, "yscale": "log", "xticks": list(range(8)), "xticklabels": [str(i) for i in range(8)]},
                     {"label": "$k = 1882$", "ylabel": RB, "yscale": "log", "xticks": list(range(8)), "xticklabels": [str(i) for i in range(8)]},
                     {"label": "$k = 8500$", "ylabel": RB, "yscale": "log", "xticks": list(range(8)), "xticklabels": [str(i) for i in range(8)]},
                     {"label": "", "ylabel": r"$q_\ell = \mathrm{med}|r_{{\rm ridge},\ell}|_{1882}\,/\,\mathrm{med}|r_{{\rm ridge},\ell}|_{885}$",
                      "yscale": "log", "xticks": list(range(8)), "xticklabels": [str(i) for i in range(8)]}]}
    bl.pop("panel")
    for sp, name in ((t, "s17_traj_spec.json"), (bl, "s17_blocks_spec.json")):
        p = os.path.join(HERE, "data", name)
        json.dump(sp, open(p, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


def main():
    by = runs_by_arm()
    s = series(by)
    res = part_a(s)
    res["apart"] = {f"{a} s{sd}": {"last_step": x["steps"][-1]["step"] if x.get("steps") else None,
                                   "missing": x.get("missing")}
                    for a, rs in by.items() for sd, x in rs if not x.get("steps") or x["steps"][-1]["step"] != 8500}
    B = part_b(by)
    res["blocks"] = B
    res["selection"] = selection(json.load(open(os.path.join(HERE, "data", "best_vs_final.json")))["17r"])
    import s8_dist
    res["test"] = {a: {m: {"g": r3(g(v)), "s": r3(max(v) / min(v)), "n": len(v)} for m, v in d.items()}
                   for a, d in s8_dist.measures("s17r").items()}
    T = res["test"]
    res["test_pairs"] = {f"{A}/{B_}": {m: {"ratio": r3(T[A][m]["g"] / T[B_][m]["g"]), "s": r3(max(T[A][m]["s"], T[B_][m]["s"])),
                                          "class": R.pair_class(T[A][m]["g"] / T[B_][m]["g"], max(T[A][m]["s"], T[B_][m]["s"]))}
                                      for m in T[A]}
                         for A, B_ in [("LPH0", "LP"), ("LPH01", "LP"), ("LP", "C"), ("LPH0", "C"), ("LPH01", "C"), ("SP", "S")]
                         + [(a, b) for a in ("LP", "LPH0", "LPH01", "C") for b in ("SP", "S")]}
    res["apart_points"] = APART
    res["rise_416_over_1"] = {a: r3(res["arms"][a]["val_416"]["g"] / res["arms"][a]["val_1"]["g"]) for a in ("LP", "LPH0", "LPH01")}
    # the first steps (step 18's prior): the training MSE of ln(V/B) (the mean's error; the run minimizes the Gaussian NLL, h8_read.py) and
    # the scheduled lr, gmean over seeds, at the first read steps
    res["first_steps"] = {a: {str(k): {"train_mse": r3(g([s["train"]["mse"] for _, x in rs for s in x.get("steps", [])
                                                          if s["step"] == k])),
                                       "lr": r3(next(s["lr"][0] for _, x in rs for s in x.get("steps", []) if s["step"] == k))}
                              for k in (1, 2, 5, 10, 20, 43, 92)} for a, rs in by.items()}
    # step 16's reproducibility check (step17_design.txt): its C and S refit on the last representation at 885, 1882
    s16 = json.load(open(os.path.join(HERE, "data", "s16_read.json")))["arms"]
    res["s16_refit"] = {a: {k: s16[a][f"refit_{k}"] for k in (885, 1882)} for a in ("C", "S")}
    # Part C (s17_selection.py, data/s17_selection.json): the runs selecting before the last evaluation
    sl = json.load(open(os.path.join(HERE, "data", "s17_selection.json")))
    early = {k: v for k, v in sl["runs"].items() if v["best_step"] != v["final_step"]}
    uc = sorted(v["undercut"] for k, v in early.items() if "LPH0 " not in k)
    # the tail-noise counts of s17_selection.json are not carried: its noise is the loss's own descent over the
    # window (repo-reviewer FIX at 44ec2f464), so "below the noise" held by construction
    res["selection_loss"] = {"n_early": len(early),
                             "undercut_pct_min": r3(100 * uc[0]), "undercut_pct_max": r3(100 * uc[-1]),
                             "undercut_pct_head_frozen": [r3(100 * v["undercut"]) for k, v in early.items() if "LPH0 " in k]}
    if "--claims" not in sys.argv:
        figs(s, B)
    json.dump(res, open(os.path.join(HERE, "data", "s17_read.json"), "w"), indent=1)
    if "--claims" in sys.argv:
        print(json.dumps(res))
        return
    print(json.dumps({k: res[k] for k in ("threshold", "apart")}))
    print(B["verdict"], json.dumps(B["C_against"]))


if __name__ == "__main__":
    main()
