"""ft_edge step 24 (step24_design.txt): the step's size exchanged between the standardizations from step 23320; reads, labels and figures
by the design's rule, written before the runs ended. E(k): val median |ln r|; E_mid: its geometric mean over the six steps of the three pairs; D: rms
change of the output over a pair's single step, in units of the target (trajectory.py --outputs-only, job_check.sh with CHECK_MODES=outs).
    python3 analysis/ft_edge/s24_read.py --fetch             data/step24_reads.json from CC
    python3 analysis/ft_edge/s24_read.py [--claims]          data/s24_read.json, figs/ft_edge_s24_{traj,step,ratios,groups}
    python3 analysis/ft_edge/s24_read.py --controls          the controls alone: figs/ft_edge_s24_controls (E against D before any run)
    python3 analysis/ft_edge/s24_read.py --self-test
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from s22b_traj_fig import LAB  # noqa: E402
from s22_probe_read import latest_conts  # noqa: E402

T, SEEDS, PAIRS = 34000, (42, 43, 44), (24388, 28660, 33000)
MID = [k + i for k in PAIRS for i in (0, 1)]
DATA = os.path.join(HERE, "data")
CTL = ("S", "SPatS", "LP")
# pair: (X at the parent's standardization, Y at the target's own, the control pair whose ratio is q0, the step must match)
Q = {"a": ("SPatS", "S_up", "SPatS", True), "b": ("SPatS_down", "S", "SPatS", True), "c": ("LP_down", "S", "LP", True),
     "d": ("SPatS_head", "S", "SPatS", False), "e": ("LP_head", "S", "LP", False), "f": ("SPatS", "S_head", "SPatS", False)}
MID_ONLY = ("c", "e")   # q0 2.24 at the end: the band alone moves s by more than its limit
NAME = {"S": "scratch, own $\\mu$, $\\sigma$", "SPatS": "scratch, parent's $\\mu$, $\\sigma$", "LP": "fine-tuned, fitted head"}
CHANGE = {"S_up": "lr $\\times7.65$", "SPatS_down": "lr $/7.65$", "LP_down": "lr $/4.55$", "S_head": "head's lr $\\times37.5$",
          "SPatS_head": "head's lr $/37.5$", "LP_head": "head's lr $/37.5$", "S_f64": "double precision", "SPatS_f64": "double precision", "LP_f64": "double precision"}
COLS = (("S_up", "SPatS_down", "LP_down"), ("S_head", "SPatS_head", "LP_head"), ("S_f64", "SPatS_f64", "LP_f64"))
gm = lambda v: float(np.exp(np.mean(np.log(v))))
r3 = lambda x: float("%.3g" % x)
base = lambda a: a.split("_")[0]


def runs24():
    """{(arm, seed): the last submitted run}"""
    return {(r["arm"], r["seed"]): r for r in json.load(open(os.path.join(DATA, "step24_runs.json"))) if r.get("rid")}


def fetch():
    """each run's trajectory.json, best_step and outputs-only read; a run without a trajectory is listed, never dropped"""
    R = runs24()
    cmd = "; ".join(f"echo; echo 'FT TRJ {r['run_dir']}'; cat {r['run_dir']}/trajectory.json; echo; echo 'FT OUT {r['run_dir']}'; "
                    f"cat runs/ftedge_s24_check/{r['run_dir'].split('/')[1]}_{r['run_dir'].split('/')[2]}_outs.json" for r in R.values())
    p = subprocess.run(["site", "run", "ccin2p3", "FA", "--item", "ft_edge", "--", cmd], capture_output=True, text=True, timeout=300)
    out = {}
    for blk in p.stdout.split("\nFT ")[1:]:
        head, body = blk.split("\n", 1)
        kind, rd = head.split()
        if body.strip().startswith("{"):
            out.setdefault(rd, {})[kind] = json.loads(body.strip())
    # the share of the continued steps whose pre-clip gradient norm passes the run's clip (train_steps.npz), controls beside
    ds = [r["run_dir"] for r in R.values()] + [r["run_dir"] for (a, s), r in latest_conts().items() if a in CTL and s in SEEDS]
    code = ("import json,re,sys,numpy as np\nfor d in sys.argv[1:]:\n z=np.load(d+'/train_steps.npz');g=z['grad_norm'];"
            "c=float(re.search(r'clip_grad_norm: ([0-9.]+)',open(d+'/config.yaml').read()).group(1));"
            "print('CLIP '+json.dumps([d,c,len(g),float((g>c).mean()),float(np.median(g)),float((~np.isfinite(g)).mean())]))")
    p = subprocess.run(["site", "run", "ccin2p3", "FA", "--item", "ft_edge", "--quote", "--", "python3", "-c", code, *ds], capture_output=True, text=True, timeout=300)
    for l in p.stdout.splitlines():
        if l.startswith("CLIP "):
            d, c, n, share, med, bad = json.loads(l[5:])
            out.setdefault(d, {})["CLIP"] = {"clip": c, "steps": n, "share": share, "median_norm": med, "nonfinite": bad}
    print("CLIP read", sum("CLIP" in v for v in out.values()), "of", len(ds), p.stderr[-400:] if p.returncode else "")
    json.dump(out, open(os.path.join(DATA, "step24_reads.json"), "w"))
    for (a, s), r in R.items():
        if not {"TRJ", "OUT", "CLIP"} <= set(out.get(r["run_dir"], {})):
            print("MISSING", a, s, r["run_dir"], list(out.get(r["run_dir"], {})))


def rows(steps, outs):
    """{k: row} with the change of the output over the step before k (D) from the outputs-only read"""
    d = {x["step"]: x.get("d_out_rms") for x in outs["steps"]} if outs else {}
    return {x["step"]: dict(x, D=d.get(x["step"])) for x in steps}


def load(new=True):
    """{arm: {seed: {k: row}}}: the controls and, with new, step 24's"""
    c, t = (json.load(open(os.path.join(DATA, f"step22c_{n}.json"))) for n in ("check", "traj"))
    out = {}
    for (a, s), r in latest_conts().items():
        if a in CTL and s in SEEDS:
            out.setdefault(a, {})[s] = rows(t[r["run_dir"]]["traj"]["steps"], c["outputs"][r["run_dir"]])
    if new:
        d = json.load(open(os.path.join(DATA, "step24_reads.json")))
        for (a, s), r in runs24().items():
            x = d.get(r["run_dir"], {})
            if "TRJ" in x:
                out.setdefault(a, {})[s] = rows(x["TRJ"]["steps"], x.get("OUT"))
    return out


def ended(tr):
    """rule 0: ({arm: {seed: rows}} of the runs whose median is finite at every step read, the others with their first step that is not)"""
    good, lost = {}, []
    for a, v in tr.items():
        for s, x in v.items():
            bad = [k for k in sorted({*MID, T, *x}) if k > 0 and not np.isfinite(x.get(k, {}).get("val", {}).get("med_r") or np.nan)]
            if bad:
                lost.append({"arm": a, "seed": s, "first_step_not_finite_or_unread": bad[0]})
            else:
                good.setdefault(a, {})[s] = x
    return good, lost


def E(tr, a, read):
    """per seed, in SEEDS' order"""
    ks = MID if read == "mid" else [T]
    return np.array([gm([tr[a][s][k]["val"]["med_r"] for k in ks]) for s in SEEDS])


def D(tr, a, pairs=PAIRS):
    """None when a seed's outputs-only read is missing"""
    v = [tr[a][s][k + 1].get("D") for s in SEEDS for k in pairs]
    return None if None in v else gm(v)


div = lambda x, y: None if x is None or y is None else r3(x / y)


def ratio(x, y):
    """ratio of geometric means and its band exp(2 se)"""
    lx, ly = np.log(x), np.log(y)
    return float(np.exp(lx.mean() - ly.mean())), float(np.exp(2 * np.sqrt(lx.var(ddof=1) / len(lx) + ly.var(ddof=1) / len(ly))))


def label(q, b, q0):
    """the design's rule 2-5 on the share s, and whether the band moves s past the label's limits"""
    f = lambda s: "overshoots" if s < -0.25 else "closed" if s <= 0.25 else "open" if s >= 0.75 else "part"
    s, ds = np.log(q) / np.log(q0), np.log(b) / np.log(q0)
    return {"s": r3(s), "label": f(s), "resolved": f(s - ds) == f(s + ds) == f(s)}


def read(tr):
    tr, lost = ended(tr)
    out = {"pairs": {}, "edge": {}, "f64": {}, "lost": lost, "held_back": [] if "S_f64" in tr else ["S_f64"],
           "missing": sorted(a for c in COLS for a in c if set(tr.get(a, {})) != set(SEEDS) and (a != "S_f64" or a in tr))}
    full = lambda *a: all(set(tr.get(x, {})) == set(SEEDS) for x in a)
    for rd in ("mid", "end"):
        for p, (x, y, z, match) in Q.items():
            if not full(x, y):
                out["pairs"].setdefault(p, {})[rd] = {"label": "no label: fewer than 3 seeds"}
                continue
            q, b = ratio(E(tr, x, rd), E(tr, y, rd))
            q0 = ratio(E(tr, z, rd), E(tr, "S", rd))[0]
            r = {"q": r3(q), "b": r3(b), "q0": r3(q0), "D_ratio": div(D(tr, x), D(tr, y)), "D_ratio_33000": div(D(tr, x, (33000,)), D(tr, y, (33000,)))}
            r["q_over_D_ratio"] = div(q, r["D_ratio"])
            one = [div(D(tr, x, (k,)), D(tr, y, (k,))) for k in PAIRS]   # shown beside: the rule reads their geometric mean and the last
            r["D_ratio_lo_hi"] = None if None in one else [min(one), max(one)]
            bad = [k for k in (("D_ratio",) if rd == "mid" else ("D_ratio", "D_ratio_33000")) if r[k] is not None and not 1 / 1.5 <= r[k] <= 1.5]
            if match and None in (r["D_ratio"], r["D_ratio_33000"]):
                r["label"] = "no label: step not read"
            elif match and bad:
                r["label"] = "step not matched"
            elif rd == "end" and p in MID_ONLY:
                r["label"] = None
            else:
                r.update(label(q, b, q0))
            out["pairs"].setdefault(p, {})[rd] = r
        if full("LP_down", "SPatS_down"):
            h, b = ratio(E(tr, "LP_down", rd), E(tr, "SPatS_down", rd))
            h0, b0 = ratio(E(tr, "LP", rd), E(tr, "SPatS", rd))
            out["edge"][rd] = {"h": r3(h), "b": r3(b), "control": r3(h0), "control_b": r3(b0),
                               "label": None}
            # labelled at mid only (the design's "Fine-tune (mid)"), and only with both at S's step (pairs b and c matched)
            if rd == "mid" and all("s" in out["pairs"][p]["mid"] for p in "bc"):
                out["edge"][rd]["label"] = "survives" if h < 1 / b else "reversed" if h > b else "no lead resolved"
    for a in ("SPatS", "LP", "S"):
        if full(a + "_f64"):
            l = np.log(E(tr, a + "_f64", "end") / E(tr, a, "end"))   # paired by seed
            g, b = float(np.exp(l.mean())), float(np.exp(2 * l.std(ddof=1) / np.sqrt(len(l))))
            out["f64"][a] = {"g": r3(g), "b": r3(b), "label": "rounding costs" if g < 1 / b else "no cost resolved"}
    # no label: each changed run over its own unchanged run (paired by seed: ratio, band, lowest and highest seed), and every arm over S per step
    out["own"] = {}
    for a in (x for c in COLS for x in c if full(x)):
        for rd in ("mid", "end"):
            l = np.log(E(tr, a, rd) / E(tr, base(a), rd))
            out["own"].setdefault(a, {})[rd] = {"ratio": r3(np.exp(l.mean())), "b": r3(np.exp(2 * l.std(ddof=1) / np.sqrt(len(l)))), "lo": r3(np.exp(l.min())), "hi": r3(np.exp(l.max()))}
    out["over_S"] = {a: {str(k): r3(gm([tr[a][s][k]["val"]["med_r"] / tr["S"][s][k]["val"]["med_r"] for s in SEEDS])) for k in sorted(set.intersection(*(set(tr[a][s]) for s in SEEDS))) if k > 0}
                     for a in tr if full(a) and a != "S"}
    out["conclusions"] = conclude(out["pairs"])
    out["E"] = {a: {rd: r3(gm(E(tr, a, rd))) for rd in ("mid", "end")} for a in tr if full(a)}
    out["D"] = {a: {str(k): div(D(tr, a, (k,)), 1) for k in PAIRS} for a in tr if full(a)}
    return out


def conclude(P):
    """the design's combined statements per read; "unresolved" when a label they rest on is"""
    out = {}
    for rd in ("mid", "end"):
        L = {p: P[p][rd].get("label") for p in P}
        res = lambda *ps: "" if all(P[p][rd].get("resolved") for p in ps) else " (unresolved)"
        ab = (L["a"], L["b"])
        t = {("closed", "closed"): "the step sets the error", ("open", "open"): "it does not",
             ("closed", "open"): "a large step is enough to make S as bad, a small one does not repair SPatS"}.get(ab)
        out[rd] = {"scratch": t + res("a", "b") if t else f"pair by pair: a {ab[0]}, b {ab[1]}" + res("a", "b"),
                   "through the output layer": (L["d"], L["f"]) == ("closed", "closed"), "output_layer_labels": f"d {L['d']}, f {L['f']}" + res("d", "f")}
        if rd == "mid":
            out[rd]["fine_tune"] = ("at S's step the fine-tune is as good as S" if L["c"] == "closed" else f"c {L['c']}") + res("c")
            out[rd]["fine_tune_output_layer"] = f"e {L['e']}" + res("e")
    return out


def rounding():
    """read 8: Q/E(T) per network over its seeds; the design's order: small, then not resolved, else possible"""
    v = {}
    for l in open(os.path.join(DATA, "step24_rounding.jsonl")):
        x = json.loads(l.split(" ", 1)[1])
        v.setdefault(x["run_dir"].split("_cont_")[1].split("_")[0], []).append((x["Q_over_med_r32"], x["Q"] < 2 * x["Q_repeat"]))
    assert set(v) == set(CTL) and all(len(x) == 3 for x in v.values()), v
    q = [y for x in v.values() for y in x]
    return {"Q_over_E": {a: [r3(min(x)[0]), r3(max(x)[0])] for a, x in v.items()},
            "label": "small in the output" if max(q)[0] <= 0.1 else "not resolved" if any(n for x, n in q if x > 0.1) else "possible"}


def beside(tr):
    """without a label: squared errors, the train median; the share of steps the clip binds"""
    d, C = json.load(open(os.path.join(DATA, "step24_reads.json"))), {k: r["run_dir"] for k, r in latest_conts().items() if k[0] in CTL and k[1] in SEEDS}
    C.update({k: r["run_dir"] for k, r in runs24().items()})
    out, tr = {}, ended(tr)[0]
    for a in tr:
        w = lambda k, sp, q: r3(gm([tr[a][s][k][sp][q] for s in tr[a]]))
        out[a] = {f"{sp}_{q}_{k}": w(k, sp, q) for k in (33000, T) for sp in ("val", "train") for q in ("mse", "med_r")}
        c = [d[C[a, s]]["CLIP"] for s in tr[a] if "CLIP" in d.get(C[a, s], {})]
        out[a]["clip_share"] = [r3(min(x["share"] for x in c)), r3(max(x["share"] for x in c))] if c else None
    return out


def test_med():
    """test median |ln r| at each run's selected checkpoint, seed geometric mean; no label"""
    import readout as RO
    out = {}
    for st, want in (("s22c", {r["run_dir"]: k for k, r in latest_conts().items() if k[0] in CTL and k[1] in SEEDS}), ("s24", {r["run_dir"]: k for k, r in runs24().items()})):
        meta, runs = RO.load(st)
        for t, m in meta.items():
            if m["run_dir"] in want and t in runs:
                a, sd = want[m["run_dir"]]
                out.setdefault(a, {})[sd] = float(np.median(np.abs(runs[t]["r"].astype(float))))
    assert all(set(v) == set(SEEDS) for v in out.values()), out
    res = {a: {"gm": r3(gm(list(v.values()))), "lo": r3(min(v.values())), "hi": r3(max(v.values()))} for a, v in out.items()}
    for a in out:
        if a in CHANGE:   # over its own unchanged run, paired by seed
            l = np.log([out[a][q] / out[base(a)][q] for q in SEEDS])
            res[a]["over_unchanged"] = {"ratio": r3(np.exp(l.mean())), "b": r3(np.exp(2 * l.std(ddof=1) / np.sqrt(len(l))))}
    for j in json.load(open(os.path.join(DATA, "s22c_read.json")))["join"]:   # the unchanged runs' selected step
        if j["arm"] in CTL and j["seed"] in SEEDS:
            res[j["arm"]].setdefault("best_step", {})[str(j["seed"])] = j["cont_best_step_abs"]
    return res


def plot(name, spec):
    spec = {"kind": "panels", "out": f"analysis/ft_edge/figs/ft_edge_s24_{name}", "sharey": False, "legend_spare": True,
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left", **spec}
    p = os.path.join(DATA, f"s24_{name}_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


def arm(a, line, keyed):
    """keyed: this entry's label shows; the changed runs of a network share one entry, what is changed stands on the panel"""
    return {"label": (NAME[base(a)] + (",\nchanged" if a in CHANGE else "")) if keyed else None, "color": LAB[base(a)][1], "marker": LAB[base(a)][2], "ms": 3.5, "line": line or "", **({"open": True} if a in CHANGE else {})}


def bars(v):
    return [gm(v) - min(v), max(v) - gm(v)]


PANEL = ("changed: all weights' lr", "changed: output row's lr")
SHOWN = lambda tr, col: [a for a in (*(b for b in CTL if any(base(x) == b for x in col)), *col) if set(tr.get(a, {})) == set(SEEDS)]


def key(tr, line=True):
    """solid the unchanged continuation, dashed with open markers the changed one, one entry each per network"""
    return {a: arm(a, line and ("--" if a in CHANGE else "-"), a in CTL or a in COLS[0]) for a in SHOWN(tr, [x for c in COLS for x in c])}


def fig_step(tr, name):
    """E against D at the three pairs, before and after the step (rows), one column per change, the unchanged runs in each: one curve if the
    step sets the error"""
    cols, rec = [CTL] if name == "controls" else [(*CTL, *c) for c in COLS[:2]], []
    n = len(cols)
    for j, c in enumerate(cols):
        for a in [x for x in c if set(tr.get(x, {})) == set(SEEDS) and D(tr, x)]:   # a run without its outputs-only read has no step size
            for i in (0, 1):
                for k in PAIRS:
                    v = [tr[a][s][k + i]["val"]["med_r"] for s in SEEDS]
                    rec.append({"panel": n * i + j, "arm": a, "x": D(tr, a, (k,)), "y": gm(v), "yerr": bars(v)})
    lab = (r"$\mathrm{med}_{\rm val}|\ln r|$ before the step", r"$\mathrm{med}_{\rm val}|\ln r|$ after the step")
    P = [{"label": PANEL[j] if n > 1 else "", "loc": "upper left", "ylabel": y, "yscale": "log", "xlabel": r"$\mathrm{rms}\,\Delta f$ of one step"} for y in lab for j in range(n)]
    plot(name, {"arms": {a: v for a, v in key(tr, line=n > 1).items() if any(r["arm"] == a for r in rec)}, "records": rec, "ncols": 3 if n == 1 else 2, "xscale": "log", "process_loc": "lower right", "panels": P})


def fig_traj(tr):
    """E along k/T, one panel per change, the unchanged continuations in each"""
    rec = [{"panel": i, "arm": a, "x": k / T, "y": gm([tr[a][s][k]["val"]["med_r"] for s in SEEDS]), "yerr": bars([tr[a][s][k]["val"]["med_r"] for s in SEEDS])}
           for i, c in enumerate(COLS) for a in SHOWN(tr, c) for k in sorted(tr[a][42]) if k > 0 and k - 1 not in tr[a][42]]
    lo, hi = min(r["y"] for r in rec) / 2, max(r["y"] for r in rec) * 2
    plot("traj", {"arms": key(tr), "records": rec, "ncols": 2, "xscale": "linear", "process_loc": "lower left",
                  "panels": [{"label": l, "ylabel": r"$\mathrm{med}_{\rm val}|\ln r|$", "yscale": "log", "xlabel": "$k/T$", "ylim": [lo, hi]}
                             for l in (*PANEL, "changed: double precision")]})


def fig_ratios(out):
    """q of every pair at both reads, bars b; open: the unchanged networks' ratio q0"""
    order = ["a", "b", "f", "d", "c", "e"]   # from scratch all weights, from scratch the output row, fine-tuned
    lab = {"a": "scratch, own: lr $\\times7.65$", "b": "scratch, parent's: lr $/7.65$", "d": "scratch, parent's: head's lr $/37.5$",
           "f": "scratch, own: head's lr $\\times37.5$", "c": "fine-tuned: lr $/4.55$", "e": "fine-tuned: head's lr $/37.5$"}
    sty = {"a": ("blue", "o"), "b": ("green", "D"), "d": ("green", "s"), "f": ("blue", "^"), "c": ("sky", "v"), "e": ("sky", "P")}
    arms = {p: {"label": lab[p], "color": sty[p][0], "marker": sty[p][1], "ms": 5, "line": ""} for p in order}
    arms["q0"] = {"label": "unchanged runs", "color": "grey", "marker": "_", "ms": 14, "line": ""}
    rec = []
    for i, rd in enumerate(("mid", "end")):
        for x, p in enumerate(order):
            r = out["pairs"][p][rd]
            if "q" in r:
                rec += [{"panel": i, "arm": p, "x": x, "y": r["q"], "yerr": [r["q"] - r["q"] / r["b"], r["q"] * r["b"] - r["q"]]}, {"panel": i, "arm": "q0", "x": x, "y": r["q0"]}]
    plot("ratios", {"arms": arms, "records": rec, "ncols": 3, "xscale": "linear",
                    "panels": [{"label": l, "ylabel": r"$E_{\rm parent's}/E_{\rm own}$", "yscale": "log", "xticks": [], "hlines": [1], "ylim": [0.7, 16], "yticks": [1, 2, 5, 10]} for l in ("during the decay", "last step")]})


def fig_groups(tr):
    """per block and the head at k = T: distance from the start; at k = 33001: the change over one step"""
    g = ["embedding_frames", *(f"block{i}" for i in range(8)), "head"]
    rec, P = [], []
    for r, (q, k, y) in enumerate((("dist_rel", T, r"$\Delta_g(T,0)$"), ("step_rel", 33001, r"$\Delta_g(k+1,k)$, $k=33000$"))):
        for i, c in enumerate(COLS[:2]):
            P.append({"label": PANEL[i], "ylabel": y, "yscale": "log", "xlabel": "$g$: embedding (e), block, head (h)",
                      "xticks": list(range(len(g))), "xticklabels": ["e", *map(str, range(8)), "h"]})
            for a in SHOWN(tr, c):
                for x, n in enumerate(g):
                    v = [tr[a][s][k][q][n] for s in SEEDS]
                    if min(v) > 0:
                        rec.append({"panel": 2 * r + i, "arm": a, "x": x, "y": gm(v), "yerr": bars(v)})
    plot("groups", {"arms": {a: v for a, v in key(tr).items() if a in CTL or a in COLS[0] + COLS[1]}, "records": rec, "ncols": 2, "xscale": "linear", "panels": P})


ALONG = (("last_block", r"$\mathrm{med}_{\rm val}|\ln r|$, fit on block 7", lambda x: x["refit_blocks"]["b7"]),
         ("blocks_dist", r"$\mathrm{med}_{g\in{\rm blocks}}\,\Delta_g(k,0)$", lambda x: float(np.median([x["dist_rel"][f"block{i}"] for i in range(8)]))),
         ("head_dist", r"$\Delta_{\rm head}(k,0)$", lambda x: x["dist_rel"]["head"]),
         ("momentum", r"$|m|$, Muon's momentum", lambda x: x["optimizer_norm"]["momentum_buffer"]))


def along(tr):
    """{quantity: {arm: {k: seed geometric mean}}}: what the network and its weights do between the restart and the end"""
    return {n: {a: {str(k): r3(gm([f(tr[a][s][k]) for s in SEEDS])) for k in sorted(tr[a][42]) if k > 0} for a in tr if set(tr[a]) == set(SEEDS)
                # trajectory.py rebuilds a scratch run's start in the run's precision: in float64 it is another draw, so no distance from it
                and not (n.endswith("_dist") and a in ("SPatS_f64", "S_f64"))} for n, _, f in ALONG}


def fig_along(tr):
    """ALONG's quantities (rows) along k/T, one column per change"""
    rec, P = [], []
    for r, (_, y, f) in enumerate(ALONG):
        for i, c in enumerate(COLS[:2]):
            P.append({"label": PANEL[i] if r == 0 else "", "ylabel": y, "yscale": "log", "xlabel": "$k/T$"})
            for a in SHOWN(tr, c):
                for k in sorted(tr[a][42]):
                    if k > 0 and k - 1 not in tr[a][42]:
                        v = [f(tr[a][s][k]) for s in SEEDS]
                        rec.append({"panel": 2 * r + i, "arm": a, "x": k / T, "y": gm(v), "yerr": bars(v)})
        v = [z for d in rec if d["panel"] // 2 == r for z in (d["y"] - d["yerr"][0], d["y"] + d["yerr"][1])]
        for q in P[-2:]:
            q["ylim"] = [min(v) / 1.3, max(v) * (2 if r == 0 else 1.3)]
    plot("along", {"arms": {a: v for a, v in key(tr).items() if a in CTL or a in COLS[0] + COLS[1]}, "records": rec, "ncols": 2, "xscale": "linear", "process_loc": "lower left", "panels": P})


def main():
    if "--fetch" in sys.argv:
        return fetch()
    if "--controls" in sys.argv:
        tr = load(new=False)
        print(json.dumps({"D_ratio": {a: [r3(D(tr, a, (k,)) / D(tr, "S", (k,))) for k in PAIRS] for a in CTL},
                          "D_ratio_gm": {a: r3(D(tr, a) / D(tr, "S")) for a in CTL},
                          "E_ratio": {a: {rd: [r3(z) for z in ratio(E(tr, a, rd), E(tr, "S", rd))] for rd in ("mid", "end")} for a in CTL},
                          "E_ratio_per_step": {a: {str(k): r3(gm([tr[a][s][k]["val"]["med_r"] / tr["S"][s][k]["val"]["med_r"] for s in SEEDS])) for k in MID} for a in CTL},
                          "over_error": {a: [r3(gm([tr[a][s][k + 1]["D"] / np.sqrt(tr[a][s][k]["val"]["mse"]) for s in SEEDS])) for k in PAIRS] for a in CTL}}))
        return fig_step(tr, "controls")
    tr = load()
    out = dict(read(tr), rounding=rounding(), beside=beside(tr), along=along(ended(tr)[0]))
    if "--test" in sys.argv or os.path.exists(os.path.join(DATA, "reread_s24_ccin2p3.npz")):   # after `readout.py collect s24`; kept in every rewrite
        out["test_med"] = test_med()
    json.dump(out, open(os.path.join(DATA, "s24_read.json"), "w"), indent=1)
    tr = ended(tr)[0]
    if "--claims" not in sys.argv:
        fig_traj(tr), fig_step(tr, "step"), fig_ratios(out), fig_groups(tr), fig_along(tr)
    print(json.dumps(out))


def self_test():
    """synthetic runs in which E = D exactly: every matched pair closes; and ones in which E ignores the step: they stay open"""
    rng = np.random.default_rng(0)
    d0 = {"S": 1., "SPatS": 7.65, "LP": 4.55, "S_up": 7.65, "SPatS_down": 1., "LP_down": 1., "S_head": 7.65, "SPatS_head": 1., "LP_head": 1.}

    def world(err, spoil=lambda tr: None):
        tr = {}
        for a, d in d0.items():
            for s in SEEDS:
                e = err(a, d) * np.exp(0.02 * rng.normal())
                tr.setdefault(a, {})[s] = {k: {"val": {"med_r": e}, "D": d} for k in (*MID, T)}
        spoil(tr)
        return read(tr)
    st = world(lambda a, d: d)
    assert all(st["pairs"][p]["mid"]["label"] == "closed" and st["pairs"][p]["mid"]["resolved"] for p in Q), st
    assert st["pairs"]["c"]["end"]["label"] is None and st["edge"]["end"]["label"] is None
    assert st["edge"]["mid"]["label"] and abs(np.log(st["edge"]["mid"]["h"])) < 0.05
    assert st["conclusions"]["mid"]["scratch"] == "the step sets the error" and st["conclusions"]["mid"]["through the output layer"], st["conclusions"]
    no = world(lambda a, d: d0[base(a)])
    assert all(no["pairs"][p][r]["label"] == "open" for p in "abdf" for r in ("mid", "end")), no
    assert no["edge"]["mid"]["label"] == "survives" and st["missing"] == ["LP_f64", "SPatS_f64"] and st["held_back"] == ["S_f64"]
    assert no["conclusions"]["mid"]["scratch"] == "it does not"
    d0["S_up"] = 3.
    assert world(lambda a, d: d)["pairs"]["a"]["mid"]["label"] == "step not matched"
    assert label(0.5, 1.05, 10)["label"] == "overshoots" and not label(1.7, 1.3, 10)["resolved"]
    d0["S_up"] = 7.65
    # a diverged run (trajectory.py's nonfinite row), a NaN median, a run without its outputs-only read
    for row in ({"nonfinite": True}, {"val": {"med_r": float("nan")}, "D": 1.}):
        x = world(lambda a, d: d, lambda tr: tr["S_up"][43].update({28661: row}))
        assert x["pairs"]["a"]["mid"]["label"].startswith("no label") and x["lost"] == [{"arm": "S_up", "seed": 43, "first_step_not_finite_or_unread": 28661}], x["lost"]
    x = world(lambda a, d: d, lambda tr: [r.update(D=None) for a in ("LP_down", "LP_head") for r in tr[a][42].values()])
    assert x["pairs"]["c"]["mid"]["label"] == "no label: step not read" and x["pairs"]["e"]["mid"]["label"] == "closed" and x["edge"]["mid"]["label"] is None
    print("ok")


if __name__ == "__main__":
    self_test() if "--self-test" in sys.argv else main()
