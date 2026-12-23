"""sec:kit-final's scalar numbers drawn (kit_benchmark step 35; the words-check of 2026-12-20 found them without a plot):

    python3 analysis/kit_benchmark/final_scalars.py core   # median |ln| on the bulk core and the whole bulk, per network: seed median, lowest to highest seed
    python3 analysis/kit_benchmark/final_scalars.py mse    # <ln(pred/true)^2> in the core and the deepest bin of every limit
    python3 analysis/kit_benchmark/final_scalars.py mc     # |sigma_hat/sigma - 1| per network, seed median, against the MC error
    python3 analysis/kit_benchmark/final_scalars.py curves # training curves of the t t~ factor runs with hard points
    python3 analysis/kit_benchmark/final_scalars.py ycut   # sigma_hat/sigma against y_cut and per limit class, seed medians
    python3 analysis/kit_benchmark/final_scalars.py ydelta # histogram of |ln(pred/true)| per limit class at y_cut = 1e-4, seed medians
    python3 analysis/kit_benchmark/final_scalars.py bench  # the benchmark's own scores (its evaluate.py): bias, 99th percentile, weighted error, exponents, azimuth
    python3 analysis/kit_benchmark/final_scalars.py ft     # the tree fine-tunes beside the earlier LLoCa + Maitre fine-tunes
    python3 analysis/kit_benchmark/final_scalars.py eff    # the efficiency of the second unweighting, per process and y_cut
    python3 analysis/kit_benchmark/final_scalars.py madevent  # MadEvent on the network as the integrand: cross section and second unweighting

Values come from tools/kit_zoom.py's collections (read through seed_bars.py) and tools/kit_mc_test.py's JSON; each writes a tools/plot.py "rows" spec under figs/rerun_final/scalars/ and draws it.
Arm sets follow D859/D864/D868: the final setup (t t~ one loop on V/B and V/B-U only), LLoCa + Maitre factor, the MLP."""
import json, os, re, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seed_bars import RF, TT, UUG, UUGG, call, deep, load, rows, seed_values, stat  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = "analysis/kit_benchmark/data/"
OUT = "analysis/kit_benchmark/figs/rerun_final/scalars/"
ROWS = {"ee_uug_me2": r"$e^+e^-\to u\bar ug$", "ee_uugg_me2": r"$e^+e^-\to u\bar ugg$",
        "ee_tt_virt_finite": r"$e^+e^-\to t\bar t$, one loop"}   # its error is on |V|: the captions say so
ARMS = {"R": {"label": r"slim $R$", "color": "vermillion", "marker": "s", "dy": -0.12},
        "VBU": {"label": r"slim $V/B-U$", "color": "vermillion", "marker": "P", "dy": -0.12},
        "VB": {"label": r"slim $V/B$", "color": "blue", "marker": "o"},
        "factor": {"label": "LLoCa + Maitre factor", "color": "orange", "marker": "D", "dy": 0.22},   # dodged: it sat on slim R at u u~ g +hard core (cold read)
        "factor42": {"label": "LLoCa, blown-up seed", "color": "orange", "marker": "X", "dy": 0.22},
        "mlp": {"label": "MLP", "color": "grey", "marker": "v"}}   # its inputs differ on t t~ (also log(s - 4 m_t^2)): the captions say so
S34, Z = RF + "kit_zoom_seeds34.json", "kit_zoom.json"
# (process, [(collection, its arm key, arm)]) per protocol; arm names are ARMS keys. Three seeds per arm, V/B one;
# the t t~ factor network with hard points: seeds 43 and 44, its seed 42 (blown up, step 34a) an arm of its own.
A = [("ee_uug_me2", [(S34, "slimR_A", "R"), (S34, "factor_A", "factor"), (Z, "MLP log", "mlp")]),
     ("ee_uugg_me2", [(S34, "slimR_A", "R"), (S34, "factor_A", "factor"), (Z, "MLP log", "mlp")]),
     ("ee_tt_virt_finite", [(S34, "VBU_A", "VBU"), (RF + "kit_zoom_final_ttvirt_vb.json", "final_vb_lr", "VB"), (S34, "factor_A", "factor"),
                            (Z, "MLP thr", "mlp")])]
B = [("ee_uug_me2", [(S34, "slimR_B", "R"), (S34, "factor_B", "factor")]),
     ("ee_uugg_me2", [(S34, "slimR_B", "R"), (S34, "factor_B", "factor")]),
     ("ee_tt_virt_finite", [(S34, "VBU_B", "VBU"), (RF + "kit_zoom_final_ttvirt_vb_B.json", "B_vb", "VB"), (S34, "factor_B", "factor"), (S34, "factor_B", "factor42")])]


def draw(spec, name):
    os.makedirs(os.path.join(ROOT, OUT), exist_ok=True)
    spec["out"] = OUT + name
    p = os.path.join(ROOT, spec["out"] + ".spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, "tools/plot.py", p], cwd=ROOT, check=True)
    print("SPEC", spec["out"] + ".spec.json")


def core():
    panels = [("scratch, core", A, "core"), ("scratch, whole bulk", A, "bulk"), ("+hard, core", B, "core"), ("+hard, whole bulk", B, "bulk")]
    recs, summ = [], {}
    for i, (_, prot, reg) in enumerate(panels):
        for proc, arms in prot:
            for f, k, a in arms:
                v = np.array(rows(load(f)[proc], k)[reg], float)
                if (proc, k) == ("ee_tt_virt_finite", "factor_B"):
                    v = v[:1] if a == "factor42" else v[1:]
                assert len(v) == {"VB": 1, "factor42": 1}.get(a, 2 if (proc, k) == ("ee_tt_virt_finite", "factor_B") else 3) and np.isfinite(v).all(), (proc, a, v)
                m = float(np.median(v))
                recs.append({"panel": i, "row": ROWS[proc], "arm": a, "x": m, "xerr": [m - float(v.min()), float(v.max()) - m]})
                summ[f"p{i}.{proc}.{a}"] = m
    used = {d["arm"] for d in recs}
    draw({"kind": "rows", "records": recs, "arms": {k: v for k, v in ARMS.items() if k in used},
          "panels": [{"label": p[0]} for p in panels], "xscale": "log",
          "xlabel": r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$",
          "row_in": 0.26, "join": False, "ticks_every": True, "legend": "upper left", "legend_panel": 2, "panel_loc": "upper right"}, "core_bulk_seeds")
    print(json.dumps(summ))


def mse():
    """the mean squared error beside the median: the bulk core and the deepest bin of each limit, seed median with the
    lowest to the highest seed; the t t~ factor network with hard points as in core()"""
    V = seed_values("mse")
    V[UUGG]["slim_ft"] = rows(load(RF + "kit_zoom_kit41.json")[UUGG], "slim_ft", "mse")
    REG = {UUG: [("core", "core"), ("coll_y", r"$q\,g$ collinear"), ("soft_x", "soft")],
           UUGG: [("core", "core"), ("coll_gg_y", r"$g\,g$ collinear"), ("coll_qg_y", r"$q\,g$ collinear"), ("soft_x", "soft")],
           TT: [("core", "core"), ("threshold_beta", "threshold"), ("sudakov_sqrts", r"$44.7$ TeV")]}
    P = {UUG: r"$u\bar ug$", UUGG: r"$u\bar ugg$", TT: r"$t\bar t$"}
    panels = [("from scratch", {UUG: ("slimR_A", "factor_A"), UUGG: ("slimR_A", "factor_A"), TT: ("VBU_A", "factor_A")}),
              ("+hard", {UUG: ("slimR_B", "factor_B"), UUGG: ("slimR_B", "factor_B"), TT: ("VBU_B", "factor_B_43_44")}),
              ("fine-tuned", {UUG: ("slimR_A", None, "slim_ft"), UUGG: ("slimR_A", None, "slim_ft"), TT: ("VBU_A", None, "VBU_ft")})]
    recs = []
    for i, (_, prot) in enumerate(panels):
        for p, ks in prot.items():
            for reg, name in REG[p]:
                for a, k in zip(("final", "factor", "ft"), ks):
                    if k:
                        v = deep(V[p][k][reg], reg); m = float(np.median(v))
                        recs.append({"panel": i, "row": f"{P[p]} {name}", "arm": a, "x": m, "xerr": [m - min(v), max(v) - m]})
                if i == 0:   # the MLP is trained from scratch only
                    v = deep(rows(load("kit_zoom.json")[p], "MLP thr" if p == TT else "MLP log", "mse")[reg], reg); m = float(np.median(v))
                    assert len(v) == 3, (p, v)
                    recs.append({"panel": i, "row": f"{P[p]} {name}", "arm": "mlp", "x": m, "xerr": [m - min(v), max(v) - m]})
                if i < 2 and p == TT:   # V/B, one seed
                    f, k = (("kit_zoom_final_ttvirt_vb.json", "final_vb_lr"), ("kit_zoom_final_ttvirt_vb_B.json", "B_vb"))[i]
                    recs.append({"panel": i, "row": f"{P[p]} {name}", "arm": "VB", "x": deep(rows(load(RF + f)[p], k, "mse")[reg], reg)[0], "xerr": [0, 0]})
                if i == 1 and p == TT:
                    recs.append({"panel": i, "row": f"{P[p]} {name}", "arm": "factor42", "x": deep(V[p]["factor_B"][reg], reg)[0], "xerr": [0, 0]})
    draw({"kind": "rows", "records": recs,
          "arms": {"final": {**ARMS["R"], "label": "final setup"}, "factor": ARMS["factor"], "factor42": ARMS["factor42"], "VB": ARMS["VB"], "mlp": ARMS["mlp"],
                   "ft": {"label": "fine-tuned", "color": "green", "marker": "^", "dy": 0.22}},
          "panels": [{"label": q[0]} for q in panels], "xscale": "log", "xlabel": r"$\langle\log^2(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})\rangle$",
          "row_in": 0.2, "join": False, "ticks_every": True, "legend": "upper left", "legend_panel": 1, "panel_loc": "upper right"}, "mse_seeds")


def mc():
    """|sigma_hat/sigma - 1| of the three seeds of each network (their median, lowest to highest) against the MC error;
    every run was tested on the same 2e5 exact-distribution events of its process (equal MC errors, asserted)"""
    B, err = {}, {}
    for run, r in load(RF + "kit_mc_test_seeds34.json").items():   # kit_A_<process>_n100000_t1831_<tag>_seeds_seed<s>
        p = next(p for p in ROWS if run.startswith(f"kit_A_{p}_"))
        arm = "factor" if "hpo_asym_cont" in run else "VBU" if "vbsu" in run else "R"
        B.setdefault((p, arm), []).append(abs(r["bias"]))
        assert err.setdefault(p, r["mc_err"]) == r["mc_err"], (run, "another MC sample")
    assert len(B) == 6 and all(len(v) == 3 for v in B.values()), B
    recs = []
    for p in ROWS:
        for (q, arm), v in B.items():
            if q == p:
                m = float(np.median(v))
                recs.append({"panel": 0, "row": ROWS[p], "arm": arm, "x": m, "xerr": [m - min(v), max(v) - m]})
        recs.append({"panel": 0, "row": ROWS[p], "arm": "mcerr", "x": err[p]})
    draw({"kind": "rows", "records": recs,
          "arms": {**{k: ARMS[k] for k in ("R", "VBU", "factor")},
                   "mcerr": {"label": r"$\delta_{\rm MC}\sigma/\sigma$, Monte Carlo", "color": "grey", "marker": "o", "open": True}},
          "panels": [{"label": ""}], "xscale": "log", "xlabel": r"$|\hat\sigma/\sigma-1|$, $\delta_{\rm MC}\sigma/\sigma$",
          "row_in": 0.26, "band": 4, "join": False}, "mc_bias_seeds")
    q = {v: k for k, v in ROWS.items()}
    print(json.dumps({f"{q[d['row']]}.{d['arm']}": d["x"] for d in recs}))


def eff():
    """The efficiency of the second unweighting (the benchmark's end-user test): eps2 = <r>/r_max, r = |M|^2/|M_hat|^2 on the network's
    events (reweighted exact ones), r_max its 0.999 quantile; three seeds. Bulk test events, u u~ g g also down to y_cut."""
    recs, out = [], {}
    def add(row, arm, v, pn=0):
        assert len(v) == 3, (row, arm, v)
        m = float(np.median(v)); recs.append({"panel": pn, "row": row, "arm": arm, "x": m, "xerr": [m - min(v), max(v) - m]})
        out[f"{row}.{arm}" + "_hard" * pn] = {"med": m, "lo": min(v), "hi": max(v)}
    G, J = {}, {**load(RF + "kit_mc_test_seeds34.json"), **load(RF + "kit_mc_test_mlp_seeds34.json")}
    for run, r in J.items():
        p = next(p for p in ROWS if run.startswith(f"kit_A_{p}_"))
        G.setdefault((p, "mlp" if "mlpmlp" in run else "factor" if "hpo_asym_cont" in run else "final"), []).append(r["eff_x_q"])
    for p in (UUG, TT, UUGG):   # u u~ g g last: its y_cut rows follow its bulk row
        for (q, a), v in G.items():
            if q == p:
                add(SHORT[p] + ", bulk", a, v)
    for k in (2, 3, 4):
        J = {**load(f"mc_ycut/kit_mc_ycut1e-{k}.json"), **load(f"{RF}kit_mc_ycut1e-{k}_seeds34.json"), **load(f"{RF}kit_mc_ycut1e-{k}_seedsAB34.json")}
        for a, tag, ss, pn in (("final", "A_{}_t1831_final_slim_seeds_seed", (42, 43, 44), 0), ("factor", "A_{}_t1831_hpo_asym_cont_seeds_seed", (42, 43, 44), 0), ("mlp", "A_{}_t14400_mlpmlp_s", (0, 1, 2), 0),
                               ("final", "B_{}_t3000_final_slimB_seeds_seed", (42, 43, 44), 1), ("factor", "B_{}_t3000_a2B_seeds_seed", (42, 43, 44), 1)):
            v = [J[f"kit_{tag.format('ee_uugg_me2_n100000')}{s}"]["eps2"] for s in ss]
            add(rf"{SHORT[UUGG]}, $y_{{\rm cut}}=10^{{-{k}}}$", a, [e["0.999"] if isinstance(e, dict) else e for e in v], pn)
    draw({"kind": "rows", "records": recs, "arms": {"final": {**ARMS["R"], "label": "final setup"}, "factor": ARMS["factor"], "mlp": ARMS["mlp"]}, "panels": [{"label": "from scratch"}, {"label": "+hard"}], "xscale": "linear",
          "xlabel": r"$\epsilon_2=\langle r\rangle/r_{\max}$", "row_in": 0.26, "ticks_every": True, "legend": "upper left", "panel_loc": "upper right", "join": False}, "mc_eff_seeds")
    names = [f"{a}_{b}" for a, b in ((UUG, "bulk"), (TT, "bulk"), (UUGG, "bulk"), (UUGG, "y2"), (UUGG, "y3"), (UUGG, "y4"))]
    order = list(dict.fromkeys(d["row"] for d in recs))
    print(json.dumps({f"{names[order.index(k.rsplit('.', 1)[0])]}.{k.rsplit('.', 1)[1]}": v for k, v in out.items()}))


def madevent():
    """MadEvent on the network as the integrand (kit41_design.txt READ c), the final setup's seed 42 beside the earlier LLoCa + Maitre
    network, one network each. madevent_bias: sigma_hat/sigma - 1 of MadEvent's 1e5 events (filled, its Monte Carlo error) and of the exact
    events reweighted (open). madevent_eff: 1 - the second unweighting's efficiency <r>/r_max against 1 - q, r_max the q quantile of r
    (the last point the maximum). JSON: "sep" the two bias estimates' distance in combined errors."""
    recs, eff, out = [], [], {}
    for p in (UUG, UUGG):
        s = p.removesuffix("_me2")
        for a, f, tag in (("final", RF + f"kit_mc_madgraph_{s}_surr.json", "final_slim_seeds_seed42"), ("factor", f"kit_mc_madgraph_{s}.json", "hpo_asym_cont")):
            J = load(f); run = f"kit_A_{p}_n100000_t1831_{tag}"
            m, x = J[run + "/surrogate_sample"], J[run]
            recs += [{"panel": 0, "row": SHORT[p], "arm": a, "x": m["bias"], "xerr": [m["bias_err"]] * 2},
                     {"panel": 0, "row": SHORT[p], "arm": a + "_x", "x": x["bias"], "xerr": [x["bias_stat"]] * 2}]
            eff += [{"arm": f"{a}_{s}", "x": 1 - float(q) if q != "max" else 1 / m["n"], "y": 1 - m["eps2"][q]} for q in ("0.99", "0.999", "0.9999", "max")]
            out[f"{s}.{a}"] = {"bias": m["bias"], "err": m["bias_err"], "n": m["n"], "reweighted": x["bias"], "sep": abs(m["bias"] - x["bias"]) / float(np.hypot(m["bias_err"], x["bias_stat"])),
                               **{"eps2_" + q.replace("0.", "q"): v for q, v in m["eps2"].items()}}
    N = {"final": ("final setup", ARMS["R"]), "factor": (ARMS["factor"]["label"], ARMS["factor"])}
    st = lambda a, **k: {**{q: N[a][1][q] for q in ("color", "marker")}, **k}
    draw({"kind": "rows", "records": recs, "arms": {**{a + s: st(a, label=N[a][0] if not s else None, open=bool(s), dy=d) for a, s, d in (("final", "", -0.25), ("final", "_x", -0.1), ("factor", "", 0.1), ("factor", "_x", 0.25))},
                                                    "k": {"label": "open: reweighted", "color": "black", "marker": "o", "open": True, "key": True}},
          "panels": [{"label": "", "vlines": [0]}], "xscale": "linear", "xlabel": r"$\hat\sigma/\sigma-1$", "row_in": 0.45, "join": False, "legend": "upper left", "legend_pt": "min", "band": 1.5}, "madevent_bias")
    draw({"kind": "metric", "records": eff, "arms": {f"{a}_{s}": st(a, label=f"{N[a][0]}, {SHORT[p]}", line=l) for p, s, l in ((UUG, "ee_uug", "--"), (UUGG, "ee_uugg", "-")) for a in N},
          "xscale": "log", "xlabel": r"$1-q$", "yscale": "log", "ylabel": r"$1-\epsilon_2=1-\langle r\rangle/r_{\max}$", "legend": "upper right", "legend_pt": "min"}, "madevent_eff")
    print(json.dumps(out))


def curves():
    """mu MSE against the step of the three +hard runs of LLoCa + Maitre factor on one-loop t t~ (step 34a: seed 42
    blew up by tools/kit_curves.py's rule, validation and training both above 5x their minima and never back)"""
    d = load(RF + "kit_curves_seeds34.json")
    recs, arms = [], {}
    for s, c in ((42, "black"), (43, "purple"), (44, "grey")):
        e = d[f"kit_B_ee_tt_virt_finite_n100000_t3000_a2B_seeds_seed{s}"]
        for q, ln in (("val", "-"), ("train", "--")):
            arms[f"{q}{s}"] = {"label": f"seed {s}, " + {"val": "validation", "train": "training"}[q], "color": c, "marker": None, "line": ln}
            recs += [{"arm": f"{q}{s}", "x": float(x), "y": float(y)} for x, y in zip(e["steps"], e[q])]
    draw({"kind": "metric", "records": recs, "arms": arms, "xlabel": r"$t$ [steps]", "ylabel": r"$\langle(\mu-T)^2\rangle$", "yscale": "log",
          "process": ROWS["ee_tt_virt_finite"], "process_loc": "lower left", "legend": "upper right", "legend_pt": "min",
          "h_mult": 1.5, "fit_top": True, "fit_pad": 0.06}, "tt_factor_hard_curves")


def ycut():
    """u u~ g g: sigma_hat/sigma - 1 against y_cut, and sigma_hat/sigma per limit class at y_cut = 1e-4. From scratch and
    +hard: the three seeds' median, lowest to highest; the MLP's three seeds; KIT's own numbers beside.
    Prints every median, lowest and highest seed keyed <arm>.<y_cut>[.<class>] for % claim lines."""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from kit_mc_madgraph import BAKAR_BIAS, BAKAR_CLASS, CLASS_SYM, YCUT_CLASSES
    G = "kit_{}_ee_uugg_me2_n100000_t{}_{}"
    # arm: its run names
    runs = {"final_hard": [G.format("B", 3000, f"final_slimB_seeds_seed{s}") for s in (42, 43, 44)], "final": [G.format("A", 1831, f"final_slim_seeds_seed{s}") for s in (42, 43, 44)],
            "factor_hard": [G.format("B", 3000, f"a2B_seeds_seed{s}") for s in (42, 43, 44)], "factor": [G.format("A", 1831, f"hpo_asym_cont_seeds_seed{s}") for s in (42, 43, 44)],
            "mlp": [G.format("A", 14400, f"mlpmlp_s{s}") for s in (0, 1, 2)]}
    ys, out, bias, cls = (1e-4, 1e-3, 1e-2), {}, [], []
    J = {y: {**load(f"mc_ycut/kit_mc_ycut1e-{k}.json"), **load(f"{RF}kit_mc_ycut1e-{k}_seedsAB34.json")} for y, k in zip(ys, (4, 3, 2))}

    def rec(recs, arm, x, v, name):
        m = float(np.median(v))
        recs.append({"arm": arm, "x": x, "y": m, "yerr": [m - min(v), max(v) - m]})
        out[re.sub("^final", "R", name)] = {"med": m, "lo": min(v), "hi": max(v), "n": len(v)}

    cl = [c for c in YCUT_CLASSES if c in J[1e-4][runs["final"][0]]["classes"]]
    for a, names in runs.items():
        for y in ys:
            assert all(J[y][k]["ycut"] == y for k in names)
            rec(bias, a, y, [J[y][k]["bias"] for k in names], f"{a}.{y:g}")
        for j, c in enumerate(cl):
            rec(cls, a, j, [J[1e-4][k]["classes"][c]["ratio"] for k in names], f"{a}.0.0001." + c.replace(" + ", "_").replace(" ", "_"))
    for y, f, m in zip((1e-2, 1e-3, 1e-4), BAKAR_BIAS["surr"], BAKAR_BIAS["mlp"]):
        bias += [{"arm": "kf", "x": y, "y": f}, {"arm": "km", "x": y, "y": m}]
    cls += [{"arm": "kf", "x": j, "y": BAKAR_CLASS[c][0], "yerr": BAKAR_CLASS[c][1]} for j, c in enumerate(cl) if c in BAKAR_CLASS]
    # rows: every value at its own x, the networks apart only vertically (D866); KIT's factor numbers are its test of our earlier from-scratch run
    arms = {"final": {**ARMS["R"], "label": "final setup"}, "factor": ARMS["factor"], "mlp": ARMS["mlp"],
            "kf": {"label": "LLoCa, KIT's test", "color": "black", "marker": "*", "dy": 0.22}, "km": {"label": "MLP, KIT's test", "color": "blue", "marker": "*"}}
    def rowfig(recs, row, xl, name):
        recs = [{"panel": int(d["arm"].endswith("_hard")), "row": row(d["x"]), "arm": d["arm"].replace("_hard", ""), "x": d["y"], "xerr": [float(v) for v in np.broadcast_to(d.get("yerr", 0), 2)]} for d in recs]
        draw({"kind": "rows", "records": recs, "arms": {a: v for a, v in arms.items() if a in {d["arm"] for d in recs}}, "panels": [{"label": "from scratch"}, {"label": "+hard"}], "xscale": "linear", "xlabel": xl,
              "row_in": 0.26, "join": False, "ticks_every": True, "legend": "upper left", "panel_loc": "upper right"}, name)
    rowfig(sorted(bias, key=lambda d: -d["x"]), lambda y: rf"$y_{{\rm cut}}=10^{{{round(np.log10(y))}}}$", r"$\hat\sigma/\sigma-1$", "ycut_bias_seeds")
    rowfig(cls, lambda j: CLASS_SYM[cl[j]], r"$\hat\sigma/\sigma$ in the class", "ycut_classes_seeds")
    print(json.dumps(out))


def ydelta():
    """u u~ g g at y_cut = 1e-4: the histogram of |Delta| = |ln(|M_hat|^2/|M|^2)| per limit class on a log axis (Joaquin 2026-12-07:
    "I don't understand why Bakar 3 isn't a histogram", "use the absolute value of the delta and plot in a logscale"), each bin the
    median of the three seeds' own normalised histograms, band lowest to highest. No LLoCa: D864 names these histograms.
    Prints per arm and class the median |Delta| of each seed (interpolated in its 0.1-decade bin): seed median, lowest, highest."""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from kit_mc_madgraph import YCUT_CLASSES
    G = "kit_{}_ee_uugg_me2_n100000_t{}_{}"
    runs = {"final_hard": [G.format("B", 3000, f"final_slimB_seeds_seed{s}") for s in (42, 43, 44)],
            "final": [G.format("A", 1831, f"final_slim_seeds_seed{s}") for s in (42, 43, 44)],
            "mlp": [G.format("A", 14400, f"mlpmlp_s{s}") for s in (0, 1, 2)]}
    J = {**load("mc_ycut/kit_mc_ycut1e-4.json"), **load(f"{RF}kit_mc_ycut1e-4_seedsAB34.json")}
    LO, HI = -50, 6   # 0.1-decade bins drawn, 1e-5 to 4: the events below go into the first bin (the caption says so), none lie above
    recs, out = [], {}
    for j, c in enumerate(YCUT_CLASSES):
        for a, names in runs.items():
            hs, med = [], []
            for k in names:
                e = J[k]["classes"][c]; h = e["absdelta"]
                assert J[k]["ycut"] == 1e-4 and h["w"] == 0.1 and h["zero"] == 0 and sum(h["counts"]) == e["n"], (k, c)
                n, b = np.array(h["counts"], float), h["k0"] + np.arange(len(h["counts"]))
                assert b[n > 0].max() < HI, (k, c)
                y = np.zeros(HI - LO); np.add.at(y, np.clip(b, LO, HI - 1) - LO, n)
                hs.append(y / n.sum() / 0.1)
                cum = np.cumsum(n) / n.sum(); i = int(np.searchsorted(cum, 0.5))
                med.append(10 ** (0.1 * (b[i] + (0.5 - (cum[i] - n[i] / n.sum())) / (n[i] / n.sum()))))
            out[f"{a}.{c.replace(' + ', '_').replace(' ', '_')}"] = {"med": float(np.median(med)), "lo": min(med), "hi": max(med), "share": J[names[0]]["classes"][c]["share"]}
            m, lo, hi = np.median(hs, 0), np.min(hs, 0), np.max(hs, 0)
            x = 10 ** (0.1 * np.arange(LO, HI + 1))
            recs += [{"panel": j, "arm": a, "x": float(x[i]), "y": float(m[min(i, len(m) - 1)])} for i in range(len(x))]
            recs += [{"panel": j, "arm": a + "_b", "x": float(x[i + d]), "lo": float(lo[i]), "hi": float(hi[i]), "y": float(m[i])} for i in range(len(m)) for d in (0, 1)]
    st = {"final_hard": {"label": "final setup, +hard", "color": "vermillion", "line": "-"}, "final": {"label": "final setup, from scratch", "color": "blue", "line": "-"},
          "mlp": {"label": "MLP on log invariants,\nfrom scratch", "color": "grey", "line": "-"}}
    draw({"kind": "panels", "records": recs, "arms": {**{a + "_b": {"color": v["color"], "band": True, "marker": None} for a, v in st.items()}, **{a: {**v, "step": True, "marker": None} for a, v in st.items()}},
          "panels": [{"label": {"bulk": "bulk (training region)"}.get(c, c), **({} if i + 3 >= len(YCUT_CLASSES) else {"xlabel": ""})} for i, c in enumerate(YCUT_CLASSES)], "ylim": [0, 1.8], "ncols": 3, "legend_spare": True, "panel_loc": "upper left", "xscale": "log", "yscale": "linear",
          "xlabel": r"$|\Delta|=|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$", "ylabel": r"$\frac{1}{N}\,dN/d\log_{10}|\Delta|$"}, "ycut_absdelta_seeds")
    print(json.dumps(out))


# the bulk test set and the benchmark's deepest stratum of each limit: {process: [(stratum, row label)]}
DEEP = {UUG: [("bulk", "bulk"), ("coll_y_1e-07_1e-06", r"$q\,g$ collinear"), ("soft_x_1e-07_1e-06", "soft")],
        UUGG: [("bulk", "bulk"), ("coll_gg_y_1e-07_1e-06", r"$g\,g$ collinear"), ("coll_qg_y_1e-07_1e-06", r"$q\,g$ collinear"), ("soft_x_1e-07_1e-06", "soft")],
        TT: [("bulk", "bulk"), ("threshold_beta_0.0001_0.001", "threshold"), ("sudakov_sqrts_15000_50000", r"$15$-$50$ TeV")]}
SHORT = {UUG: r"$u\bar ug$", UUGG: r"$u\bar ugg$", TT: r"$t\bar t$"}


def bench():
    """The benchmark's own scores of every seed (kit_result.json, its evaluate.py; log10 throughout), seed median with the
    lowest to the highest seed, and seed_bars.py's better/worse rule on each (applied after the data were seen)."""
    J, runs = load(RF + "kit_result_seeds34.json")["runs"], load(RF + "runs_seeds34.json")
    SETS = {}   # (panel, process, arm) -> the runs' scores
    for p in DEEP:
        slim = "VBU" if p == TT else "slimR"
        for i, m in enumerate("AB"):
            for a, k in (("final", f"{slim}_{m}"), ("factor", f"factor_{m}")):
                SETS[i, p, a] = [J[os.path.basename(r)] for r in runs[p][k]]
        SETS[1, p, "factor"], b = (SETS[1, p, "factor"][1:], SETS[1, p, "factor"][:1]) if p == TT else (SETS[1, p, "factor"], None)
        if b:   # its seed 42 blew up (step 34a): an arm of its own, as in core()
            SETS[1, p, "factor42"] = b
        SETS[0, p, "mlp"] = [J[f"kit_A_{p}_n100000_t14400_mlpmlp_s{s}"] for s in range(3)]

    def strat(r, st, k):
        v, = [x[k] for n, x in r["strata"].items() if n.split("/")[1] == st]
        return v

    M, P = r"|\mathcal{M}|^2_{\rm pred}", r"|\mathcal{M}|^2_{\rm true}"
    FIG = {"bias": (lambda r, st: abs(strat(r, st, "bias")), rf"$|\langle\log_{{10}}({M}/{P})\rangle|$"),
           "p99": (lambda r, st: strat(r, st, "p99_abs"), rf"$Q_{{0.99}}\,|\log_{{10}}({M}/{P})|$"),
           "weighted": (lambda r, st: strat(r, st, "me2_weighted_rel_err"), rf"$\sum|{M}-{P}|\,/\,\sum{P}$"),
           "exponent": (lambda r, st: abs(r["slopes"][st]["pred"] - r["slopes"][st]["truth"]), r"$|p_{\rm pred}-p_{\rm true}|$")}
    arms = {"final": {**ARMS["R"], "label": "final setup"}, **{k: ARMS[k] for k in ("factor", "factor42", "mlp")}}
    out = {}
    for name, (f, xl) in FIG.items():
        recs = []
        for (i, p, a), rs in SETS.items():
            reg = DEEP[p]
            if name == "exponent":   # one fit per limit; evaluate.py fits none in sqrt(s)
                reg = [(n, next(lab for st, lab in DEEP[p] if st.startswith(n.split("/")[0]))) for n in rs[0]["slopes"]]
            for st, lab in reg:
                v = [f(r, st) for r in rs]
                assert len(v) == {"factor42": 1}.get(a, 2 if (i, p, a) == (1, TT, "factor") else 3), (name, i, p, a, len(v))
                s = stat(v); m = s["med"]
                recs.append({"panel": i, "row": f"{SHORT[p]} {lab}", "arm": a, "x": m, "xerr": [m - min(v), max(v) - m]})
                out[f"{name}.{'AB'[i]}.{p}.{a}.{st.split('/')[0]}"] = s
        draw({"kind": "rows", "records": recs, "arms": arms, "panels": [{"label": "from scratch"}, {"label": "+hard"}], "xscale": "log", "xlabel": xl,
              "row_in": 0.2, "join": False, "ticks_every": True, "legend": "upper left", "legend_panel": 1, "panel_loc": "upper right"}, f"bench_{name}_seeds")
    for k in [k for k in out if ".final." in k]:
        c = out[k.replace(".final.", ".vs.")] = call(out[k], out[k.replace(".final.", ".factor.")])
        print(f"CALL  {k.replace('.final', ''):58s} R {c['R']:8.3g}  bar {c['bar']:6.3g}  {c['call']}")
    for m in "AB":   # the calls over the four scores' rows
        cs = [v["call"] for k, v in out.items() if f".{m}." in k and ".vs." in k]
        out[f"calls.{m}"] = {k: cs.count(c) for k, c in (("better", "better"), ("inside", "inside the bar"), ("worse", "worse"))}
    # the same rule on every stratum of the limits, and the two scores that turn worse drawn per stratum
    ALL = SETS[1, TT, "factor42"] + SETS[1, TT, "factor"]   # B_with42: the blown-up seed counted, as seed_bars.py gives every call with and without it
    for m, i in (("A", 0), ("B", 1), ("B_with42", 1)):
        fac = lambda p: ALL if (m, p) == ("B_with42", TT) else SETS[i, p, "factor"]
        n = out[f"strata.{m}"] = {"better": 0, "inside": 0, "worse": 0}
        for p in DEEP:
            for st in sorted({x.split("/")[1] for x in SETS[i, p, "final"][0]["strata"]} - {"bulk"}):
                if st.startswith("azimuth"):
                    continue
                for name in ("bias", "p99", "weighted"):
                    c = call(*(stat([FIG[name][0](r, st) for r in rs]) for rs in (SETS[i, p, "final"], fac(p))))
                    n["inside" if c["call"].startswith("inside") else c["call"]] += 1
                    if c["call"] == "worse":
                        print(f"WORSE {name}.{m}.{p}.{st}  R {c['R']:.3g}  bar {c['bar']:.3g}")
    lab = {"final": ("a0", "a1"), "factor": ("a2", "a3"), "mlp": (None, "a4")}
    for name in ("bias", "p99"):
        recs = []
        for a, keys in lab.items():
            for i, k in ((1, keys[0]), (0, keys[1])):
                for st in sorted({x.split("/")[1] for x in SETS[0, UUGG, "final"][0]["strata"]}) if k else ():
                    if st.startswith("coll_qg_y"):
                        v = [FIG[name][0](r, st) for r in SETS[i, UUGG, a]]; z = stat(v); lo, hi = map(float, st.split("_")[-2:])
                        recs.append({"arm": k, "x": (lo * hi) ** 0.5, "y": z["med"], "yerr": [z["med"] - min(v), max(v) - z["med"]]})
        R, F, L = ({k: ARMS[a][k] for k in ("color", "marker", "label")} for a in ("R", "factor", "mlp"))
        nl, bk = lambda d: {k: v for k, v in d.items() if k != "label"}, {"line": "--", "open": True}
        draw({"kind": "metric", "records": recs, "arms": {
                "k0": {**R, "label": "final setup", "line": "", "key": True}, "k1": {**F, "line": "", "key": True}, "k2": {**L, "open": True, "line": "", "key": True},
                "k_hard": {"label": "+hard", "color": "black", "marker": None, "key": True}, "k_bulk": {"label": "from scratch", "color": "black", "marker": None, "line": "--", "key": True},
                "a0": nl(R), "a1": {**nl(R), **bk}, "a2": nl(F), "a3": {**nl(F), **bk}, "a4": {**nl(L), **bk}},
              "xscale": "log", "yscale": "log", "xlabel": r"$y=s_{qg}/s$", "ylabel": FIG[name][1], "process": ROWS[UUGG], "process_loc": "lower left",
              "legend": "upper left", "legend_pt": "min", "h_mult": 1.5, "fit_top": True, "fit_pad": 0.06}, f"bench_{name}_qg_strata")
    # the azimuth of g -> g g: rms over events of h = 2 <log10|M|^2 cos 2phi>_phi, truth's, and that of h_pred - h_true
    recs, ys = [], ("0.001", "1e-05", "1e-07")
    for y in ys:
        for arm, i, a in (("a0", 1, "final"), ("a1", 0, "final"), ("a2", 1, "factor"), ("a3", 0, "factor"), ("a4", 0, "mlp")):
            v = [strat(r, f"azimuth_gg_y_{y}", "cos2phi_rms_error") for r in SETS[i, UUGG, a]]
            s = out[f"azimuth.{'AB'[i]}.{a}.{y}"] = stat(v)
            recs.append({"arm": arm, "x": float(y), "y": s["med"], "yerr": [s["med"] - min(v), max(v) - s["med"]]})
        t = {strat(r, f"azimuth_gg_y_{y}", "cos2phi_rms_truth") for i in (0, 1) for r in SETS[i, UUGG, "final"]}
        assert max(t) / min(t) - 1 < 1e-9, t
        out[f"azimuth.truth.{y}"] = max(t); recs.append({"arm": "t", "x": float(y), "y": max(t)})
    for y in ys:
        for m in "AB":
            c = out[f"azimuth.{m}.vs.{y}"] = call(out[f"azimuth.{m}.final.{y}"], out[f"azimuth.{m}.factor.{y}"])
            print(f"CALL  azimuth.{m}.{y:47s} R {c['R']:8.3g}  bar {c['bar']:6.3g}  {c['call']}")
    R, F, L = ({k: ARMS[a][k] for k in ("color", "marker", "label")} for a in ("R", "factor", "mlp"))
    BK, nol = {"line": "--", "open": True}, lambda d: {k: v for k, v in d.items() if k != "label"}
    draw({"kind": "metric", "records": recs,
          "arms": {"t": {"label": r"rms $h_{\rm true}$", "color": "black", "marker": None, "line": ":"},
                   "k0": {**R, "label": "final setup", "line": "", "key": True}, "k1": {**F, "line": "", "key": True}, "k2": {**L, "open": True, "line": "", "key": True},
                   "k_hard": {"label": "+hard", "color": "black", "marker": None, "key": True},
                   "k_bulk": {"label": "from scratch", "color": "black", "marker": None, "line": "--", "key": True},
                   "a0": nol(R), "a1": {**nol(R), **BK}, "a2": nol(F), "a3": {**nol(F), **BK}, "a4": {**nol(L), **BK}},
          "xscale": "log", "yscale": "log", "xlabel": r"$y=s_{gg}/s$", "ylabel": r"rms $(h_{\rm pred}-h_{\rm true})$", "process": ROWS[UUGG], "process_loc": "lower left",
          "legend": "upper left", "legend_pt": "min", "h_mult": 1.5, "fit_top": True, "fit_pad": 0.06}, "bench_azimuth_seeds")
    print(json.dumps(out))


def ft():
    """median |ln| of the tree fine-tunes from a pretraining without q qbar g processes: the final setup's and the earlier
    LLoCa + Maitre one (the best trial of its search, one run), each beside its own network from scratch. t t~ is left
    out (D859). Three seeds per arm but for the LLoCa fine-tunes, one run each."""
    V, Q = seed_values(), load(RF + "kit_zoom_refs_maitre.json")
    V[UUGG]["slim_ft"] = rows(load(RF + "kit_zoom_kit41.json")[UUGG], "slim_ft")
    REG = {UUG: [("core", "core"), ("coll_y", r"$q\,g$ collinear"), ("soft_x", "soft")],
           UUGG: [("core", "core"), ("coll_gg_y", r"$g\,g$ collinear"), ("coll_qg_y", r"$q\,g$ collinear"), ("soft_x", "soft")]}
    recs, out = [], {}
    for i, (new, old) in enumerate((("ft", "ft_heldout_maitre"), ("scratch", None))):
        for p, regs in REG.items():
            for reg, lab in regs:
                for a, blk in (("final", V[p]["slim_ft"] if i == 0 else V[p]["slimR_A"]),
                               ("factor", rows(Q[p], old) if old else V[p]["factor_A"])):
                    s = stat(deep(blk[reg], reg)); m = s["med"]
                    out[f"{new}.{p}.{a}.{reg}"] = s
                    recs.append({"panel": i, "row": f"{SHORT[p]} {lab}", "arm": a, "x": m, "xerr": [m - min(s["seeds"]), max(s["seeds"]) - m]})
    draw({"kind": "rows", "records": recs, "arms": {"final": {**ARMS["R"], "label": "final setup"}, "factor": ARMS["factor"]},
          "panels": [{"label": "fine-tuned"}, {"label": "from scratch"}], "xscale": "log", "xlabel": r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$",
          "row_in": 0.2, "join": False, "ticks_every": True, "legend": "upper left", "legend_panel": 0, "panel_loc": "upper right"}, "ft_maitre_seeds")
    print(json.dumps(out))


if __name__ == "__main__":
    {"core": core, "mse": mse, "mc": mc, "curves": curves, "ycut": ycut, "ydelta": ydelta, "bench": bench, "ft": ft, "eff": eff, "madevent": madevent}[sys.argv[1]]()
