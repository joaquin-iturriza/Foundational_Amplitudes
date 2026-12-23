"""sec:kit-final's scalar numbers drawn (kit_benchmark step 35; the words-check of 2026-12-20 found them without a plot):

    python3 analysis/kit_benchmark/final_scalars.py core   # median |ln| on the bulk core and the whole bulk, per network: seed median, lowest to highest seed
    python3 analysis/kit_benchmark/final_scalars.py mse    # <ln(pred/true)^2> in the core and the deepest bin of every limit
    python3 analysis/kit_benchmark/final_scalars.py mc     # |sigma_hat/sigma - 1| per network, seed median, against the MC error
    python3 analysis/kit_benchmark/final_scalars.py curves # training curves of the t t~ factor runs with hard points
    python3 analysis/kit_benchmark/final_scalars.py ycut   # sigma_hat/sigma against y_cut and per limit class, seed medians

Values come from tools/kit_zoom.py's collections (read through seed_bars.py) and tools/kit_mc_test.py's JSON; each writes a tools/plot.py "rows" spec under figs/rerun_final/scalars/ and draws it.
Arm sets follow D859/D864/D868: the final setup (t t~ one loop on V/B and V/B-U only), LLoCa + Maitre factor, the MLP."""
import json, os, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seed_bars import RF, TT, UUG, UUGG, deep, load, rows, seed_values  # noqa: E402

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
    REG = {UUG: [("core", "core"), ("coll_y", r"$q\,g$ collinear"), ("soft_x", "soft")],
           UUGG: [("core", "core"), ("coll_gg_y", r"$g\,g$ collinear"), ("coll_qg_y", r"$q\,g$ collinear"), ("soft_x", "soft")],
           TT: [("core", "core"), ("threshold_beta", "threshold"), ("sudakov_sqrts", r"$44.7$ TeV")]}
    P = {UUG: r"$u\bar ug$", UUGG: r"$u\bar ugg$", TT: r"$t\bar t$"}
    panels = [("from scratch", {UUG: ("slimR_A", "factor_A"), UUGG: ("slimR_A", "factor_A"), TT: ("VBU_A", "factor_A")}),
              ("+hard", {UUG: ("slimR_B", "factor_B"), UUGG: ("slimR_B", "factor_B"), TT: ("VBU_B", "factor_B_43_44")}),
              ("fine-tuned", {UUG: ("slimR_A", None, "slim_ft"), TT: ("VBU_A", None, "VBU_ft")})]
    recs = []
    for i, (_, prot) in enumerate(panels):
        for p, ks in prot.items():
            for reg, name in REG[p]:
                for a, k in zip(("final", "factor", "ft"), ks):
                    if k:
                        v = deep(V[p][k][reg], reg); m = float(np.median(v))
                        recs.append({"panel": i, "row": f"{P[p]} {name}", "arm": a, "x": m, "xerr": [m - min(v), max(v) - m]})
                if i == 1 and p == TT:
                    recs.append({"panel": i, "row": f"{P[p]} {name}", "arm": "factor42", "x": deep(V[p]["factor_B"][reg], reg)[0], "xerr": [0, 0]})
    draw({"kind": "rows", "records": recs,
          "arms": {"final": {**ARMS["R"], "label": "final setup"}, "factor": ARMS["factor"], "factor42": ARMS["factor42"],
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


def curves():
    """mu MSE against the step of the three +hard runs of LLoCa + Maitre factor on one-loop t t~ (step 34a: seed 42
    blew up by tools/kit_curves.py's rule, validation and training both above 5x their minima and never back)"""
    d = load(RF + "kit_curves_seeds34.json")
    recs, arms = [], {}
    for s, c in ((42, "vermillion"), (43, "blue"), (44, "orange")):
        e = d[f"kit_B_ee_tt_virt_finite_n100000_t3000_a2B_seeds_seed{s}"]
        for q, ln in (("val", "-"), ("train", "--")):
            arms[f"{q}{s}"] = {"label": f"seed {s}, " + {"val": "validation", "train": "training"}[q], "color": c, "marker": None, "line": ln}
            recs += [{"arm": f"{q}{s}", "x": float(x), "y": float(y)} for x, y in zip(e["steps"], e[q])]
    draw({"kind": "metric", "records": recs, "arms": arms, "xlabel": r"$t$ [steps]", "ylabel": r"$\langle(\mu-T)^2\rangle$", "yscale": "log",
          "process": ROWS["ee_tt_virt_finite"], "process_loc": "lower left", "legend": "upper right", "legend_pt": "min",
          "h_mult": 1.5, "fit_top": True, "fit_pad": 0.06}, "tt_factor_hard_curves")


def ycut():
    """u u~ g g: sigma_hat/sigma - 1 against y_cut, and sigma_hat/sigma per limit class at y_cut = 1e-4. From scratch: the
    three seeds' median, lowest to highest; +hard: one run (seed 42); the MLP's three seeds; KIT's own numbers beside.
    Prints every median, lowest and highest seed keyed <arm>.<y_cut>[.<class>] for % claim lines."""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from kit_mc_madgraph import BAKAR_BIAS, BAKAR_CLASS, CLASS_SYM, YCUT_CLASSES
    G = "kit_{}_ee_uugg_me2_n100000_t{}_{}"
    R, F, M = ({k: ARMS[a][k] for k in ("color", "marker", "label")} for a in ("R", "factor", "mlp"))
    BULK = {"line": "--", "open": True}
    # arm: (run names, style, x offset in the class figure)
    runs = {"R_hard": ([G.format("B", 3000, "final_slimB")], R, -0.24), "R": ([G.format("A", 1831, f"final_slim_seeds_seed{s}") for s in (42, 43, 44)], {**R, **BULK}, -0.12),
            "factor_hard": ([G.format("B", 3000, "a2B")], F, 0), "factor": ([G.format("A", 1831, f"hpo_asym_cont_seeds_seed{s}") for s in (42, 43, 44)], {**F, **BULK}, 0.12),
            "mlp": ([G.format("A", 14400, f"mlpmlp_s{s}") for s in (0, 1, 2)], {**M, **BULK}, 0.24)}
    ys, out, bias, cls = (1e-4, 1e-3, 1e-2), {}, [], []
    J = {y: {**load(f"mc_ycut/kit_mc_ycut1e-{k}.json"), **load(f"{RF}kit_mc_ycut1e-{k}_seeds34.json")} for y, k in zip(ys, (4, 3, 2))}

    def rec(recs, arm, x, v, name):
        m = float(np.median(v))
        recs.append({"arm": arm, "x": x, "y": m, "yerr": [m - min(v), max(v) - m]})
        out[name] = {"med": m, "lo": min(v), "hi": max(v), "n": len(v)}

    cl = [c for c in YCUT_CLASSES if c in J[1e-4][runs["R"][0][0]]["classes"]]
    for a, (names, _, dx) in runs.items():
        for y in ys:
            assert all(J[y][k]["ycut"] == y for k in names)
            rec(bias, a, y, [J[y][k]["bias"] for k in names], f"{a}.{y:g}")
        for j, c in enumerate(cl):
            rec(cls, a, j + dx, [J[1e-4][k]["classes"][c]["ratio"] for k in names], f"{a}.0.0001." + c.replace(" + ", "_").replace(" ", "_"))
    kit = {"kf": {"color": "orange", "marker": "*", "line": "", "ms": 9, "zorder": 4}, "km": {"color": "grey", "marker": "*", "line": "", "ms": 9, "zorder": 4}}
    for y, f, m in zip((1e-2, 1e-3, 1e-4), BAKAR_BIAS["surr"], BAKAR_BIAS["mlp"]):
        bias += [{"arm": "kf", "x": y * 1.35, "y": f}, {"arm": "km", "x": y * 1.35, "y": m}]
    cls += [{"arm": "kf", "x": j + 0.36, "y": BAKAR_CLASS[c][0], "yerr": BAKAR_CLASS[c][1]} for j, c in enumerate(cl) if c in BAKAR_CLASS]
    keys = {f"k{i}": {**st, "line": "", "key": True} for i, st in enumerate((R, F, {**M, "open": True}))}
    keys["k_kit"] = {"label": "KIT's own numbers", "color": "black", "marker": "*", "line": "", "ms": 9, "key": True}
    tr = lambda line: {"k_hard": {"label": "+hard", "color": "black", "marker": None if line else "s", "line": "-" if line else "", "key": True},
                       "k_bulk": {"label": "from scratch", "color": "black", "marker": None if line else "s", "line": "--" if line else "", "open": not line, "key": True}}
    st = {a: {k: v for k, v in s.items() if k != "label"} for a, (_, s, _) in runs.items()}
    for recs, (lo, hi) in ((bias, (-1.0, 0.15)), (cls, (-1.0, 1.45))):   # the fixed y ranges below: nothing cut off
        for d in recs:
            b, t = np.broadcast_to(d.get("yerr", 0), 2)
            assert lo < d["y"] - b and d["y"] + t < hi, d
    com = {"kind": "metric", "yscale": "linear", "process": ROWS["ee_uugg_me2"], "legend_pt": "min", "h_mult": 1.5}
    draw({**com, "records": bias, "arms": {**keys, **tr(True), **st, **kit}, "xscale": "log", "xlabel": r"$y_{\rm cut}$", "ylabel": r"$\hat\sigma/\sigma-1$",
          "process_loc": "upper right", "legend": "lower right", "hline": {"y": 0, "label": None}, "xlim": [5e-5, 2e-2], "ylim": [-1.0, 0.15]}, "ycut_bias_seeds")
    draw({**com, "records": cls, "arms": {**keys, **tr(False), **{a: {**s, "line": ""} for a, s in st.items()}, "kf": kit["kf"]}, "xscale": "linear", "xticks": list(range(len(cl))),
          "xticklabels": [CLASS_SYM[c] for c in cl], "xlabel": r"unresolved pairs ($s_{ij}/s<0.01$)", "ylabel": r"$\hat\sigma/\sigma$ in the class",
          "process_loc": "upper left", "legend": "lower left", "hline": {"y": 1, "label": None}, "xlim": [-0.6, len(cl) - 0.4], "ylim": [-1.0, 1.45]}, "ycut_classes_seeds")
    print(json.dumps(out))


if __name__ == "__main__":
    {"core": core, "mse": mse, "mc": mc, "curves": curves, "ycut": ycut}[sys.argv[1]]()
