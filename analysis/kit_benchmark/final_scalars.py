"""sec:kit-final's scalar numbers drawn (kit_benchmark step 35; the words-check of 2026-12-20 found them without a plot):

    python3 analysis/kit_benchmark/final_scalars.py core   # median |ln| on the bulk core and the whole bulk, per network: seed median, lowest to highest seed
    python3 analysis/kit_benchmark/final_scalars.py mc     # |sigma_hat/sigma - 1| per network, seed median, against the MC error
    python3 analysis/kit_benchmark/final_scalars.py curves # training curves of the t t~ factor runs with hard points

Values come from tools/kit_zoom.py's collections (read through seed_bars.py) and tools/kit_mc_test.py's JSON; each writes a tools/plot.py "rows" spec under figs/rerun_final/scalars/ and draws it.
Arm sets follow D859/D864/D868: the final setup (t t~ one loop on V/B and V/B-U only), LLoCa + Maitre factor, the MLP."""
import json, os, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seed_bars import RF, load, rows  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = "analysis/kit_benchmark/data/"
OUT = "analysis/kit_benchmark/figs/rerun_final/scalars/"
ROWS = {"ee_uug_me2": r"$e^+e^-\to u\bar ug$", "ee_uugg_me2": r"$e^+e^-\to u\bar ugg$",
        "ee_tt_virt_finite": r"$e^+e^-\to t\bar t$, one loop"}   # its error is on |V|: the captions say so
ARMS = {"R": {"label": r"slim $R$", "color": "vermillion", "marker": "s", "dy": -0.12},
        "VBU": {"label": r"slim $V/B-U$", "color": "vermillion", "marker": "P", "dy": -0.12},
        "VB": {"label": r"slim $V/B$", "color": "blue", "marker": "o"},
        "factor": {"label": "LLoCa + Maitre factor", "color": "orange", "marker": "D", "dy": 0.22},   # dodged: it sat on slim R at u u~ g +hard core (cold read)
        "mlp": {"label": "MLP, log invariants", "color": "grey", "marker": "v"}}
S34, Z = RF + "kit_zoom_seeds34.json", "kit_zoom.json"
# (process, [(collection, its arm key, arm)]) per protocol; arm names are ARMS keys. Three seeds per arm, V/B one.
A = [("ee_uug_me2", [(S34, "slimR_A", "R"), (S34, "factor_A", "factor"), (Z, "MLP log", "mlp")]),
     ("ee_uugg_me2", [(S34, "slimR_A", "R"), (S34, "factor_A", "factor"), (Z, "MLP log", "mlp")]),
     ("ee_tt_virt_finite", [(S34, "VBU_A", "VBU"), (RF + "kit_zoom_final_ttvirt_vb.json", "final_vb_lr", "VB"), (S34, "factor_A", "factor"),
                            (Z, "MLP thr", "mlp")])]
B = [("ee_uug_me2", [(S34, "slimR_B", "R"), (S34, "factor_B", "factor")]),
     ("ee_uugg_me2", [(S34, "slimR_B", "R"), (S34, "factor_B", "factor")]),
     ("ee_tt_virt_finite", [(S34, "VBU_B", "VBU"), (RF + "kit_zoom_final_ttvirt_vb_B.json", "B_vb", "VB"), (S34, "factor_B", "factor")])]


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
                assert len(v) == (1 if a == "VB" else 3) and np.isfinite(v).all(), (proc, a, v)
                m = float(np.median(v))
                recs.append({"panel": i, "row": ROWS[proc], "arm": a, "x": m, "xerr": [m - float(v.min()), float(v.max()) - m]})
                summ[f"p{i}.{proc}.{a}"] = m
    used = {d["arm"] for d in recs}
    draw({"kind": "rows", "records": recs, "arms": {k: v for k, v in ARMS.items() if k in used},
          "panels": [{"label": p[0]} for p in panels], "xscale": "log",
          "xlabel": r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$",
          "row_in": 0.26, "join": False, "ticks_every": True, "legend": "upper left", "panel_loc": "upper right"}, "core_bulk_seeds")
    print(json.dumps(summ))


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
    print(json.dumps({f"{d['row']}.{d['arm']}": d["x"] for d in recs}))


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


if __name__ == "__main__":
    {"core": core, "mc": mc, "curves": curves}[sys.argv[1]]()
