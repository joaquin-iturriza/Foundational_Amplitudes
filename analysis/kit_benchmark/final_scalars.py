"""sec:kit-final's scalar numbers drawn (kit_benchmark step 35; the words-check of 2026-12-20 found them without a plot):

    python3 analysis/kit_benchmark/final_scalars.py core   # median |ln| on the bulk core and the whole bulk, per network
    python3 analysis/kit_benchmark/final_scalars.py mc     # |sigma_hat/sigma - 1| of the final setup against the MC error

Values come from tools/kit_zoom.py versus (its summary line, the same call the text's % src lines make) and
tools/kit_mc_test.py's JSON; each writes a tools/plot.py "rows" spec under figs/rerun_final/scalars/ and draws it.
Arm sets follow D859/D864/D868: the final setup (t t~ one loop on V/B and V/B-U only), LLoCa + Maitre factor, the MLP."""
import json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = "analysis/kit_benchmark/data/"
RF = D + "rerun_final/"
OUT = "analysis/kit_benchmark/figs/rerun_final/scalars/"
ROWS = {"ee_uug_me2": r"$e^+e^-\to u\bar ug$", "ee_uugg_me2": r"$e^+e^-\to u\bar ugg$",
        "ee_tt_virt_finite": r"$e^+e^-\to t\bar t$, one loop"}
ARMS = {"R": {"label": r"slim $R$", "color": "vermillion", "marker": "s"},
        "VBU": {"label": r"slim $V/B-U$", "color": "sky", "marker": "P"},
        "VB": {"label": r"slim $V/B$", "color": "blue", "marker": "o"},
        "factor": {"label": "LLoCa + Maitre factor", "color": "orange", "marker": "D", "dy": 0.15},   # dodged: it sat on slim R at u u~ g +hard core (cold read)
        "mlp": {"label": "MLP, log invariants", "color": "grey", "marker": "v"}}
# (process, [(collection#key, arm)]) per protocol; arm names are ARMS keys
A = [("ee_uug_me2", [(RF + "kit_zoom_final_A.json#final", "R"), (D + "kit_zoom.json#factor", "factor"), (D + "kit_zoom.json#MLP log", "mlp")]),
     ("ee_uugg_me2", [(RF + "kit_zoom_final_A.json#final", "R"), (D + "kit_zoom.json#factor", "factor"), (D + "kit_zoom.json#MLP log", "mlp")]),
     ("ee_tt_virt_finite", [(RF + "kit_zoom_final_ttvirt_loopr.json#vb_minus_U", "VBU"), (RF + "kit_zoom_final_ttvirt_vb.json#final_vb_lr", "VB"),
                            (D + "kit_zoom.json#factor", "factor"), (D + "kit_zoom.json#MLP thr", "mlp")])]
B = [("ee_uug_me2", [(RF + "kit_zoom_final_B.json#B", "R"), (RF + "kit_zoom_maitre_B.json#B", "factor")]),
     ("ee_uugg_me2", [(RF + "kit_zoom_final_B.json#B", "R"), (RF + "kit_zoom_maitre_B.json#B", "factor")]),
     ("ee_tt_virt_finite", [(RF + "kit_zoom_final_ttvirt_loopr_B.json#B_vbsu", "VBU"), (RF + "kit_zoom_final_ttvirt_vb_B.json#B_vb", "VB"),
                            (RF + "kit_zoom_maitre_B_tt.json#B", "factor")])]


def versus(proc, arms):
    """{arm: {"core": v, "bulk": v}} of one process from kit_zoom versus' summary line"""
    cmd = [sys.executable, "tools/kit_zoom.py", "versus", "--tag", "scalars", "--ref", "1", "--figs", ""]
    for src, a in arms:
        f, k = src.split("#", 1)
        cmd += ["--arm", f"{f}#{json.dumps({proc: k})}={a}"]
    out = subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1]
    S = json.loads(out)[proc]
    assert set(S) == {a for _, a in arms}, (proc, set(S))
    return {a: {r: S[a][r]["val"] for r in ("core", "bulk")} for a in S}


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
            V = versus(proc, arms)
            for a, v in V.items():
                recs.append({"panel": i, "row": ROWS[proc], "arm": a, "x": v[reg]})
                summ[f"p{i}.{proc}.{a}"] = v[reg]
    used = {d["arm"] for d in recs}
    draw({"kind": "rows", "records": recs, "arms": {k: v for k, v in ARMS.items() if k in used},
          "panels": [{"label": p[0]} for p in panels], "xscale": "log",
          "xlabel": r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$",
          "row_in": 0.2, "legend": "upper left", "panel_loc": "upper right"}, "core_bulk")
    print(json.dumps(summ))


def mc():
    """both networks were tested on the same 2e5 exact-distribution events (their MC errors are equal, asserted)"""
    recs, err = [], {}
    for f, arm in (("kit_mc_test_final_A.json", "bias"), ("kit_mc_test.json", "bias_factor")):
        for run, r in json.load(open(os.path.join(ROOT, D, f))).items():   # kit_A_<process>_n100000_t1831_<tag>
            row = ROWS[next(p for p in ROWS if run.startswith(f"kit_A_{p}_"))]
            recs.append({"panel": 0, "row": row, "arm": arm, "x": abs(r["bias"])})
            assert err.setdefault(row, r["mc_err"]) == r["mc_err"], (run, "another MC sample")
    recs += [{"panel": 0, "row": row, "arm": "mcerr", "x": e} for row, e in err.items()]
    assert len(recs) == 9, recs
    draw({"kind": "rows", "records": recs,
          "arms": {"bias": {"label": r"slim $R$", "color": "vermillion", "marker": "s"},
                   "bias_factor": {"label": "LLoCa + Maitre factor", "color": "orange", "marker": "D"},
                   "mcerr": {"label": "Monte Carlo error of $\\sigma$", "color": "grey", "marker": "o", "open": True}},
          "panels": [{"label": ""}], "xscale": "log", "xlabel": r"$|\hat\sigma/\sigma-1|$; Monte Carlo error over $\sigma$", "row_in": 0.2, "band": 4}, "mc_bias")
    print(json.dumps(recs))


if __name__ == "__main__":
    {"core": core, "mc": mc}[sys.argv[1]]()
