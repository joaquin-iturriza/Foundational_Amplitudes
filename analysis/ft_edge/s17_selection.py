"""ft_edge step 17 Part C (step17_design.txt): why the val_loss_no_reg selection (training.heterosc_select mu_mse: the
validation MSE of the mean in standardized units, every 170 steps) picks checkpoints worse on the median than the final
weights in C, while SR, HR, FZ select their final weights; on the selection's own loss.

From each run's result JSON (sweeps/<sweep>/results/hp<idx>_t8500_*.json: val_mse_curve, val_steps, best_step), read
on CC's login node by --fetch into data/step17_result_jsons.txt. Per run: the selected evaluation's step, its loss over
the final evaluation's (sel/final), the evaluation-to-evaluation noise of the loss where the schedule has flattened: the
median |ln(L_i / L_{i-1})| over the evaluations at steps >= TAIL (the cosine lr below 3% of its peak), and flat_from, the
first evaluation from which every later loss is within FLAT of the final one. The design's outcome: the selection is
noise among near-equal losses where 1 - sel/final is below that noise.
Figure ft_edge_s17_selection (step 17's arms): left, L_val(k) / L_val(8500) along the cosine tail; right, the val
median at the selected checkpoint over that of the final weights (best_vs_final.json '17r'); seed geometric mean with
min-max band or bars (D254).
    python3 analysis/ft_edge/s17_selection.py [--fetch] [--claims]   -> data/s17_selection.json, figure
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "step17_result_jsons.txt")
TAIL = 7650   # cosine lr factor 0.5 (1 + cos(pi (7650 - 850) / 7650)) = 0.03 of the peak: the loss's trend has flattened
FLAT = 1.1
# the noise window is not in the design (it says only "evaluation-to-evaluation noise"); chosen after the data, so the
# verdict is given for both windows: from TAIL, and from the design's last trajectory read before the end, step 5830
TAILS = (TAIL, 5830)
CMD = ("for f in sweeps/ftedge_s16_ft_ee_ttbar_nlo/results/hp111[0-3]?_t8500_*.json "
       "sweeps/ftedge_s17_*_ee_ttbar_nlo/results/hp11[3][0-5]?_t8500_*.json; do echo \"FILE $f\"; cat $f; echo; done")


def runs():
    """{idx: (set, arm, seed, run_dir)} for step 16's C, LP, HR, SR and every step-17 run"""
    out = {}
    for st, f in (("s16r", "step16r_runs.json"), ("s17r", "step17r_runs.json")):
        for r in json.load(open(os.path.join(HERE, "data", f))):
            if st == "s17r" or (r["sweep"] == "ftedge_s16_ft_ee_ttbar_nlo" and r["arm"] in ("C", "LP", "HR", "SR")):
                out[r["idx"]] = (st, r["arm"], r["seed"], r["run_dir"])
    return out


def parse():
    blocks = open(RAW).read().split("\nFILE ")[1:]   # the first chunk is site run's echo of the command
    out = {}
    for b in blocks:
        f, j = b.split("\n", 1)
        idx = int(os.path.basename(f)[2:].split("_")[0])
        out[idx] = json.loads(j.strip())
    return out


def read(j, tail=TAIL):
    v, st = np.asarray(j["val_mse_curve"], float), np.asarray(j["val_steps"])
    assert np.isfinite(v).all() and len(v) == len(st)
    i = int(np.argmin(v))
    assert st[i] == j["best_step"], (st[i], j["best_step"])   # the selection is the curve's minimum
    t = st >= tail
    d = np.abs(np.diff(np.log(v[t])))
    return {"best_step": int(st[i]), "final_step": int(st[-1]), "sel": float(v[i]), "final": float(v[-1]),
            "sel_over_final": float(v[i] / v[-1]), "undercut": float(1 - v[i] / v[-1]),
            "tail_noise": float(np.median(d)), "tail_evals": int(t.sum()),
            "flat_from": int(next(a for n, a in enumerate(st) if (v[n:] <= FLAT * v[-1]).all())),
            "tail_within_noise": int((np.abs(np.log(v[t] / v[i])) <= np.median(d)).sum())}


def fig(J, R):
    sys.path.insert(0, HERE)
    import s17_read as S17
    g = lambda x: float(np.exp(np.mean(np.log(x))))
    arms, rec = {}, []
    for a, (lab, c, m) in S17.ARMS.items():
        arms[a] = {"label": lab, "color": c, "marker": m, "ms": 4}
        arms[a + "_b"] = {"label": None, "color": c, "band": True}

    by, selk = {}, {}
    for i, j in J.items():
        if R[i][0] == "s17r":
            st, v = np.asarray(j["val_steps"]), np.asarray(j["val_mse_curve"], float)
            by.setdefault(R[i][1], []).append(dict(zip(st.tolist(), (v / v[-1]).tolist())))
            selk.setdefault(R[i][1], []).append((int(j["best_step"]), float(v[st.tolist().index(int(j["best_step"]))] / v[-1])))
    off = {a: 12.0 * (n - (len(S17.ARMS) - 1) / 2) for n, a in enumerate(S17.ARMS)}   # dodge the arms in k
    for a in S17.ARMS:
        for k in sorted(by[a][0]):
            if k >= TAIL:   # the noise window, where the lr is below 3% of its peak
                v = [d[k] for d in by[a]]
                rec += [{"panel": 0, "arm": a, "x": k, "y": g(v)}, {"panel": 0, "arm": a + "_b", "x": k, "lo": min(v), "hi": max(v)}]
    sel = S17.selection(json.load(open(os.path.join(HERE, "data", "best_vs_final.json")))["17r"])
    for a, (lab, c, m) in S17.ARMS.items():
        arms[a + "_f"] = {"label": None, "color": c, "marker": m, "ms": 4, "open": True, "line": ""}
    for a in S17.ARMS:
        # right: the validation median itself at the selected checkpoint (filled, at the selected step: median over
        # the seeds, bar earliest-latest) and at the final weights (open, at 8500); bars in y lowest-highest seed
        ks = [k for k, _ in selk[a]]
        km = float(np.median(ks))
        for key, x, xe, arm in (("sel", km + off[a], [km - min(ks), max(ks) - km], a), ("final", 8500 + off[a], None, a + "_f")):
            v = [d[key] for d in sel[a].values()]
            m = g(v)
            r = {"panel": 1, "arm": arm, "x": x, "y": m, "yerr": [max(m - min(v), 0.0), max(max(v) - m, 0.0)]}
            rec.append(r | ({"xerr": xe} if xe else {}))
    for a in S17.ARMS:   # the left panel's arms as lines, the right panel's as points
        arms[a]["line"] = "-"
    spec = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_s17_selection", "arms": arms, "records": rec,
            "sharey": False, "ncols": 2, "legend_spare": True, "xscale": "linear",
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "upper left",
            "panels": [{"label": "", "xlabel": "training step $k$", "yscale": "log",
                        "ylabel": r"$L_{\rm val}(k)\,/\,L_{\rm val}(8500)$"},
                       {"label": "", "xlabel": r"checkpoint step $k$", "yscale": "log",
                        "ylabel": r"$\mathrm{med}_{\rm val}|r|$"}]}
    p = os.path.join(HERE, "data", "s17_selection_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools", "plot.py"), p], check=True)


def main():
    if "--fetch" in sys.argv:
        r = subprocess.run(["site", "run", "ccin2p3", "FA", "--", CMD], capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stderr[-500:]
        open(RAW, "w").write(r.stdout)
    J, R = parse(), runs()
    assert set(J) == set(R), (sorted(set(R) - set(J)), sorted(set(J) - set(R)))
    rows = {f"{R[i][0]} {R[i][1]} s{R[i][2]}": {"run_dir": R[i][3], **read(J[i])} for i in sorted(J)}
    res = {"tail_from": TAIL, "flat": FLAT, "runs": rows,
           "noise_rule": {k: r["undercut"] < r["tail_noise"] for k, r in rows.items() if r["best_step"] != r["final_step"]}}
    res["noise_rule_from"] = {str(w): {k: read(J[i], w)["undercut"] < read(J[i], w)["tail_noise"]
                                       for i in sorted(J) for k in [f"{R[i][0]} {R[i][1]} s{R[i][2]}"]
                                       if rows[k]["best_step"] != rows[k]["final_step"]} for w in TAILS}
    json.dump(res, open(os.path.join(HERE, "data", "s17_selection.json"), "w"), indent=1)
    if "--claims" not in sys.argv:
        fig(J, R)
    for k, r in rows.items():
        print(f"{k:16s} best {r['best_step']:5d} sel/final {r['sel_over_final']:.3f} tail noise {r['tail_noise']:.3f} "
              f"within noise of sel {r['tail_within_noise']}/{r['tail_evals']} flat from {r['flat_from']}")


if __name__ == "__main__":
    main()
