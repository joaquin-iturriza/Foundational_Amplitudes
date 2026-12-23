"""ft_edge step 31, part C: which step the selection (lowest validation MSE of ln r, read every 170 steps) takes at D_train = 1000, and which validation events
decide it. Written after part C's labels were seen: a description, no label. The four runs from scratch at the target's own standardization, whose two reads differ.
    python3 analysis/ft_edge/s31_select.py fetch   the 44 runs' result jsons and the outputs at step 8500 (job_outputs.sh) -> data/s31_select_{curves.json,last.npz}
    python3 analysis/ft_edge/s31_select.py         -> data/s31_select.json, figs/ft_edge_s31_select.{png,pdf}
"""
import base64, io, json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s31_fig as F  # noqa: E402
import s31_read as R  # noqa: E402

CURVES, LAST = (os.path.join(R.DATA, f"s31_select_{n}") for n in ("curves.json", "last.npz"))
DROP = (0, 1, 5, 10, 20, 50, 100)   # events left out, those with the largest |ln r| at either checkpoint
EDGES = np.array([362, 364, 368, 376, 392, 424, 488, 616, 1000.])   # sqrt(s) bins widening from the range's lower end
gm = F.gm


def site(cmd):
    p = subprocess.run(["site", "run", "ccin2p3", "FA", "--item", "ft_edge", "--", cmd], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-500:]
    return p.stdout.split("\nFILE ")[1:]


def fetch():
    runs = {str(r["idx"]): r for r in json.load(open(R.RUNS))}
    out = {}
    for b in site("for f in sweeps/ftedge_s31_*_ee_ttbar_nlo_d[34]/results/*.json sweeps/ftedge_s31_*_bbx_zz_nlo/results/hp131*.json; do echo; echo \"FILE $f\"; cat $f; done"):
        f, j = b.split("\n", 1)
        r, j = runs[os.path.basename(f)[2:].split("_")[0]], json.loads(j)
        out[f"{r['arm']}|{r['seed']}"] = {"run_dir": r["run_dir"], **{k: j[k] for k in ("best_step", "val_steps", "val_mse_curve")}}
    assert len(out) == len(runs), (len(out), len(runs))
    json.dump(out, open(CURVES, "w"))
    arr = {}
    for b in site("for f in runs/ftedge_s22_outputs/ftedge_s31_scr_ee_ttbar_nlo_d3_trial_*.json.npz; do echo; echo \"FILE $f\"; base64 -w0 $f; echo; done"):
        f, x = b.split("\n", 1)
        z = np.load(io.BytesIO(base64.b64decode(x.split()[0])))
        s = runs[f.split("trial_")[1].split(".")[0]]["seed"]
        arr.update({f"{s}/r": z["z_8500"] - z["y"], f"{s}/y": z["y"]})   # in units of the run's own sigma
    np.savez_compressed(LAST, **arr)
    print(len(out), "curves;", len(arr) // 2, "runs' outputs at step 8500")


def pairs(tr):
    """per seed: ln r on the same 5000 validation events at the selected checkpoint (reread.py) and at step 8500, and their sqrt(s)"""
    z, last = np.load(os.path.join(R.DATA, "reread_s31_ccin2p3.npz")), np.load(LAST)
    out = {}
    for t in json.loads(str(z["_meta"])):
        _, _, D, arm, s = t.split("|")
        if D == "1000" and arm.startswith("S_"):
            s = int(s[1:]); st = tr["S d3"][s][-1]
            lnt, y, e = z[f"{t}/val/lnt"].astype(float), last[f"{s}/y"].astype(float) * st["sigma"], last[f"{s}/r"].astype(float) * st["sigma"]
            # the two reads are in one event order (y is affine in lnt), and the last-step read gives the MSE and median the run stored
            assert abs(np.corrcoef(lnt, y)[0, 1]) > 1 - 1e-6, (s, np.corrcoef(lnt, y))
            assert len(lnt) == len(y) and abs(np.median(np.abs(e)) / st["val"]["med_r"] - 1) < 0.02 and abs((e ** 2).mean() / st["val"]["mse"] - 1) < 0.02, (s, np.median(np.abs(e)), st["val"])
            out[s] = {"sel": z[f"{t}/val/r"].astype(float), "last": e, "q": z[f"{t}/val/sqrts"].astype(float), "lnt": lnt, "y": y}
    return out


def read(C, P):
    out = {"selected_step": {}, "sel_over_last_loss": {}, "drop": {}, "low_sqrts": {}}
    for k, c in ((k.replace(" ", "_"), c) for k, c in C.items()):
        v, st = np.array(c["val_mse_curve"], float), c["val_steps"]
        i = int(v.argmin()); assert st[i] == c["best_step"], k
        out["selected_step"][k], out["sel_over_last_loss"][k] = st[i], float(v[i] / v[-1])
    for s, p in P.items():
        a, b = p["sel"] ** 2, p["last"] ** 2
        o = np.argsort(-np.maximum(a, b))
        out["drop"][s] = {n: {"mse_last_over_sel": float(b[o[n:]].mean() / a[o[n:]].mean())} for n in DROP}
        first = next((n for n in range(len(o) - 1) if b[o[n:]].mean() < a[o[n:]].mean()), None)
        w = p["q"] < EDGES[1]
        out["low_sqrts"][s] = {"n": int(w.sum()), "share_sel": float(a[w].sum() / a.sum()), "share_last": float(b[w].sum() / b.sum())}
        out["drop"][s].update(events_to_reverse=first, med_sel=float(np.median(np.abs(p["sel"]))), med_last=float(np.median(np.abs(p["last"]))),
                              share5_last=float(np.sort(b)[-5:].sum() / b.sum()), share5_sel=float(np.sort(a)[-5:].sum() / a.sum()))
    return out


def fig(C, P, tr):
    A, rec = F.arms(), []
    for a in F.ARM:
        c = [C[f"{a} d3|{s}"] for s in tr[f"{a} d3"]]
        w2 = [tr[f"{a} d3"][s][-1]["sigma"] ** 2 for s in tr[f"{a} d3"]]   # the curve is in units of the run's own width
        for i, k in enumerate(c[0]["val_steps"]):
            F.add(rec, 0, a, k, [x["val_mse_curve"][i] * w for x, w in zip(c, w2)])
        for i, s0 in enumerate(tr[f"{a} d3"][43]):
            if s0["step"] >= c[0]["val_steps"][0]:
                F.add(rec, 1, a, s0["step"], [st[i]["val"]["med_r"] for st in tr[f"{a} d3"].values()])
    A |= {"sel": {"label": "target's own, at the selected step", "color": "vermillion", "marker": "s", "ms": 3.5, "line": "-"}, "selb": {"label": None, "color": "vermillion", "band": True}}
    early = [s for s in P if C[f"S d3|{s}"]["best_step"] < F.T]
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        x = float(np.sqrt((lo - 361) * (hi - 361)))
        for a, n in (("S", "last"), ("sel", "sel")):
            F.add(rec, 2, a, x, [float(np.sqrt((P[s][n][(P[s]["q"] >= lo) & (P[s]["q"] < hi)] ** 2).mean())) for s in early])
    sel = [C[f"S d3|{s}"]["best_step"] for s in early]
    F.plot("select", arms=A, records=rec, process_loc="lower left", panels=[
        {"label": "", "vlines": sel, "xlabel": "training step $k$", "yscale": "log", "ylabel": r"$\mathrm{MSE}_{\rm val}(\ln r)$"},
        {"label": "", "vlines": sel, "xlabel": "training step $k$", "yscale": "log", "ylabel": r"$\mathrm{med}_{\rm val}|\ln r|$"},
        {"label": "", "xlabel": r"$\sqrt{s}-361$ GeV", "yscale": "log", "ylabel": r"$\mathrm{rms}_{\rm val}(\ln r)$"}])


if __name__ == "__main__":
    if sys.argv[1:] == ["fetch"]:
        fetch()
    else:
        tr, _ = R.load()
        C, P = json.load(open(CURVES)), pairs(tr)
        out = read(C, P)
        json.dump(out, open(os.path.join(R.DATA, "s31_select.json"), "w"), indent=1)
        print(json.dumps(out))
        if "--claims" not in sys.argv:
            fig(C, P, tr)
