#!/usr/bin/env python3
"""q qbar -> Z + n g, n = 1..4: LLoCa and L-GATr slim in three measures, for Suprio's group (Joaquin 2026-12-03:
'I want MSE, DELTA which is none of those, and what we use now, as a function of z+1g, 2g, 3g, 4g').

  MSE    their test MSE of the standardised log amplitude, mean((ln|M|^2_pred - ln|M|^2_true)^2) / std_train(ln|M|^2)^2
         (arXiv:2505.20280 App. D.2 eq. 26 standardisation; data/../zng_uq/data/paper_mse.json; benchmark.py mse_std)
  Delta  their experiments/uq/metrics.py: Delta = |M|^2_pred/|M|^2_true - 1 = expm1(ln ratio), summarised by median |Delta|
  ours   median |ln(|M|^2_pred/|M|^2_true)| (D636)

Points: n = 4, the current setup (D747 lr-only searches zng4_{lloca,slim}_lr_defaults, Suprio's uq2 split, 5e5 test
events): each network's trial with the lowest observed validation loss in its driver_state.json, read from its
sigma_stage/preds_test.npz on the site; at n = 1..3 the one-run configs zng<n>_<net>_lr_fixed (data/zng_collab_runs.json)
once finished. Where no current-setup run has finished, the earlier runs are read
from the committed benchmark JSONs (uq split, 1e6 test events): LLoCa the from-scratch Z+ng parent n<=k (k >= n, so no
zero-shot) with the lowest median |ln ratio| at n (zng_joint_benchmark.json); L-GATr slim its only Z+ng run, the n<=3
parent pre_slim3_A0 (zng_ft_benchmark_r3.json).

    python analysis/preproc_settle/zng_collab_metrics.py collect   # n=4 from the sites (CC: a CPU job, call again)
    python analysis/preproc_settle/zng_collab_metrics.py plot      # -> data/zng_collab_{mse,delta,lnratio}.plot.json
    for m in mse delta lnratio; do python tools/plot.py analysis/preproc_settle/data/zng_collab_$m.plot.json; done"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

OUT = os.path.join(HERE, "data", "zng_collab_metrics.json")
JOINT = os.path.join(HERE, "data", "zng_joint_benchmark.json")
SLIMB = os.path.join(HERE, "data", "zng_ft_benchmark_r3.json")
SITE = r'''
import json, os, sys
import numpy as np
out = {}
for run in sys.argv[1:]:
    if run.endswith(".h5"):   # the training events' std of ln|M|^2 (uq2: bulk_train = 1e6 train then 1e5 val)
        import h5py
        with h5py.File(os.path.join(os.environ["DATA_DIR"], run), "r") as f:
            out[run] = {"std_train_ln": float(np.std(np.log(10.0) * f["bulk_train/bulk/log10_me2"][:1000000]))}
        continue
    f = run if run.endswith(".npz") else run + "/sigma_stage/preds_test.npz"   # .npz: an eval-only re-read's predictions
    if not os.path.exists(f):
        continue                                             # not finished: the earlier point stays
    z = np.load(f)
    with np.errstate(all="ignore"):
        q = np.log(z["raw_pred"].ravel() / z["raw_truth"].ravel())   # raw_* are linear |M|^2 (zng4_lr_read check row)
    ok = np.isfinite(q)
    out[run] = {"n": int(q.size), "n_nonfinite": int((~ok).sum()), "median_abs_ln": float(np.median(np.abs(q[ok]))),
                "median_abs_delta": float(np.median(np.abs(np.expm1(q[ok])))), "mse_log": float(np.mean(q[ok] ** 2))}
print("ZNGCOLLAB " + json.dumps(out))
'''
NAME = {"lloca": "LLoCa", "slim": "L-GATr slim"}


def best_d747(net):
    """(site, run dir) of the observed trial with the lowest validation loss of zng4_<net>_lr_defaults."""
    st = json.load(open(os.path.join(ROOT, "sweeps_local", f"zng4_{net}_lr_defaults", "driver_state.json")))
    t = min((t for t in st["trials"].values() if t.get("status") == "observed"), key=lambda t: t["val_loss"])
    sfx = "_r1" if t["site"] == "jeanzay" else ""   # Jean Zay trials ran as requeues (run dirs trial_<hp>_r1)
    return t, t["site"], "runs/zng4_%s_lr_defaults/trial_%04d%s" % (net, t["hp_idx"], sfx)


def earlier():
    """n = 1..3 points from the committed benchmark JSONs (uq split, 1e6 test events)."""
    j, s = json.load(open(JOINT))["runs"], json.load(open(SLIMB))["runs"]
    pts = {"lloca": {}, "slim": {}}
    for n in (1, 2, 3):
        cand = [(v["median_abs_ln"], k) for k, v in j.items() if k.startswith("joint pre_zng") and "affine" not in k
                and k.endswith("|%d" % n) and int(k.split("pre_zng")[1][0]) >= n]
        _, k = min(cand)
        pts["lloca"][n] = dict(j[k], label=k)
        k = "joint pre_slim3_A0_n1000000|%d" % n
        pts["slim"][n] = dict(s[k], label=k)
    return pts


RUNS = os.path.join(HERE, "data", "zng_collab_runs.json")   # n<=3 current-setup runs: {"<net>|<n>": {site, run, rid}}
PROC = {1: "zg", 2: "zgg", 3: "zggg", 4: "zgggg"}


def collect():
    from analysis.common.readers import site_python
    res = earlier()
    cur = {}   # (net, n) -> (site, run dir, extra)
    for net in ("lloca", "slim"):
        t, site, run = best_d747(net)
        cur[(net, 4)] = (site, run, dict(trial_run=t["rid"], lr=t["hp"]["training.lr"], val_loss=t["val_loss"]))
    if os.path.exists(RUNS):
        for k, r in json.load(open(RUNS)).items():
            net, n = k.split("|")
            cur[(net, int(n))] = (r["site"], r.get("preds", r["run"]), dict(trial_run=r["rid"], lr=r["lr"]))
    by_site = {}
    for (net, n), (site, run, _) in cur.items():
        by_site.setdefault(site, set()).update({run, "zng_uq/uq2_%s.h5" % PROC[n]})
    got = {}
    for site, args in by_site.items():
        try:
            for k, v in site_python(SITE, sorted(args), "ZNGCOLLAB", site=site).items():
                got[(site, k)] = v
        except SystemExit as e:   # a CC CPU job pending: the stored points stay, nothing is written (call again)
            print(f"{site}: not read ({str(e)[-200:]}); {OUT} left as it was")
            sys.exit(75)
    for (net, n), (site, run, extra) in cur.items():
        if (site, run) not in got:
            continue
        v, std = got[(site, run)], got[(site, "zng_uq/uq2_%s.h5" % PROC[n])]["std_train_ln"]
        res[net][n] = dict(v, mse_std=v["mse_log"] / std ** 2, std_train_ln=std, label=run, site=site, current=True, **extra)
    json.dump(res, open(OUT, "w"), indent=1)
    show(res)


def show(res):
    for net in ("lloca", "slim"):
        for n in sorted(res[net], key=int):
            v = res[net][n]
            print(f"{NAME[net]:12s} n={n} MSE_std {v['mse_std']:.3g}  med|Delta| {v['median_abs_delta']:.3g}  "
                  f"med|ln ratio| {v['median_abs_ln']:.3g}  ({v['label']})")


MEAS = {"mse": ("mse_std", r"$\langle(\ln|\mathcal{M}|^2_{\rm pred}-\ln|\mathcal{M}|^2_{\rm true})^2\rangle/\sigma^2_{\ln|\mathcal{M}|^2}$"),
        "delta": ("median_abs_delta", r"$\mathrm{med}\,|\,|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true}-1\,|$"),
        "lnratio": ("median_abs_ln", r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$")}


def diverged():
    """{(net, n): step} of the current-setup runs that blew up (zng_collab_runs.json diverged_step): their points are
    their best checkpoint before the blow-up, drawn apart (CLAUDE.md: a run that blows up is listed apart)."""
    runs = json.load(open(RUNS)) if os.path.exists(RUNS) else {}
    return {(k.split("|")[0], int(k.split("|")[1])): r["diverged_step"] for k, r in runs.items() if "diverged_step" in r}


def div_label(net, step):
    return f"{NAME[net]}, diverged"   # the blow-up step goes in the caption (the legend stays inside its box)


def plot():
    """One spec per measure, drawn by tools/plot.py: the measure against n per network, a thin line through n = 1..4,
    open markers for the earlier runs, filled for the current setup."""
    res, div = json.load(open(OUT)), diverged()
    ns = [1, 2, 3, 4]
    for tag, (key, ylab) in MEAS.items():
        recs, arms = [], {}
        for net, col, mk in (("lloca", "vermillion", "o"), ("slim", "blue", "s")):
            d = res[net]
            arms[net] = {"label": None, "color": col, "marker": None, "lw": 1}
            arms[net + "_earlier"] = {"label": NAME[net] + ", earlier", "color": col, "marker": mk, "line": "", "open": True}
            arms[net + "_current"] = {"label": NAME[net] + ", current", "color": col, "marker": mk, "line": ""}
            for n in ns:
                v = d[str(n)][key]
                pt = net + ("_current" if d[str(n)].get("current") else "_earlier")
                if (net, n) in div:
                    pt = net + "_diverged"
                    arms[pt] = {"label": div_label(net, div[(net, n)]), "color": col, "marker": "X", "line": ""}
                recs += [{"arm": net, "x": n, "y": v}, {"arm": pt, "x": n, "y": v}]
        vals = [res[net][n][key] for net in res for n in res[net]]
        fig = os.path.join(HERE, "figs", "zng_collab_" + tag)
        spec = {"kind": "metric", "out": os.path.relpath(fig, ROOT), "arms": arms, "records": recs,
                "xlabel": r"number of gluons $n$", "ylabel": ylab, "yscale": "log", "xticks": ns,
                "ylim": [min(vals) / 3, max(vals) * 1e3],   # the four-entry legend sits above the data
                "legend": "upper left", "process": r"$q\bar q\to Z+ng$", "process_loc": "lower right"}
        p = os.path.join(HERE, "data", "zng_collab_" + tag + ".plot.json")
        json.dump(spec, open(p, "w"), indent=1)
        print(f"python tools/plot.py {os.path.relpath(p, ROOT)}")


def context():
    """median |Delta| against n: the current-setup points beside the earlier LLoCa runs on the uq split (Joaquin
    2026-12-03: "But don't we have a search for learning rate from the previous setup?"): the Adam 1e-3 runs with target
    R (data/zng_collab_metrics_v1.json, earlier points), and zng_uq_benchmark's arms on the mass-dimension target
    (analysis/zng_uq/data/benchmark.json: Adam 1e-3 = Suprio's protocol; MuonAdamW batch 16384 at the lr searched per n;
    Suprio's LLoCa-Transformer). Same MadGraph files and distribution; the uq test events (1e6, files 0-2) differ from
    uq2's (5e5, files 0-1) and the uq runs trained on 5e5 events, uq2 on 1e6."""
    cur, v1 = json.load(open(OUT)), json.load(open(OUT.replace(".json", "_v1.json")))
    bench = json.load(open(os.path.join(ROOT, "analysis", "zng_uq", "data", "benchmark.json")))["runs"]
    arms, recs = {}, []
    sets = [("lloca", "LLoCa, current", "vermillion", "o", False, {int(n): v["median_abs_delta"] for n, v in cur["lloca"].items()}),
            ("slim", "L-GATr slim, current", "blue", "s", False, {int(n): v["median_abs_delta"] for n, v in cur["slim"].items()}),
            ("adamR", r"LLoCa, Adam, $R$", "vermillion", "o", True,
             {int(n): v["median_abs_delta"] for n, v in v1["lloca"].items() if v["label"].startswith("joint")}),
            ("adamD", r"LLoCa, Adam, $\hat s^{4-N}$", "green", "^", True,
             {n: bench[f"from scratch, Suprio's protocol|{n}"]["median_abs_delta"] for n in (1, 2, 3, 4)}),
            ("muonD", r"LLoCa, batch $16384$, $\hat s^{4-N}$", "purple", "v", True,
             {n: bench[f"from scratch, searched HPs|{n}"]["median_abs_delta"] for n in (1, 2, 3, 4)}),
            ("lt", "LLoCa-Transformer", "grey", "D", False, {n: bench[f"LLoCa-Transformer|{n}"]["median_abs_delta"] for n in (1, 2, 3, 4)})]
    div = diverged()
    for k, lab, col, mk, op, pts in sets:
        arms[k] = {"label": lab, "color": col, "marker": mk, "lw": 1, "open": op}
        recs += [{"arm": k, "x": n, "y": y} for n, y in sorted(pts.items())]
        for (net, n), step in div.items():   # the curve keeps its point; a cross over it marks the blow-up
            if k == net:
                arms[k + "_div"] = {"label": div_label(net, step), "color": col, "marker": "X", "line": ""}
                recs.append({"arm": k + "_div", "x": n, "y": pts[n]})
    ys = [r["y"] for r in recs]
    spec = {"kind": "metric", "out": "analysis/preproc_settle/figs/zng_collab_context", "arms": arms, "records": recs,
            "xlabel": r"number of gluons $n$", "ylabel": MEAS["delta"][1], "yscale": "log", "xticks": [1, 2, 3, 4],
            "ylim": [min(ys) / 3, max(ys) * 1e9], "legend": "upper left", "process": r"$q\bar q\to Z+ng$",
            "process_loc": "lower right"}
    pth = os.path.join(HERE, "data", "zng_collab_context.plot.json")
    json.dump(spec, open(pth, "w"), indent=1)
    print(f"python tools/plot.py {os.path.relpath(pth, ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["collect", "plot", "show", "context"])
    a = ap.parse_args().cmd
    {"collect": collect, "plot": plot, "context": context, "show": lambda: show(json.load(open(OUT)))}[a]()
