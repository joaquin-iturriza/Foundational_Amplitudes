"""ft_edge step 22, step [19] (words-check 2026-12-23): the single-event errors at the last step k = T = 34000 on the 5000 validation
events, for step 21's runs, from the outputs job_outputs.sh kept on CC (runs/ftedge_s22_outputs/*.npz, FA-ccin2p3-952646ac):
which events carry the squared error where the median and the MSE disagree. Descriptive, after the data.
    on CC:   python3 analysis/ft_edge/laststep.py dump       prints one base64 line (r and ln(V/B) per run)
    locally: site run ccin2p3 FA --item ft_edge -- '...dump' | python3 analysis/ft_edge/laststep.py save   -> data/s21_laststep.npz
             python3 analysis/ft_edge/laststep.py [--claims]  -> figs/ft_edge_s22b_{last,lastkin}.{png,pdf}, data/s22b_last.json
"""
import base64, glob, io, json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
NPZ = os.path.join(HERE, "data", "s21_laststep.npz")
T, TAG = 34000, "LASTSTEP "


def dump():
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "runs/ftedge_s22_outputs/ftedge_s21_*.json.npz"))):
        z, std = np.load(f), json.load(open(f[:-4]))["prepd_std"]
        n = "trial_" + f.rsplit("_trial_", 1)[1].split(".")[0]
        out[n + "/r"] = ((z[f"z_{T}"].astype(float) - z["y"]) * std).ravel().astype(np.float32)
        out[n + "/y"] = (z["y"].astype(float) * std).ravel().astype(np.float32)   # ln(V/B) up to the run's mean
    b = io.BytesIO()
    np.savez_compressed(b, **out)
    print(TAG + base64.b64encode(b.getvalue()).decode())


def save():
    line = next(x for x in sys.stdin if x.startswith(TAG))
    open(NPZ, "wb").write(base64.b64decode(line[len(TAG):]))


ARMS = ("S", "SPatS", "LP", "C")   # the batch-385 networks: the pair whose median and MSE disagree, and the two references
CMAX = 0.99   # source: set after the data, to leave out the 1% of the angle's range where the largest errors were seen
QC = np.linspace(-1, 1, 10)        # source: display only: nine equal bins of cos(theta)


def events():
    """{arm: [r per seed]} at k = T, with the events' sqrt(s), cos(theta) of the top, and ln(V/B); checked per run against
    the median and MSE the run's trajectory stored at k = T"""
    import readout as RO
    z, val = np.load(NPZ), RO.load("s21", "val")[1]
    t21 = json.load(open(os.path.join(HERE, "data", "step21_traj.json")))
    out, kin = {}, None
    for x in json.load(open(os.path.join(HERE, "data", "step21_runs.json"))):
        n = x["run_dir"].split("/")[-1]
        r, y = z[n + "/r"].astype(float), z[n + "/y"].astype(float)
        v = val[next(k for k in val if f"_t{n.split('_')[1]}|" in k)]
        lnt = v["lnt"].astype(float)
        assert np.ptp(y - lnt) < 1e-4, (n, "the outputs' events are not the reread's validation events in order")
        st = next(q for q in t21[x["run_dir"]]["steps"] if q["step"] == T)["val"]
        for a, b in ((np.median(np.abs(r)), st["med_r"]), (np.mean(r ** 2), st["mse"])):
            assert abs(a / b - 1) < 0.05, (n, a, b)
        m = v["mom_ids"].astype(float)
        assert (m[:, 18] == 6).all() and (m[:, 3] > 0).all(), n   # the third particle is the top, the first runs along +z
        kin = (v["sqrts"].astype(float), m[:, 11] / np.linalg.norm(m[:, 9:12], axis=1), lnt, v["ymin"]) if kin is None else kin
        assert np.array_equal(lnt, kin[2]), n
        out.setdefault(x["arm"], []).append(r)
    return out, kin


def main():
    import readout as RO
    from s22b_read import gm, band, r3
    from s22b_traj_fig import LAB, QE
    ev, (q, c, lnt, ymin) = events()
    axes = ((r"$\sqrt{s}$ [GeV]", q, np.quantile(q, QE)), (r"$\cos\theta_t$", c, QC))
    arms = {}
    for a in ARMS:
        lab, col, m = LAB[a]
        arms[a] = {"label": lab, "color": col, "marker": m, "ms": 2.5, "line": "-"}
        arms[a + "b"] = {"label": None, "color": col, "band": True}
    cl = {"n": {a: len(v) for a, v in ev.items()}}
    meds = {"med": (r"$\mathrm{med}_{\rm val}|\ln r|$", np.median), "mse": (r"MSE$_{\rm val}(\ln V/B)$", lambda r: np.mean(r ** 2))}
    add = lambda rec, p, a, x, v: rec.extend([{"panel": p, "arm": a, "x": x, "y": gm(v)}, {"panel": p, "arm": a + "b", "x": x, "lo": min(v), "hi": max(v)}])
    P, rec, K, krec = [], [], [], []
    for j, (xl, x, ed) in enumerate(axes):
        b = np.clip(np.digitize(x, ed) - 1, 0, len(ed) - 2)
        xs = [float(np.median(x[b == i])) for i in range(len(ed) - 1)]
        tick = {"xticks": [400, 600, 900], "xticklabels": ["400", "600", "900"], "xscale": "log"} if j == 0 else {}
        for i, (key, (yl, f)) in enumerate(meds.items()):
            P.append({"label": "", "ylabel": yl, "yscale": "log", "xlabel": xl, **tick})
            for a in ARMS:
                per = np.array([[f(np.abs(r[b == n])) for n in range(len(xs))] for r in ev[a]])
                for n, xx in enumerate(xs):
                    add(rec, len(P) - 1, a, xx, per[:, n].tolist())
                cl.setdefault(key, {}).setdefault("sqrts" if j == 0 else "cos", {})[a] = [r3(gm(per[:, n])) for n in range(len(xs))]
        # the distribution: the mean of V/B per bin, true and predicted, and their relative deviation
        tr = np.array([np.exp(lnt[b == n]).mean() for n in range(len(xs))])
        K.append({"label": "", "ylabel": r"$\langle V/B\rangle_{\rm val}$ per bin", "yscale": "linear", "xlabel": xl, **tick})
        K.append({"label": "", "ylabel": r"$|\langle V/B\rangle_{\rm pred}/\langle V/B\rangle_{\rm true}-1|$", "yscale": "log", "xlabel": xl, **tick})
        krec += [{"panel": len(K) - 2, "arm": "true", "x": xx, "y": float(t)} for xx, t in zip(xs, tr)]
        for a in ARMS:
            pr = np.array([[np.exp(lnt[b == n] + r[b == n]).mean() for n in range(len(xs))] for r in ev[a]])
            dev = np.abs(pr / tr - 1)
            for n, xx in enumerate(xs):
                krec.append({"panel": len(K) - 2, "arm": a, "x": xx, "y": float(pr[:, n].mean())})
                add(krec, len(K) - 1, a, xx, dev[:, n].tolist())
            cl.setdefault("dev_max", {}).setdefault("sqrts" if j == 0 else "cos", {})[a] = r3(dev.max())
    ld = {a: [np.log10(np.maximum(np.abs(r), 1e-12)) for r in v] for a, v in ev.items() if a in ARMS}
    allv = np.concatenate([x for v in ld.values() for x in v])
    ed = np.linspace(-8, allv.max(), 41)   # below 1e-8: errors at the float's rounding, not drawn
    P.append({"label": "", "ylabel": r"$\frac{1}{N}\,dN/d\log_{10}|\ln r|$", "yscale": "linear", "xlabel": r"$\log_{10}|\ln r|$", "xscale": "linear"})
    for a, v in ld.items():
        d = np.array([np.histogram(x, ed)[0] / len(x) / np.diff(ed) for x in v])
        for i, xx in enumerate(0.5 * (ed[1:] + ed[:-1])):
            rec += [{"panel": 4, "arm": a + "l", "x": float(xx), "y": float(d[:, i].mean())},
                    {"panel": 4, "arm": a + "b", "x": float(xx), "lo": float(d[:, i].min()), "hi": float(d[:, i].max())}]
        arms[a + "l"] = {"label": None, "color": arms[a]["color"], "marker": None, "line": "-"}
    for a in ARMS:
        top = [np.sort(r ** 2)[::-1][:50].sum() / (r ** 2).sum() for r in ev[a]]
        thr = [(r[q < np.quantile(q, QE[1])] ** 2).sum() / (r ** 2).sum() for r in ev[a]]
        bulk = [np.sort(r ** 2)[:-50].mean() for r in ev[a]]
        cl.setdefault("share_top50", {})[a] = {"mean": r3(np.mean(top)), "min": r3(min(top)), "max": r3(max(top))}
        cl.setdefault("share_threshold", {})[a] = {"mean": r3(np.mean(thr)), "min": r3(min(thr)), "max": r3(max(thr))}
        cl.setdefault("mse_without_top50", {})[a] = [float(v) for v in bulk]
    w = cl["mse_without_top50"]
    # the same events for every network: the edge of the angle left out
    cut = np.abs(c) < CMAX
    wc = {a: [np.mean(r[cut] ** 2) for r in ev[a]] for a in ARMS}
    cl["edge"] = {"n_out": int((~cut).sum()), "n": len(c), "share": {a: r3(np.mean([(r[~cut] ** 2).sum() / (r ** 2).sum() for r in ev[a]])) for a in ARMS}}
    big = [np.argsort(-np.abs(r))[:3] for r in ev["LP"]]   # each fitted-head seed's three largest errors
    cl["LP_top3"] = {"share_min": r3(min((r[i] ** 2).sum() / (r ** 2).sum() for r, i in zip(ev["LP"], big))),
                     "cos_max": r3(max(c[i].max() for i in big)), "n_events": len({int(j) for i in big for j in i})}
    cl["edges_GeV"] = [r3(e) for e in np.quantile(q, QE)]
    cl["LP/SPatS"] = {"mse": {"ratio": r3(gm([np.mean(r ** 2) for r in ev["LP"]]) / gm([np.mean(r ** 2) for r in ev["SPatS"]]))},
                      "mse_edge_out": {"ratio": r3(gm(wc["LP"]) / gm(wc["SPatS"])), "band": r3(band(wc["LP"], wc["SPatS"]))},
                      "mse_without_top50": {"ratio": r3(gm(w["LP"]) / gm(w["SPatS"])), "band": r3(band(w["LP"], w["SPatS"]))}}
    # the fine-tune over scratch, and the standardization's cost, region by region: the median |r| (readout.regions) and the sqrt(s) bins
    lo = q < np.quantile(q, QE[2])   # the two lowest bins
    reg = lambda r: {**{k: g["med_r"] for k, g in RO.regions(lnt, r, ymin).items() if k != "all"}, "all": np.median(np.abs(r)),
                     "sqrts_low": np.median(np.abs(r[lo])), "sqrts_rest": np.median(np.abs(r[~lo]))}
    per = {a: [reg(r) for r in ev[a]] for a in ARMS}
    for x, y in (("LP", "SPatS"), ("SPatS", "S"), ("LP", "S"), ("C", "SPatS")):
        cl.setdefault("regions", {})[f"{x}/{y}"] = {k: {"ratio": r3(gm([d[k] for d in per[x]]) / gm([d[k] for d in per[y]])),
                                                        "band": r3(band([d[k] for d in per[x]], [d[k] for d in per[y]]))} for k in per[x][0]}
    base = {"kind": "panels", "sharey": False, "legend_spare": True, "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "upper right"}
    true = {"true": {"label": "true", "color": "black", "marker": "o", "ms": 6, "open": True, "line": ""}}
    for name, sp in (("last", {"ncols": 2, "arms": arms, "records": rec, "panels": P}),
                     ("lastkin", {"ncols": 2, "arms": {**true, **{k: v for k, v in arms.items() if not k.endswith("l")}}, "records": krec, "panels": K})):
        p = os.path.join(HERE, "data", f"s22b_{name}_spec.json")
        json.dump({**base, **sp, "out": f"analysis/ft_edge/figs/ft_edge_s22b_{name}"}, open(p, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)
    json.dump(cl, open(os.path.join(HERE, "data", "s22b_last.json"), "w"), indent=1)
    print(json.dumps(cl))   # one line, read by tools/verify_claims.py


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    {"dump": dump, "save": save}.get((sys.argv[1:] or [""])[0], main)()
