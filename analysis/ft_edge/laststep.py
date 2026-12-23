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


def dump(*ks):
    """ks: the kept steps to read, r then one row per step (s26_edge.py); none: k = T"""
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "runs/ftedge_s22_outputs/ftedge_s21_*.json.npz"))):
        z, std = np.load(f), json.load(open(f[:-4]))["prepd_std"]
        n = "trial_" + f.rsplit("_trial_", 1)[1].split(".")[0]
        r = np.stack([((z[f"z_{k}"].astype(float) - z["y"]) * std).ravel() for k in ks or (T,)]).astype(np.float32)
        out[n + "/r"] = r if ks else r[0]
        out[n + "/y"] = (z["y"].astype(float) * std).ravel().astype(np.float32)   # ln(V/B) up to the run's mean
    b = io.BytesIO()
    np.savez_compressed(b, **out)
    print(TAG + base64.b64encode(b.getvalue()).decode())


def save():
    line = next(x for x in sys.stdin if x.startswith(TAG))
    open(NPZ, "wb").write(base64.b64decode(line[len(TAG):]))


ARMS = ("S", "SPatS", "LP", "C")   # the batch-385 networks: the pair whose median and MSE disagree, and the two references
NDRAW = (0, 1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50)
NOUT = (3, 5, 10, 15, 25, 50, 100)              # the largest errors left out per network, and the cuts on |cos(theta)|: ladders set
CUTS = (0.95, 0.97, 0.98, 0.99, 0.995, 0.999)   # after the data; every step is printed, the text gives where the order resolves
QLOW = (0.01, 0.02, 0.03, 0.05, 0.1)        # the lowest share of sqrt(s), the same: a ladder set after the data
QC = np.linspace(-1, 1, 10)        # nine equal bins of cos(theta), chosen for the figure; dev_max is read from them
TOL, TOL_LISTED = 5e-3, {("S", 43): 0.05}   # the kept outputs against the stored median and MSE at k = T: 20 of 21 runs agree within
# 3.3e-3; S seed 43's MSE is off by 3.6e-2: one event jumps between reads of the same weights (event_noise.py); no LP/SPatS number uses it


def events():
    """{arm: [r per seed]} at k = T, with the events' sqrt(s), cos(theta) of the top, and ln(V/B); checked per run against
    the median and MSE the run's trajectory stored at k = T"""
    import readout as RO
    z, val = np.load(NPZ), RO.load("s21", "val")[1]
    t21 = json.load(open(os.path.join(HERE, "data", "step21_traj.json")))
    out, kin, rel = {}, None, {}
    for x in json.load(open(os.path.join(HERE, "data", "step21_runs.json"))):
        n = x["run_dir"].split("/")[-1]
        r, y = z[n + "/r"].astype(float), z[n + "/y"].astype(float)
        v = val[next(k for k in val if f"_t{n.split('_')[1]}|" in k)]
        lnt = v["lnt"].astype(float)
        assert np.ptp(y - lnt) < 1e-4, (n, "the outputs' events are not the reread's validation events in order")
        st = next(q for q in t21[x["run_dir"]]["steps"] if q["step"] == T)["val"]
        for a, b in ((np.median(np.abs(r)), st["med_r"]), (np.mean(r ** 2), st["mse"])):
            assert abs(a / b - 1) < TOL_LISTED.get((x["arm"], x["seed"]), TOL), (n, a, b)
            rel[f"{x['arm']}_{x['seed']}"] = max(rel.get(f"{x['arm']}_{x['seed']}", 0.0), abs(a / b - 1))
        m = v["mom_ids"].astype(float)
        assert (m[:, 18] == 6).all() and (m[:, 3] > 0).all(), n   # the third particle is the top, the first runs along +z
        kin = (v["sqrts"].astype(float), m[:, 11] / np.linalg.norm(m[:, 9:12], axis=1), lnt, v["ymin"]) if kin is None else kin
        assert np.array_equal(lnt, kin[2]), n
        out.setdefault(x["arm"], []).append(r)
    return out, kin, rel


def main():
    import readout as RO
    from s22b_read import gm, band, r3
    from s22b_traj_fig import LAB, QE
    ev, (q, c, lnt, ymin), rel = events()
    axes = ((r"$\sqrt{s}$ [GeV]", q, np.quantile(q, QE)), (r"$\cos\theta_t$", c, QC))
    arms = {}
    for a in ARMS:
        lab, col, m = LAB[a]
        arms[a] = {"label": lab, "color": col, "marker": m, "ms": 2.5, "line": "-"}
        arms[a + "b"] = {"label": None, "color": col, "band": True}
    cl = {"n": {a: len(v) for a, v in ev.items()}, "stored_rel_max": {k: r3(v) for k, v in rel.items()}}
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
    # the squared error of each network without its n largest errors: how many events carry the reversal
    P.append({"label": "", "ylabel": r"MSE$_{\rm val}(\ln V/B)$ without the" + "\n" + r"$n$ largest $|\ln r|$", "yscale": "log", "xlabel": "$n$ of 5000 events",
              "xticks": [float(np.log10(n + 1)) for n in (0, 1, 3, 10, 25, 50)], "xticklabels": ["0", "1", "3", "10", "25", "50"],   # drawn at log10(n + 1): plot.py's panels share one xscale
              "yticks": [1e-10, 1e-9, 1e-8, 1e-7, 1e-6], "yticklabels": [f"$10^{{{k}}}$" for k in range(-10, -5)]})
    for a in ARMS:
        for n in NDRAW:
            add(rec, 4, a, float(np.log10(n + 1)), [np.sort(r ** 2)[:len(r) - n].mean() for r in ev[a]])
            cl.setdefault("without_n", {}).setdefault(a, {})[f"n{n}"] = r3(rec[-2]["y"])
    for a in ARMS:
        top = [np.sort(r ** 2)[::-1][:50].sum() / (r ** 2).sum() for r in ev[a]]
        thr = [(r[q < np.quantile(q, QE[1])] ** 2).sum() / (r ** 2).sum() for r in ev[a]]
    ratio = lambda x, y: {"ratio": r3(gm(x) / gm(y)), "band": r3(band(x, y))}
    mse = lambda a, f: [f(r) for r in ev[a]]
    for n in NOUT:
        cl.setdefault("largest_out", {})[f"n{n}"] = ratio(*(mse(a, lambda r: np.sort(r ** 2)[:-n].mean()) for a in ("LP", "SPatS")))
    for i, m in enumerate(CUTS):
        k = np.abs(c) < m
        cl.setdefault("cos_cut", {})[f"c{i}"] = {"cut": m, "n_out": int((~k).sum()), **ratio(*(mse(a, lambda r: np.mean(r[k] ** 2)) for a in ("LP", "SPatS")))}
    k = np.abs(c) < 0.99   # after that cut: the share of the summed squared error in the 2% of lowest sqrt(s), per seed
    low = {a: [r3((r[k & (q < np.quantile(q, QLOW[1]))] ** 2).sum() / (r[k] ** 2).sum()) for r in ev[a]] for a in ("LP", "SPatS")}
    cl["cut99_threshold"] = {**low, "n": sum(map(len, low.values())), "n_above_half": sum(v > 0.5 for x in low.values() for v in x)}
    edge = np.abs(c) > 0.99
    cl["edge_share"] = {a: r3(np.mean([(r[edge] ** 2).sum() / (r ** 2).sum() for r in ev[a]])) for a in ARMS}
    for a in ARMS:   # each seed's three largest errors, every network alike
        big = [np.argsort(-np.abs(r))[:3] for r in ev[a]]
        cl.setdefault("top3", {})[a] = {"share_min": r3(min((r[i] ** 2).sum() / (r ** 2).sum() for r, i in zip(ev[a], big))),
                                        "abscos_min": r3(min(np.abs(c[i]).min() for i in big)), "largest_beyond_0p99": int(sum(abs(c[i[0]]) > 0.99 for i in big)),
                                        "events": sorted({int(j) for i in big for j in i}), "n_events": len({int(j) for i in big for j in i}),
                                        "largest": [[int(i[0]), r3(q[i[0]]), r3(c[i[0]]), r3(abs(r[i[0]]))] for r, i in zip(ev[a], big)],
                                        "largest_gm": r3(gm([abs(r[i[0]]) for r, i in zip(ev[a], big)]))}
    cl["edges_GeV"] = [r3(e) for e in np.quantile(q, QE)]
    cl["LP/SPatS"] = {"mse": ratio(mse("LP", lambda r: np.mean(r ** 2)), mse("SPatS", lambda r: np.mean(r ** 2)))}
    for i, f in enumerate(QLOW):
        k = q < np.quantile(q, f)
        cl.setdefault("sqrts_low", {})[f"q{i}"] = {"share": f, **{f"{x}/{y}": ratio(*([np.median(np.abs(r[k])) for r in ev[a]] for a in (x, y))) for x, y in (("SPatS", "S"), ("LP", "S"))}}
    # the fine-tune over scratch, and the standardization's cost, region by region: the median |r| (readout.regions) and the sqrt(s) bins
    lo = q < np.quantile(q, QE[2])   # the two lowest bins
    reg = lambda r: {**{k: g["med_r"] for k, g in RO.regions(lnt, r, ymin).items() if k != "all"}, "all": np.median(np.abs(r)),
                     "sqrts_low": np.median(np.abs(r[lo])), "sqrts_rest": np.median(np.abs(r[~lo]))}
    per = {a: [reg(r) for r in ev[a]] for a in ARMS}
    for x, y in (("LP", "SPatS"), ("SPatS", "S"), ("LP", "S"), ("C", "SPatS")):
        cl.setdefault("regions", {})[f"{x}/{y}"] = {k: {"ratio": r3(gm([d[k] for d in per[x]]) / gm([d[k] for d in per[y]])),
                                                        "band": r3(band([d[k] for d in per[x]], [d[k] for d in per[y]]))} for k in per[x][0]}
    base = {"kind": "panels", "sharey": False, "legend_spare": True, "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "upper right"}
    arms["LP"].update(zorder=5, ms=3.5)   # drawn over the other fine-tune, whose curve it meets at the largest errors
    arms["C"].update(lw=2.4, ms=5)
    true = {"true": {"label": "true", "color": "black", "marker": "o", "ms": 6, "open": True, "line": ""}}
    R, rrec = [], []   # the four regions the ratios above are read in, drawn as s8_dist's test-set figure
    for i, (k, lab) in enumerate((("top10_M2", r"10% largest $V/B$"), ("bottom50_M2", r"50% smallest $V/B$"), ("singular10_ymin", RO.REG["singular10_ymin"]), ("rest", RO.REG["rest"]))):
        R.append({"label": lab, "xticks": [], "yscale": "log", "ylabel": meds["med"][0]})
        for x, a in enumerate(ARMS):
            v = [d[k] for d in per[a]]
            rrec.append({"panel": i, "arm": a, "x": x, "y": gm(v), "yerr": [gm(v) - min(v), max(v) - gm(v)]})
    dots = {a: {**arms[a], "ms": 4, "line": ""} for a in ARMS}
    for name, sp in (("lastreg", {"ncols": 3, "arms": dots, "records": rrec, "panels": R, "xscale": "linear", "panel_loc": "lower right", "process_loc": "upper left"}),
                     ("last", {"ncols": 2, "arms": arms, "records": rec, "panels": P}),
                     ("lastkin", {"ncols": 2, "arms": {**true, **{k: v for k, v in arms.items() if not k.endswith("l")}}, "records": krec, "panels": K})):
        p = os.path.join(HERE, "data", f"s22b_{name}_spec.json")
        json.dump({**base, **sp, "out": f"analysis/ft_edge/figs/ft_edge_s22b_{name}"}, open(p, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)
    json.dump(cl, open(os.path.join(HERE, "data", "s22b_last.json"), "w"), indent=1)
    print(json.dumps(cl))   # one line, read by tools/verify_claims.py


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    {"dump": lambda: dump(*map(int, sys.argv[2:])), "save": save}.get((sys.argv[1:] or [""])[0], main)()
