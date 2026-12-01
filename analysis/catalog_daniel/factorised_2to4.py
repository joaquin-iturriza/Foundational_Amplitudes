"""The level item's design (ii) checked on the data (tools/factorised_2to4.py's npz, data/factorised_2to4/<probe>.npz):
how much of a 2->4 probe's shape does its 2->3 parent's exact |M|^2 at the mapped event carry, and how much of the rest
does a correction learned on OTHER probes remove? Per probe, in log|M|^2 (nat), with the per-probe mean removed (the
level is the offset's business, Fig. kshot_level; this is the shape):
  shape        var(log t4), the probe's own spread
  parent       var(r), r = log t4 - log t3(mapped): the shape left after the parent's exact |M|^2
  learned      var(r - h), h a gradient-boosted regression of r on the splitting variables (log s_ak/s, log s_bk/s, the
               nearest final's log s_jk/s, log pT_k^2/s, y_k, log(1-x), log s; gluon or photon; the nearest emitter's
               kind), fitted on the other 39 probes (leave-one-probe-out, each probe's r centred), scored on this one
Against these, the network's own 2->4 shape floor (the variance of its zero-shot error, kshot_context_cmp.json:
1.34 with a gluon, 1.37 with a photon): the head of design (ii) is worth building when parent + learned sits well under
it, since the network's 2->3 error on the mapped events (in distribution) adds to it.
    .venv-driver/bin/python analysis/catalog_daniel/factorised_2to4.py   -> data/factorised_2to4.json, figs/factorised_2to4
"""
import glob, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))


def kind(pdg):
    a = abs(int(pdg))
    return 0 if a <= 6 else 1 if a == 21 else 2 if a in (11, 13, 15) else 3 if a == 22 else 4


def load():
    out = {}
    for f in sorted(glob.glob(os.path.join(HERE, "data", "factorised_2to4", "*.npz"))):
        z = dict(np.load(f))
        ok = (z["t3"] > 0) & np.isfinite(z["t3"]) & (z["t4"] > 0) & np.all(np.isfinite(z["feats"]), 1)
        p = os.path.basename(f)[:-4]
        r = np.log(z["t4"][ok]) - np.log(z["t3"][ok])
        X = np.column_stack([z["feats"][ok], np.full(ok.sum(), float(p.endswith("_g"))),
                             np.array([kind(e) for e in z["emitter"][ok]], float)])
        out[p] = dict(lt4=np.log(z["t4"][ok]), r=r, X=X, dropped=int((~ok).sum()))
        nf = os.path.join(HERE, "data", "factorised_2to4_net", p + ".npz")
        if os.path.exists(nf):                       # the network's 2->3 error at the mapped events (factorised_2to4_net.py)
            out[p]["r_net"] = r - np.load(nf)["e3"][ok]
    return out


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor
    d = load()
    res = {}
    for p, v in d.items():
        tr = [q for q in d if q != p]
        Xtr = np.concatenate([d[q]["X"] for q in tr])
        ytr = np.concatenate([d[q]["r"] - d[q]["r"].mean() for q in tr])
        h = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, categorical_features=[7, 8],
                                          random_state=0).fit(Xtr, ytr)
        e = v["r"] - h.predict(v["X"])
        res[p] = dict(shape=float(v["lt4"].var()), parent=float(v["r"].var()), learned=float(e.var()),
                      dropped=v["dropped"], n=int(len(v["r"])))
        if all("r_net" in d[q] for q in d):
            yn = np.concatenate([d[q]["r_net"] - d[q]["r_net"].mean() for q in tr])
            hn = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, categorical_features=[7, 8],
                                               random_state=0).fit(Xtr, yn)
            res[p].update(net_parent=float(v["r_net"].var()), net_learned=float((v["r_net"] - hn.predict(v["X"])).var()))
        print(p, json.dumps(res[p]))
    summ = {}
    for tag, sel in (("+g", "_g"), ("+a", "_a")):
        rs = [r for p, r in res.items() if p.endswith(sel)]
        summ[tag] = {k: float(np.median([r[k] for r in rs])) for k in ("shape", "parent", "learned", "net_parent",
                                                                        "net_learned") if k in rs[0]}
        summ[tag]["n"] = len(rs)
        print("MEDIAN", tag, json.dumps(summ[tag]))
    # the claims' line: per set the medians, the probes under the network floor, the photon median without leptons
    ref = json.load(open(os.path.join(HERE, "data", "kshot_context_cmp.json")))
    import mg5_pipeline_final as mg
    lep = lambda p: any(abs(int(q)) in (11, 13, 15) for q in mg.PROCESSES[p]["pdg_ids"][2:])
    for tag, sel, key in (("g", "_g", "2to4 +g"), ("a", "_a", "2to4 +a")):
        rs = {p: r for p, r in res.items() if p.endswith(sel)}
        summ["+" + tag].update(under=sum(r["learned"] < ref[key]["floor"] for r in rs.values()),
                               net_under=sum(r["net_learned"] < ref[key]["floor"] for r in rs.values()),
                               learned_nolep=float(np.median([r["learned"] for p, r in rs.items() if not lep(p)])))
        summ["+" + tag]["misses"] = {p: round(r["learned"], 2) for p, r in rs.items() if r["learned"] >= ref[key]["floor"]}
    mse = [float(np.mean(np.load(f)["e3"] ** 2)) for f in sorted(glob.glob(os.path.join(HERE, "data", "factorised_2to4_net", "*.npz")))]
    summ["net_mse"] = {"median": float(np.median(mse)), "p10": float(np.percentile(mse, 10)), "p90": float(np.percentile(mse, 90))}
    json.dump({"summary": summ, "probes": res}, open(os.path.join(HERE, "data", "factorised_2to4.json"), "w"), indent=1)
    plot(res)
    print(json.dumps({k.lstrip("+"): v for k, v in summ.items()}))


def plot(res):
    import plot_style as ps
    ref = json.load(open(os.path.join(HERE, "data", "kshot_context_cmp.json")))
    fig, axs = ps.figure(ncols=2)
    for ax, sel, key, lab in ((axs[0], "_g", "2to4 +g", r"$2\to4$, $+g$"), (axs[1], "_a", "2to4 +a", r"$2\to4$, $+\gamma$")):
        ps_ = sorted((p for p in res if p.endswith(sel)), key=lambda p: res[p]["shape"])
        x = np.array([res[p]["shape"] for p in ps_])      # each process on the x axis at its own spread
        ax.plot(x, x, "o", mfc="none", color=ps.C.grey, label=r"$F=1$")
        ax.plot(x, [res[p]["parent"] for p in ps_], "s", color=ps.C.blue, label=r"$F=|\mathcal{M}|^2_{2\to3}$")
        ax.plot(x, [res[p]["learned"] for p in ps_], "^", color=ps.C.vermillion, label=r"$F=|\mathcal{M}|^2_{2\to3}e^{h}$")
        ax.plot([x.min(), x.max()], [ref[key]["floor"]] * 2, ls="--", color=ps.C.green, label=r"$\mathrm{var}\,\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})$")
        ax.set_xscale("log"); ax.set_yscale("log")
        import matplotlib.ticker as mt; ax.xaxis.set_minor_formatter(mt.NullFormatter())
        top = max(max(res[p][k] for k in ("shape", "parent", "learned")) for p in ps_)
        ax.set_ylim(top=top * 10)                        # clears the process label over the highest point
        ax.set_xlabel(r"$\mathrm{var}\,\log|\mathcal{M}|^2_{2\to4}$")
        ax.set_ylabel(r"$\mathrm{var}\,\log(|\mathcal{M}|^2_{2\to4}/F)$")
        ps.process_label(ax, lab)
    ps.legend(axs[0], "upper left")
    for ax in axs:
        ps.make_room(ax, max_growth=4)
    ps.save(fig, os.path.join(HERE, "figs", "factorised_2to4"))


def claims():
    """the claims' line from the committed data/factorised_2to4.json (no refit: the src of results.tex's numbers)"""
    summ = json.load(open(os.path.join(HERE, "data", "factorised_2to4.json")))["summary"]
    print(json.dumps({k.lstrip("+"): v for k, v in summ.items()}))


if __name__ == "__main__":
    if sys.argv[1:] == ["plot"]:      # redraw the figure from data/factorised_2to4.json, no refit
        plot(json.load(open(os.path.join(HERE, "data", "factorised_2to4.json")))["probes"])
    else:
        claims() if sys.argv[1:] == ["claims"] else main()
