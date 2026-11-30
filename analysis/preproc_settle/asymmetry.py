"""Does the asymmetry of R's target cost accuracy? (Joaquin 2026-11-30: "It was pointed out that R makes the
distributions rather asymmetrical, could this be having an undesired effect?"), from existing data only.

Per target and dataset, on the target's events (value minus median; target_hists.npz for narrow_check's datasets,
learned_power.npz for the catalog_v4 categories):
    skew  = (q84 + q16 - 2 q50) / (q84 - q16)          robust skewness: 0 symmetric, > 0 a longer upper side
    tail  = ((q97.5 - q2.5) / (q84 - q16)) / 1.97       tail weight: 1 for a Gaussian, > 1 heavier tails
    side  = the same per side, (q97.5 - q50)/(q84 - q50) and (q50 - q2.5)/(q50 - q16), each over 1.97
Does the asymmetry explain the error width leaves? On narrow_check's points (data/narrow_check.json: per dataset and
target the half-width and the from-scratch median |ln(|M|^2_pred/|M|^2_true)|), ln(error / no-preprocessing error)
is fitted on ln(half-width / no-preprocessing half-width) across all datasets; the residual is then set against
|skew| and the tail weight (Spearman, and a second least-squares term).
Mechanism: per event of the KIT e+e- -> u u~ g, u u~ g g test sets (the first 20000 of bulk_test, the events of
target_hists.npz), each 1e5 KIT run's |ln ratio| binned by the quantile of its own target (the runs of
target_hists.tp_spec: no preprocessing, eikonal and couplings removed, R as in eq. 3, Maitre).
    python analysis/preproc_settle/asymmetry.py collect   # CC CPU job (call again to read) -> data/asymmetry_events.npz
    python analysis/preproc_settle/asymmetry.py read      # -> data/asymmetry.json
    python analysis/preproc_settle/asymmetry.py plot      # -> figs/asymmetry
"""
import base64, io, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from target_hists import NEV, NPZ, targets, tp_spec   # noqa: E402
from narrow_check import ARM, DSN, NAME   # noqa: E402

EV = os.path.join(HERE, "data", "asymmetry_events.npz")

REMOTE = r'''
import base64, io, json, os, sys
import numpy as np, h5py
NEV = int(sys.argv[1]); spec = json.loads(base64.b64decode(sys.argv[2]))
out = {}
for key, (h5, runs) in spec.items():
    with h5py.File(os.path.join(os.environ["DATA_DIR"], h5), "r") as f:
        out[f"{key}/truth"] = np.log(10.0) * f["bulk_test/bulk/log10_me2"][:NEV].astype(np.float64)
    for arm, d in runs.items():
        fp = os.path.join(d, "kit_benchmark", "predictions.h5")
        if os.path.exists(fp):
            with h5py.File(fp, "r") as f:
                out[f"{key}/{arm}"] = np.log(10.0) * f["bulk_test/bulk/log10_me2"][:NEV].astype(np.float64)
b = io.BytesIO(); np.savez_compressed(b, **out)
print("ASYM " + base64.b64encode(b.getvalue()).decode())
'''


def shape(x):
    q = np.quantile(x, [0.025, 0.16, 0.5, 0.84, 0.975])
    w = q[3] - q[1]
    return {"half_width": float(w / 2), "skew": float((q[3] + q[1] - 2 * q[2]) / w),
            "tail": float((q[4] - q[0]) / w / 1.97),   # 1.97 = 1.96/0.994: 1 for a Gaussian
            "tail_up": float((q[4] - q[2]) / (q[3] - q[2]) / 1.97), "tail_lo": float((q[2] - q[0]) / (q[2] - q[1]) / 1.97)}


def collect():
    from analysis.common.readers import site_python
    spec = {k: v for k, v in tp_spec().items() if k in ("ee_uug", "ee_uugg")}
    s = base64.b64encode(json.dumps(spec).encode()).decode()
    # the payload is a base64 npz: printed as a JSON string, site_python's format
    got = site_python(REMOTE.replace('print("ASYM " + base64.b64encode(b.getvalue()).decode())',
                                     'print("ASYM " + json.dumps(base64.b64encode(b.getvalue()).decode()))'),
                      [str(NEV), s], "ASYM", timeout=1800)
    open(EV, "wb").write(base64.b64decode(got))
    print(f"-> {EV}")


def read():
    from scipy.stats import spearmanr
    z = np.load(NPZ)
    st = {}
    for k in DSN:
        T = targets(z, k)
        st[k] = {t: shape(x) for t, x in T.items()}
    lp = json.load(open(os.path.join(HERE, "data", "learned_power.json")))
    zl = np.load(os.path.join(HERE, "data", "learned_power.npz"))
    cat = {}
    for s, d in lp["rows"].items():
        for n, r in d.items():
            for t in ("plain", "emis", "hybrid", "suprio", "dipole"):
                key = f"{s}|{n}|{t}"
                if key in zl.files:
                    cat.setdefault(r["cat"], {}).setdefault(t, []).append(shape(zl[key].astype(float)))
    catsum = {c: {t: {m: float(np.median([v[m] for v in L])) for m in L[0]} | {"n": len(L)} for t, L in d.items()}
              for c, d in cat.items()}
    # the width fit and its residual against the asymmetry, narrow_check's points
    nc = json.load(open(os.path.join(HERE, "data", "narrow_check.json")))["points"]
    rows = []
    for k, p in nc.items():
        if "plain" not in p:
            continue
        x0, y0 = p["plain"]
        for t, (x, y) in p.items():
            if t != "plain":
                rows.append(dict(ds=k, t=t, lw=np.log(x / x0), le=np.log(y / y0), skew=st[k][t]["skew"],
                                 dskew=abs(st[k][t]["skew"]) - abs(st[k]["plain"]["skew"]),
                                 tail=st[k][t]["tail"], dtail=st[k][t]["tail"] - st[k]["plain"]["tail"]))
    lw = np.array([r["lw"] for r in rows]); le = np.array([r["le"] for r in rows])
    a, b = np.polyfit(lw, le, 1)
    res = le - (a * lw + b)
    for r, e in zip(rows, res):
        r["resid"] = float(e)
    out = {"stats": st, "catalog": catsum, "fit": {"slope": float(a), "intercept": float(b),
                                                   "rms_resid": float(np.sqrt(np.mean(res ** 2))), "n": len(rows)},
           "rows": rows}
    for m in ("dskew", "dtail"):
        v = np.array([r[m] for r in rows])
        X = np.c_[lw, v, np.ones_like(lw)]
        c, *_ = np.linalg.lstsq(X, le, rcond=None)
        r2 = 1 - np.sum((le - X @ c) ** 2) / np.sum((le - le.mean()) ** 2)
        out["fit"][m] = {"spearman_resid": float(spearmanr(v, res)[0]), "coef": float(c[1]), "r2_with": float(r2)}
    out["fit"]["r2_width_alone"] = float(1 - np.sum(res ** 2) / np.sum((le - le.mean()) ** 2))
    # the mechanism: per-event errors binned by the quantile of each arm's own target
    mech = {}
    if os.path.exists(EV):
        e = np.load(EV)
        arm_t = {v: k for k, v in ARM.items()}
        for k in ("ee_uug", "ee_uugg"):
            T = targets(z, k)
            t = e[f"{k}/truth"]
            assert np.allclose(t, T["plain"], atol=1e-3), f"{k}: the predictions' events are not target_hists' events"
            mech[k] = {}
            for arm in ("A0", "A1", "A2", "A3"):
                if f"{k}/{arm}" not in e.files or arm_t[arm] not in T:
                    continue
                err = np.abs(e[f"{k}/{arm}"] - t)
                x = T[arm_t[arm]]
                qb = np.quantile(x, np.linspace(0, 1, 21))
                i = np.clip(np.searchsorted(qb, x, side="right") - 1, 0, 19)
                mech[k][arm] = {"median_err": [float(np.median(err[i == j])) for j in range(20)],
                                "overall": float(np.median(err)), "skew": shape(x)["skew"]}
    out["mechanism"] = mech
    json.dump(out, open(os.path.join(HERE, "data", "asymmetry.json"), "w"), indent=1)
    for k in DSN:
        print(k, "  ".join(f"{t}: hw {v['half_width']:.2f} skew {v['skew']:+.2f} tail {v['tail']:.2f}"
                           for t, v in st[k].items()))
    for c, d in catsum.items():
        print(c, "  ".join(f"{t}: skew {v['skew']:+.2f} tail {v['tail']:.2f} (n={v['n']})" for t, v in d.items()))
    print("fit", json.dumps(out["fit"]))
    for r in rows:
        print(f"{r['ds']:11s} {r['t']:7s} ln hw ratio {r['lw']:+.2f} ln err ratio {r['le']:+.2f} resid {r['resid']:+.2f} "
              f"skew {r['skew']:+.2f} d|skew| {r['dskew']:+.2f} dtail {r['dtail']:+.2f}")
    for k, d in mech.items():
        for arm, v in d.items():
            print(k, arm, f"overall {v['overall']:.4f} skew {v['skew']:+.2f}", " ".join(f"{x:.4f}" for x in v["median_err"]))
    return out




def plot():
    """figs/asymmetry, 2x2: (a) the error left after the width fit against the change of |skew|, narrow_check's points;
    (b, c) KIT u u~ g, u u~ g g: median error per 5% quantile bin of each run's own target; (d) skew per target and
    dataset (catalog categories: the median over their processes)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import plot_style as ps
    from target_hists import NAMES as TN
    d = json.load(open(os.path.join(HERE, "data", "asymmetry.json")))
    col = {"plain": ps.C.blue, "emis": ps.C.vermillion, "suprio": ps.C.green, "hybrid": ps.C.orange,
           "dipole": ps.C.sky, "vob": ps.C.yellow}   # target_hists' colours
    TN = {k: v.replace("\n", " ") for k, v in TN.items()}
    pm = dict(zip(DSN, ["o", "s", "D", "^", "v", "P", "X"]))   # narrow_check's markers
    fig, axs = ps.figure(2, 2)
    ax = axs[0, 0]
    for r in d["rows"]:
        ax.plot(r["dskew"], r["resid"], ls="none", marker=pm[r["ds"]], ms=5, color=col[r["t"]])
    ax.axhline(0, color=ps.C.grey, lw=0.6); ax.axvline(0, color=ps.C.grey, lw=0.6)
    ax.set_xlabel(r"$|$skew$|$ of the target $-$" "\n" r"$|$skew$|$ with no preprocessing")
    ax.set_ylabel(r"$\ln(\epsilon/\epsilon_{\rm none})$ left" "\n" "after the width fit")
    ps.legend(ax, "lower left", handles=[Line2D([], [], color="0.3", ls="none", marker=pm[k], label=DSN[k])
                                         for k in DSN], fontsize=ps.LEGEND_MIN_PT)
    arm_t = {v: k for k, v in ARM.items()}
    for ax, k in ((axs[0, 1], "ee_uug"), (axs[1, 0], "ee_uugg")):
        for arm, v in d["mechanism"][k].items():
            ax.plot(np.arange(20) * 0.05 + 0.025, v["median_err"], marker="o", ms=3, color=col[arm_t[arm]],
                    label=TN[arm_t[arm]])
        ax.set_yscale("log"); ax.set_xlabel("quantile of the run's own target")
        ax.set_ylabel(r"median $|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$")
        ps.process_label(ax, DSN[k])
    ps.legend(axs[0, 1], "upper left", fontsize=ps.LEGEND_MIN_PT)
    ax = axs[1, 1]
    short = {"ee_uug": r"$u\bar ug$", "ee_uugg": r"$u\bar ugg$", "zg": "$Zg$", "zgg": "$Zgg$", "zggg": "$Zggg$",
             "zgggg": "$Zgggg$", "ee_tt_loop": r"$t\bar t$, one loop"}   # the processes of panel (a)'s legend
    rows = [(short[k], d["stats"][k]) for k in DSN] + [(c, d["catalog"][c]) for c in
                                                     ("massive line", "one in one out", "several lines", "all-gluon")]
    for i, (lab, s) in enumerate(rows):
        for t, v in s.items():
            ax.plot(v["skew"], len(rows) - 1 - i, ls="none", marker="o", ms=4, color=col[t])
    ax.axvline(0, color=ps.C.grey, lw=0.6)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=ps.LEGEND_MIN_PT)   # 11 rows in one panel
    ax.set_xlim(-0.5, 1.0)   # the legend sits right of every point but all-gluon's
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel(r"robust skew $(q_{84}+q_{16}-2q_{50})/(q_{84}-q_{16})$")
    ps.legend(ax, "upper right", handles=[Line2D([], [], color=col[t], ls="none", marker="o", label=TN[t])
                                          for t in ("plain", "hybrid", "dipole", "vob")], fontsize=ps.LEGEND_MIN_PT)
    ps.save(fig, os.path.join(HERE, "figs", "asymmetry"))
    plt.close(fig)


if __name__ == "__main__":
    {"collect": collect, "read": read, "plot": plot}[sys.argv[1]]()
