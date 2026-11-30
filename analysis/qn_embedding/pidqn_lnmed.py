"""Plan qn_embedding step 3: fig:pidqn's pair (one-hot PDG token FA-ccin2p3-1805e04b against quantum numbers
FA-ccin2p3-65103811, 1x width-8 catalog_v4 cell, seed 42 each) in the decision measure (D636): per event
r = ln(|M|^2_pred/|M|^2_true), per probe median |r| (MSE(r) beside; floor events left out, preproc_settle/score.py's
REMOTE_ZS), per class the median over its probes (analysis/catalog_v4/census_classes.json), per panel the median over
classes and R = token / quantum numbers with a class-bootstrap 68% interval. Reads the eval-only re-reads' per-probe
npz (scripts/job_catalog_v3_short.sh v4_het_default25 eval, LONG_HEADS=8 LONG_FACTOR=1 PIDQN=pid|qn).

    python analysis/qn_embedding/pidqn_lnmed.py read    (a CPU job on CC; the same call again once it ended reads it)
        -> out/pidqn_lnmed.json
    python analysis/qn_embedding/pidqn_lnmed.py plot    -> figs/pidqn_lnmed.{png,pdf}: fig:pidqn's layout, per class
        the token's median |r| against the quantum numbers', panels pp test (PP4), e+e- test (EE4), catalog-sampled
        held out (H3, the physical top, apart), held out MadEvent (HD4, HD5)
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis", "catalog_v4"), os.path.join(ROOT, "analysis", "preproc_settle")]
OUT = os.path.join(HERE, "out", "pidqn_lnmed.json")
ARMS = {a: "$SCRATCH/zz_v4_long_v4_het_default25_w8_x1_pidqn_" + a for a in ("pid", "qn")}   # the job script's PRED
HELD = ("H1", "H2", "H2p5", "H5", "H6", "H7E", "H7c")
PANELS = {"PP4": ("PP4",), "EE4": ("EE4",), "held": HELD, "H3": ("H3",), "HD": ("HD4", "HD5")}
AXES = sorted({a for v in PANELS.values() for a in v})


def read():
    from analysis.common.readers import site_python
    import score
    src = score.REMOTE_ZS.replace("for d in json.loads(sys.argv[2]):",
                                  "for d in [os.path.expandvars(x) for x in json.loads(sys.argv[2])]:")
    assert src != score.REMOTE_ZS, "score.REMOTE_ZS changed: its directory loop is not where this read expects it"
    raw = site_python(src, ["'" + json.dumps(AXES) + "'", "'" + json.dumps(list(ARMS.values())) + "'"],
                      "PSZS", timeout=3000)
    raw = {a: next(v for k, v in raw.items() if k.endswith("_pidqn_" + a)) for a in ARMS}
    json.dump({"arms": ARMS, "per_dir": raw}, open(OUT, "w"), indent=0)
    print("->", OUT)


def per_class(d, axes, cls, key):
    by = {}
    for ax in axes:
        for p, m in d.get(ax, {}).items():
            if ax in HELD + ("H3",) and not p.startswith("v4_"):   # catalog_v4 probes only (mixture_ab.read_of)
                continue
            by.setdefault((ax == "H3", cls(p)), []).append(m[key])
    return {c: float(np.median(v)) for c, v in by.items()}


def summary(res, cls, key="lnmed", nboot=2000):
    rng, out = np.random.default_rng(0), {}
    a, b = res["per_dir"]["pid"], res["per_dir"]["qn"]
    for name, axes in PANELS.items():
        pa, pb = per_class(a, axes, cls, key), per_class(b, axes, cls, key)
        ks = sorted(set(pa) & set(pb))
        x, y = np.array([pb[k] for k in ks]), np.array([pa[k] for k in ks])
        i = rng.integers(0, len(ks), (nboot, len(ks)))
        boot = np.median(y[i], 1) / np.median(x[i], 1)
        out[name] = {"n_classes": len(ks), "pid": float(np.median(y)), "qn": float(np.median(x)),
                     "R": float(np.median(y) / np.median(x)), "R68": [float(q) for q in np.quantile(boot, [.16, .84])],
                     "classes_one_arm_only": len(set(pa) ^ set(pb))}
    return out


def plot(res, cls):
    import plot_style as ps
    sets = ((r"$pp$ test", PANELS["PP4"]), (r"$e^+e^-$ test", PANELS["EE4"]),
            ("held out", PANELS["held"] + PANELS["H3"]), ("held out, MadEvent", PANELS["HD"]))
    fig, axs = ps.figure(ncols=2, nrows=2)
    draw(axs.flat, sets, res, cls, ps)
    ps.save(fig, os.path.join(HERE, "figs", "pidqn_lnmed"))
    for i in (0, 2):   # each row its own 1x2 figure for slides (the 2x2 is unreadable there), a legend on each
        fig, axs = ps.figure(ncols=2)
        draw(axs, sets[i:i + 2], res, cls, ps, legend_first=True)
        ps.save(fig, os.path.join(HERE, "figs", f"pidqn_lnmed_row{i // 2 + 1}"))


def draw(axs, sets, res, cls, ps, legend_first=False):
    a, b = res["per_dir"]["pid"], res["per_dir"]["qn"]
    for j, (ax, (name, axes)) in enumerate(zip(axs, sets)):
        pa, pb = per_class(a, axes, cls, "lnmed"), per_class(b, axes, cls, "lnmed")
        ks = sorted(set(pa) & set(pb))
        top = [k for k in ks if k[0]]
        rest = [k for k in ks if not k[0]]
        v = [pa[k] for k in ks] + [pb[k] for k in ks]
        lo, hi = min(v), max(v)
        ax.plot([lo, hi], [lo, hi], color=ps.C.grey, ls="--", label=r"$y=x$")
        ax.scatter([pb[k] for k in rest], [pa[k] for k in rest], color=ps.C.blue, alpha=0.5,
                   label="other class" if top else "class")
        if top:
            ax.scatter([pb[k] for k in top], [pa[k] for k in top], color=ps.C.vermillion, alpha=0.6,
                       label="physical top")
        if top or (legend_first and j == 0):
            ps.legend(ax, "upper left")
        ax.set_xscale("log"); ax.set_yscale("log")
        m = r"median $|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$"
        ax.set_xlabel(m + "\nquantum numbers")
        ax.set_ylabel(m + "\none-hot token")
        ps.process_label(ax, name)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "read":
        return read()
    if cmd != "plot":
        sys.exit(__doc__)
    import mixture_ab
    res, cls = json.load(open(OUT)), mixture_ab.class_of()
    s = {"lnmed": summary(res, cls), "mse": summary(res, cls, "mse")}
    res["summary"] = s
    json.dump(res, open(OUT, "w"), indent=0)
    for k, v in s["lnmed"].items():
        print(k, v, "| MSE R", round(s["mse"][k]["R"], 3))
    plot(res, cls)
    print(json.dumps({"summary": s}))   # the claims line tools/verify_claims.py reads


if __name__ == "__main__":
    main()
