"""loop_transfer_uudd step 44, the read of runs in hand on why no parent gives one-loop u u~ -> d d~ g a head start
(Joaquin 2026-12-23 on pt_transfer: "Okay, but this is not an answer or an explanation."). No rule was stated before the
read. U: the closed-form logarithms of loop_factor that the target V/B - U takes out of V/B. Runs, 5000 test events each:
  B2     pt_transfer's own runs on V/B at the fixed batch (data/transfer_read_edge.npz): from scratch (Sb2), fine-tuned from
         the five one-loop 2 -> 2 processes (Fb2CC) and from those plus tree u u~ -> d d~ g (PT)
  step 35 the same target at the batches the searches picked, D_train 10^2 and 10^3 (same file): from scratch (S) and
         fine-tuned from the five processes (F: B2's own parent), each at its search's lr, both at the search's smallest batch. They read
         the pool's first D_train rows at every seed, B2's draw them by seed
  step 9 loop_r step 9's fine-tunes from the five processes at the searched batch, the parent retrained with TF32 off, parent
         and fine-tune on V/B (ftvb) or both on V/B - U (ftvbsu) (data/transfer_read_loopr.npz). Its from-scratch runs (vb,
         vbsu) trained without six input properties the fine-tunes had (data.drop_properties' default of e5f25c1fb): read
         against each other (why_vbu), and against the fine-tunes only in `gain`, stated with that confound
Truth, U and the parents' pools: data/stu_corner.npz.
    python analysis/loop_transfer_uudd/why_read.py claims  # every number of par:uuddg-why
    python analysis/loop_transfer_uudd/why_read.py figs    # figs_uuddg/why_logs, why_vbu through tools/plot.py
    python analysis/loop_transfer_uudd/why_read.py gp      # no network: a Gaussian process with and without the exact
        # one-loop function of a parent process as input -> data/why_gp.json (~1 h, CPU)"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis", "loop_r"), HERE]
DATA, FIG = os.path.join(HERE, "data"), os.path.join(HERE, "figs_uuddg")
GP = os.path.join(DATA, "why_gp.json")
P, SEEDS, KS = "uubar_ddbarg_qcdborn_nlo", (42, 43, 44), (4, 5, 6, 7, 8)
PARENTS = ("ee_uu_nlo", "uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo", "uubar_ttbar_qcdborn_nlo", "gg_ttbar_nlo")
B2 = ("Sb2", "Fb2CC", "PT")
S35 = ("S", "F")   # at KS[0], KS[2] only
ST9 = ("ftvb", "ftvb43", "ftvbsu", "vb", "vbsu")   # ftvb43: ftvb from the V/B parent retrained at seed 43
SRCH = ("ftvb", "ftvbsu", "vb", "vbsu")   # the gain on V/B and on V/B - U, searched batch
C = np.load(os.path.join(DATA, "stu_corner.npz"))
POOL = {n: C[n].astype(float) for n in (*PARENTS, P)}   # columns s_hat, t, u, V/B, U
VB, U = POOL[P][:, 3], POOL[P][:, 4]
_T = json.loads(str(C["info"]))
assert _T[P]["U_terms"] == ["dl"] and _T[PARENTS[1]]["U_terms"] == ["dl", "fwd"]
# the target's U is the double logs between massless coloured legs alone (dl). On the parents only u u~ -> d d~ has them (one
# massless pair, or none, elsewhere: its ln^2(s_hat/|s_IJ|) is 0); its stored U also holds the forward term
# (7/6) ln^2(s_hat/|t|) (loop_factor), taken out here so that the two are the same quantity
DL_UUDD = POOL[PARENTS[1]][:, 4] - 7 / 6 * np.log(-POOL[PARENTS[1]][:, 1]) ** 2
assert DL_UUDD.max() < 0
_Z = {}


def runs():
    """{(arm, k, seed): predicted V/B on the pool's rows}, and the momenta on those rows. A run's rows are matched to the
    pool by V/B (both sorted), then each row's V/B and s_hat are asserted equal; the B2 file has no Born, so its rows are
    matched by momentum to a step 9 run's, and its V over that run's Born is asserted equal to the pool's V/B"""
    import matched as M
    z = np.load(os.path.join(DATA, "transfer_read_loopr.npz"), allow_pickle=True)
    e = np.load(os.path.join(DATA, "transfer_read_edge.npz"), allow_pickle=True)
    out, mom0, born0 = {}, None, None

    def same(v, what):
        r = np.abs(v - VB) / (np.abs(VB) + 1e-3)
        assert r.max() < 1e-2, (what, r.max())
    for a in ST9:
        for k in KS:
            for s in SEEDS:
                g = lambda f: z[M.STEPS["9"]["tags"][a](P, k, s) + "/" + f]
                v = g("vt") / g("born")
                o = np.empty(len(VB), int)
                o[np.argsort(VB)] = np.argsort(v)
                m = g("mom").reshape(len(VB), -1, 4)[o].astype(float)
                q = m[:, 0] + m[:, 1]
                same(v[o], (a, k, s))
                sh = np.abs((q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(1)) / POOL[P][:, 0] - 1)
                assert (sh < 1e-3).mean() > 0.99, (a, k, s)
                out[a, k, s] = (g("vp") / g("born"))[o]
                if mom0 is None:
                    mom0, born0 = m, g("born")[o]
    key = lambda m: np.lexsort(np.round(m.reshape(len(m), -1)[:, -6:], 3).T)
    for a in (*B2, *S35):
        for k in (KS if a in B2 else (4, 6)):
            for s in SEEDS:
                f = f"d{k}_{a}_s{s}/"
                m = e[f + "mom"].reshape(mom0.shape).astype(float)
                o = np.empty(len(VB), int)
                o[key(mom0)] = key(m)
                same(e[f + "vt"][o] / born0, f)
                out[a, k, s] = e[f + "vp"][o] / born0
    assert all(np.isfinite(v).all() for v in out.values())
    return out, mom0


R2 = lambda y, x: float(np.corrcoef(y, x)[0, 1] ** 2)
SLOPE = lambda y: float(np.polyfit(U, y, 1)[0])


def binmed(x, d, n=20):
    """the median of d in the n equal-count bins of x, per event"""
    o = np.empty(len(d))
    for i in np.array_split(np.argsort(x, kind="stable"), n):
        o[i] = np.median(d[i])
    return o


# functions of U fitted to one run's error d on V/B and taken out of it: what is left does not follow U. A straight line leaves
# most of what a network that goes flat at large logarithms misses (repo-reviewer), so the drawn one is `bins`; the null takes
# out the same number of parameters in s_hat
SHAPES = {"line": lambda d: np.polyval(np.polyfit(U, d, 1), U), "cubic": lambda d: np.polyval(np.polyfit(U, d, 3), U),
          "bins": lambda d: binmed(U, d), "null": lambda d: binmed(POOL[P][:, 0], d)}


def measures(vp):
    """one run: med|ln(|V_pred|/|V_true|)|, the same with a function of U (SHAPES) taken out of the error on V/B, MSE(ln|V|),
    the slope of predicted V/B on U, the share of the variance of (predicted - true) V/B on a line in U, and med|ln| in the
    quarter of events of largest and of smallest U"""
    l = np.log(np.abs(vp / VB))
    q = np.quantile(U, (0.25, 0.75))
    fix = {f"med_{n}": float(np.median(np.abs(np.log(np.abs((vp - f(vp - VB)) / VB))))) for n, f in SHAPES.items()}
    return {"med": float(np.median(np.abs(l))), **fix, "mse": float(np.mean(l ** 2)), "slope": SLOPE(vp), "onU": R2(vp - VB, U),
            "medhighU": float(np.median(np.abs(l[U > q[1]]))), "medlowU": float(np.median(np.abs(l[U < q[0]])))}


def cells(r):
    """{(arm, k): {measure: (median, lowest, highest) over the seeds}}"""
    return {(a, k): {m: tuple(float(f([r[a, k, s][m] for s in SEEDS])) for f in (np.median, min, max)) for m in r[a, k, 42]}
            for a, k in dict.fromkeys(q[:2] for q in r)}


def gains(r, num, den, f="med", ks=KS):
    """ln(num / den) of a measure, per (D_train, seed)"""
    return np.array([[np.log(r[num, k, s][f] / r[den, k, s][f]) for s in SEEDS] for k in ks])


def claims():
    """every number of par:uuddg-why, one JSON object (tools/verify_claims.py)"""
    o = {"slope_true": SLOPE(VB), "var_VB_on_U": R2(VB, U)}
    for n, u in [("target", U), ("uudd", DL_UUDD)]:
        o.update({f"U_{n}_p{q}": np.percentile(u, q) for q in (1, 5, 50, 95, 99)})
    o.update({f"target_below_uudd_p{q}": np.mean(U < np.percentile(DL_UUDD, q)) for q in (1, 5)})
    r = {k: measures(v) for k, v in runs()[0].items()}
    c = cells(r)
    for (a, k), m in c.items():
        for f, v in m.items():
            o.update({f"d{k}.{a}.{f}{w}": x for w, x in zip(("", "_min", "_max"), v)})
    for k in KS:
        for f in ("med", "mse"):
            o[f"d{k}.vb_over_vbu.{f}"] = c["ftvb", k][f][0] / c["ftvbsu", k][f][0]
            o[f"d{k}.vb_over_vbu_scratch.{f}"] = c["vb", k][f][0] / c["vbsu", k][f][0]
    # fine-tuned over from scratch, mean ln ratio over seeds; pooled over (D_train, seed) with the standard error
    G = {**{f"B2_{n}{f and '_' + f}": gains(r, a, "Sb2", "med" + (f and "_" + f)) for n, a in (("five", "Fb2CC"), ("tree", "PT"))
            for f in ("", *SHAPES)}, "srch_VB": gains(r, "ftvb", "vb"), "srch_VBU": gains(r, "ftvbsu", "vbsu")}
    for n, g in G.items():
        o.update({f"gain.{n}": g.mean(), f"gain.{n}_se": g.std(ddof=1) / g.size ** .5})
        o.update({f"d{k}.gain.{n}": x for k, x in zip(KS, g.mean(1))})
    for n, a, b in (("five_over_scratch", "F", "S"), ("five", "F", "Fb2CC"), ("scratch", "S", "Sb2")):   # the searched batch: over
        g = gains(r, a, b, ks=(4, 6))   # from scratch, and each network over itself at the fixed batch
        o.update({f"d{k}.small.{n}": x for k, x in zip((4, 6), g.mean(1))})
    sem = lambda a, k: np.std([np.log(r[a, k, s]["med"]) for s in SEEDS], ddof=1) / 3 ** .5
    for i, k in enumerate(KS):   # what taking U out does to the gain; the four arms' seed errors in quadrature
        o[f"d{k}.gain_change"] = G["srch_VBU"][i].mean() - G["srch_VB"][i].mean()
        o[f"d{k}.gain_change_se"] = sum(sem(a, k) ** 2 for a in SRCH) ** .5
    for key, v in json.load(open(GP)).items():
        o.update({f"gp.{key}{w}": x for w, x in zip(("", "_min", "_max"), v)} if isinstance(v, list) else {f"gp.{key}": v})
    out = {}
    for key, v in o.items():
        *path, last = key.split(".")
        d = out
        for q in path:
            d = d.setdefault(q, {})
        d[last] = float(v)
    print(json.dumps(out))


def figs():
    import subprocess
    r = runs()[0]
    c = cells({k: measures(v) for k, v in r.items()})
    TAG = {"Sb2": ("from scratch", "blue", "o"),
           "Fb2CC": ("fine-tuned from the parent on five\none-loop $2\\to2$ processes", "vermillion", "s"),
           "PT": ("fine-tuned from that parent with tree\n$u\\bar u\\to d\\bar dg$ added", "purple", "D"),   # pt_transfer's names
           "S": ("from scratch,\nbatch four times smaller", "sky", "^"),   # at 10^2 and 10^3 only
           "ftvb": ("fine-tuned from the parent on five,\nbatch four times smaller", "orange", "v")}
    arms = {"par": {"label": "true, $u\\bar u\\to d\\bar d$ (in the pretraining)", "color": "grey", "marker": "x", "ms": 5, "line": None},
            "true": {"label": "true, $u\\bar u\\to d\\bar dg$", "color": "black", "marker": None, "lw": 2},
            **{a: {"label": l, "color": co, "marker": m, "ms": 5} for a, (l, co, m) in TAG.items()},
            "how": {"label": "marker: median of 3 seeds;\nbar: their lowest to highest", "color": "grey", "marker": "|", "ms": 10, "line": None, "key": True}}
    recs = []

    def binned(u, ys, n):
        """(median U, median y of each run) per equal-count bin of U"""
        for i in np.array_split(np.argsort(u, kind="stable"), n):
            yield float(np.median(u[i])), [float(np.median(y[i])) for y in ys]
    recs += [{"panel": 0, "arm": "par", "x": x, "y": y[0]} for x, y in binned(DL_UUDD, [POOL[PARENTS[1]][:, 3]], 10)]
    recs += [{"panel": 0, "arm": "true", "x": x, "y": y[0]} for x, y in binned(U, [VB], 10)]
    for a in TAG:
        for x, y in () if (a, 5) not in c else binned(U, [r[a, 5, s] for s in SEEDS], 10):
            m = float(np.median(y))
            recs.append({"panel": 0, "arm": a, "x": x, "y": m, "yerr": [m - min(y), max(y) - m]})
        for k in (k for k in KS if (a, k) in c):
            for i, f in ((1, "med"), (2, "med_bins")):
                m, lo, hi = c[a, k][f]
                recs.append({"panel": i, "arm": a, "x": 10 ** (k / 2 + {"Sb2": -.045, "Fb2CC": -.015, "PT": .015, "S": .045, "ftvb": .075}[a]), "y": m, "yerr": [m - lo, hi - m]})
    LAB = r"$u\bar u\to d\bar dg$, one loop"
    YL = [0.006, 2.5]   # one y range for the two error panels, so they compare by eye
    specs = [{"kind": "panels", "out": os.path.join(FIG, "why_logs"), "records": recs, "arms": arms, "sharey": False,
              "panels": [{"label": r"$D_{\rm train}=10^{2.5}$", "xlabel": r"$U$", "ylabel": r"$V/B$"},
                         {"label": "as trained", "xlabel": r"$D_{\rm train}$", "xscale": "log", "yscale": "log", "ylim": YL,
                          "ylabel": r"$\mathrm{med}\,|\ln(|V_{\rm pred}|/|V_{\rm true}|)|$ (test)"},
                         {"label": "error that follows $U$ taken out", "xlabel": r"$D_{\rm train}$", "xscale": "log", "yscale": "log", "ylim": YL,
                          "ylabel": r"$\mathrm{med}\,|\ln(|V'_{\rm pred}|/|V_{\rm true}|)|$ (test)"}],
              "legend_spare": True, "ncols": 2, "panel_loc": "upper left"}]
    T9 = {"vb": ("from scratch on $V/B$", "blue", "o"), "vbsu": ("from scratch on $V/B-U$", "sky", "o"),
          "ftvb": ("fine-tuned on $V/B$", "vermillion", "s"), "ftvbsu": ("fine-tuned on $V/B-U$", "orange", "s")}
    arms = {a: {"label": l, "color": co, "marker": m, "ms": 5} for a, (l, co, m) in T9.items()}
    recs = [{"panel": i, "arm": a, "x": 10 ** (k / 2), "y": c[a, k][f][0], "yerr": [c[a, k][f][0] - c[a, k][f][1], c[a, k][f][2] - c[a, k][f][0]]}
            for i, f in enumerate(("med", "mse")) for a in T9 for k in KS]
    specs.append({"kind": "panels", "out": os.path.join(FIG, "why_vbu"), "records": recs, "arms": arms, "sharey": False,
                  "panels": [{"label": LAB, "ylabel": r"$\mathrm{med}\,|\ln(|V_{\rm pred}|/|V_{\rm true}|)|$ (test)"},
                             {"label": "", "ylabel": r"MSE$(\ln|V|)$ (test)"}],
                  "xlabel": r"$D_{\rm train}$", "xscale": "log", "yscale": "log", "ncols": 2, "legend": "lower left"})
    for sp in specs:
        f = os.path.join(DATA, "uuddg_specs", os.path.basename(sp["out"]) + ".json")
        json.dump(sp, open(f, "w"), indent=0)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


def gp():
    """what the exact V/B (or V/B - U) of a 2 -> 2 process, at four ways of taking the gluon out of the kinematics, adds to
    a Gaussian process on the target's invariants: trained on n of the target's test events, read on 3000 others"""
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    m = runs()[1]
    dot = lambda a, b: a[:, 0] * b[:, 0] - (a[:, 1:] * b[:, 1:]).sum(1)
    s = 2 * dot(m[:, 0], m[:, 1])
    x = {(i, j): np.maximum(2 * np.abs(dot(m[:, i], m[:, j])) / s, 1e-9) for i in range(5) for j in range(i + 1, 5)}
    sh = POOL[P][:, 0]
    cl = lambda f: np.clip(f, 1e-9, 1 - 1e-9)
    # -t/s of the 2 -> 2 process: from the incoming quark or antiquark, with or without the gluon's share
    red = [cl(f) for f in (x[0, 2] / (x[0, 2] + x[0, 3]), x[1, 3] / (x[1, 3] + x[1, 2]),
                           x[0, 2] / (x[0, 2] + x[0, 3] + x[0, 4]), x[1, 3] / (x[1, 3] + x[1, 2] + x[1, 4]))]
    base = np.stack([np.log(v) for k, v in x.items() if k != (0, 1)] + [np.log(sh)], 1)
    out = {}

    def parent(name, kind):
        a = POOL[name]
        y = a[:, 3] - (a[:, 4] if kind == "VBU" else 0)
        F = lambda t, e: np.c_[np.log(t), np.log1p(-t), np.log(e)]
        X = F(cl(-a[:, 1]), a[:, 0])   # stu_corner stores t/s_hat
        r = np.random.default_rng(0).permutation(len(y))
        tr, te = r[:2000], r[2000:]
        mu, sd = X.mean(0), X.std(0)
        g = GaussianProcessRegressor(ConstantKernel(1.) * RBF(np.full(3, 2.), (.05, 1e3)) + WhiteKernel(1e-4, (1e-9, 1))).fit(
            (X[tr] - mu) / sd, (y[tr] - y.mean()) / y.std())
        f = lambda t, e: g.predict((F(t, e) - mu) / sd) * y.std() + y.mean()
        out[f"{kind}.r2_{name}"] = float(1 - np.mean((f(cl(-a[te, 1]), a[te, 0]) - y[te]) ** 2) / y[te].var())
        return np.column_stack([f(t, sh) for t in red])

    def fit(F, y, n, seed):
        r = np.random.default_rng(seed).permutation(len(y))
        tr, te = r[:n], r[2000:]
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9
        g = GaussianProcessRegressor(ConstantKernel(1.) * RBF(np.full(F.shape[1], 3.), (.1, 1e3)) + WhiteKernel(1e-3, (1e-8, 1))).fit(
            (F[tr] - mu) / sd, (y[tr] - np.median(y[tr])) / y[tr].std())
        return te, g.predict((F[te] - mu) / sd) * y[tr].std() + np.median(y[tr])
    for kind, off in (("VB", 0 * U), ("VBU", U)):
        sets = {"base": base, "uudd": np.column_stack([base, parent(PARENTS[1], kind)]), "uuZZ": np.column_stack([base, parent(PARENTS[2], kind)])}
        for n, draws in ((100, 8), (316, 8), (1000, 2)):   # shortcut: two draws at 1000, the fit's cost grows as n^3
            for a, F in sets.items():
                o = []
                for seed in range(draws):
                    te, p = fit(F, VB - off, n, seed)
                    o.append(np.median(np.abs(np.log(np.abs((p + off[te]) / VB[te])))))
                out[f"{kind}.n{n}.{a}"] = [float(np.median(o)), float(min(o)), float(max(o))]
                print(kind, n, a, np.round(out[f"{kind}.n{n}.{a}"], 4), flush=True)
    json.dump(out, open(GP, "w"), indent=1)


if __name__ == "__main__":
    {"claims": claims, "figs": figs, "gp": gp}[sys.argv[1]]()
