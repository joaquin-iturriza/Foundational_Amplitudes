"""fg_preproc, sec:fg-pair: two of Joaquin's questions answered from the catalog_v4 F_g / F_R pair's zero-shot reads.

Q1 (2026-12-14, "It's not clear to me why F_R's guess would be close but break on F_g"): the level of T = ln(|M|^2/F)
of a held-out probe, guessed by a linear fit of the trained processes' median T on particle content (fails.py
content_fit), is close for T_R and far for T_g. Each probe's miss med T - T_hat is split as the miss of T_R plus the
misses of the coupling part ln F_P - ln F_g and of the propagator part ln F_R - ln F_P (each fitted the same way,
data/fg_factors.json), and refitted with content x [external gluon] terms (F_g changes form when a gluon is external:
its antenna then takes the lines between quark lines, so a species' effect on ln F_g depends on the gluon).

Q2 (2026-12-08, the supervisor: "now we are basically training only on the interference terms"): per event
T_g = ln(C/I) + (T_g - ln(C/I)), C and I the coherent and incoherent sums over diagrams (interference.py fetch --read:
MadGraph on every row of the read's own pools, data/interf_read_<p>.json), matched by pool row to the zero-shot
predictions (per_event.py, data/per_event.json); Delta = ln(|M|^2_pred/|M|^2_true).

    python analysis/fg_preproc/pair_why.py level      figs/fgpair_level_gluon, figs/fgpair_level_parts; prints numbers
    python analysis/fg_preproc/pair_why.py interf     figs/fgpair_interf_spread, figs/fgpair_interf_error; prints numbers
    python analysis/fg_preproc/pair_why.py claims     the numbers of docs/results.tex, one JSON line
    python analysis/fg_preproc/pair_why.py selftest
"""
import contextlib
import io
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA, FIGS = os.path.join(HERE, "data"), os.path.join(HERE, "figs")
sys.path.insert(0, HERE)
import fails as F  # noqa: E402

DRAW = True
DELTA = r"\Delta=\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})"


def draw(spec):
    if not DRAW:
        return
    p = spec["out"] + ".spec.json"
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools/plot.py"), p], check=True)


def ridge(X, y):
    return np.linalg.solve(X.T @ X + 0.1 * np.eye(X.shape[1]), X.T @ y)   # fails.content_fit's ridge


def feat_glu(pdgs):
    """content_features and the same multiplied by [an external gluon]: species effects allowed to differ with gluons"""
    f = F.content_features(pdgs)
    return np.concatenate([f, float(21 in pdgs) * f])


def level_data():
    pair, S, L = F.load()
    Fa = json.load(open(os.path.join(DATA, "fg_factors.json")))["processes"]
    rows = {x["name"]: x for x in S["rows"] if x["lr"] is not None and x["axis"] in S["design_sets"]}
    grp = {n: F.group(x, L[n]["pdgs"]) for n, x in rows.items()}
    tr = [n for n, v in L.items() if "T_g" in v and "train" in v["sets"] and not n.endswith("_loop")]   # content_fit's set
    Y = {"T_R": lambda n: L[n]["T_R"][2], "T_g": lambda n: L[n]["T_g"][2],
         "coup": lambda n: -Fa[n]["coup"][2], "prop": lambda n: -Fa[n]["prop"][2]}
    out = {}
    for fk, feat in (("add", F.content_features), ("glu", feat_glu)):
        X = np.array([feat(L[n]["pdgs"]) for n in tr])
        for k, f in Y.items():
            y = np.array([f(n) for n in tr])
            w = ridge(X, y)
            r = y - X @ w
            g = np.array([21 in L[n]["pdgs"] for n in tr])
            out[(fk, k, "rms")] = {"all": float(np.sqrt(np.mean(r ** 2))), "glu": float(np.sqrt(np.mean(r[g] ** 2))),
                                   "nog": float(np.sqrt(np.mean(r[~g] ** 2))), "n": len(tr), "n_glu": int(g.sum())}
            for n in rows:
                if n in Fa or k in ("T_R", "T_g"):
                    out[(fk, k, n)] = float(f(n) - feat(L[n]["pdgs"]) @ w)
    if (("add", "T_g", "rms")) in out:   # fails.content_fit is the additive fit: the same misses
        w, _, _ = F.content_fit(L, "T_g")
        n0 = F.NAMED[0]
        assert abs(out[("add", "T_g", n0)] - (L[n0]["T_g"][2] - F.content_features(L[n0]["pdgs"]) @ w)) < 1e-9
    off = {n: F.read(pair, rows[n]) for n in rows}
    return rows, grp, out, off


def eq_panels(spec, room=0.5):
    """a signed y = x scatter as kind "panels": equal x and y limits over every panel, y = x dashed (kind "diag" is
    log axes only); the legend lower right, in room opened under the data on both axes"""
    v = [d[k] for d in spec["records"] for k in ("x", "y")]
    lo, hi = min(v), max(v)
    lim = [lo - room * (hi - lo), hi + 0.05 * (hi - lo)]   # room under the data, on both axes, for the legend
    for i in range(len(spec["panels"])):
        spec["records"] += [{"panel": i, "arm": "diag", "x": lim[0], "y": lim[0]}, {"panel": i, "arm": "diag", "x": lim[1], "y": lim[1]}]
    spec["arms"]["diag"] = {"label": "$y=x$", "color": "grey", "marker": None, "line": "--"}
    return {"kind": "panels", "xlim": lim, "ylim": lim, "fixed_y": True, "panel_loc": "upper left",
            "legend": "lower right", "legend_panel": len(spec["panels"]) - 1, **spec}


LGROUPS = {0: "held out, no external gluon", 1: "held out, external gluons", 2: "held out, no trained neighbour"}


def level():
    from scipy.stats import spearmanr
    rows, grp, M, off = level_data()
    for fk in ("add", "glu"):
        for k in ("T_R", "T_g", "coup", "prop"):
            r = M[(fk, k, "rms")]
            print(json.dumps({"fit": fk, "y": k, "rms": round(r["all"], 2), "rms_glu": round(r["glu"], 2),
                              "rms_nog": round(r["nog"], 2), "n": r["n"], "n_glu": r["n_glu"]}))
    for gi, lab in LGROUPS.items():
        ns = [n for n, g in grp.items() if g == gi]
        d = {"group": gi, "n": len(ns)}
        for fk in ("add", "glu"):
            for k in ("T_R", "T_g"):
                d[f"{fk}_{k}_med_abs"] = round(float(np.median([abs(M[(fk, k, n)]) for n in ns])), 2)
            o = [off[n]["g"]["bias"] for n in ns]
            d[f"{fk}_rho_offg"] = round(float(spearmanr(o, [M[(fk, "T_g", n)] for n in ns]).statistic), 2)
        print(json.dumps(d))
    for n in F.NAMED[:3]:
        print(json.dumps({"probe": n, **{f"{fk}_{k}": round(M[(fk, k, n)], 2) for fk in ("add", "glu")
                                          for k in ("T_R", "T_g", "coup", "prop")},
                          "low_g": round(-off[n]["g"]["bias"], 2)}))
    # figure 1: per held-out tree probe, additive-fit miss (x) against the gluon-term fit's miss (y), one panel per target
    recs = []
    for i, k in enumerate(("T_R", "T_g")):
        for n, g in grp.items():
            if g in LGROUPS:
                recs.append({"panel": i, "arm": str(g), "x": round(M[("add", k, n)], 3), "y": round(M[("glu", k, n)], 3)})
    arms = {str(g): {"label": LGROUPS[g], "color": F.GSTYLE[g][0], "marker": F.GSTYLE[g][1], "line": "", "ms": 3}
            for g in LGROUPS}
    draw(eq_panels({"out": os.path.join(FIGS, "fgpair_level_gluon"), "arms": arms, "records": recs,
                    "panels": [{"label": F.ARMS["R"]["label"]}, {"label": F.ARMS["g"]["label"]}],
                    "xlabel": r"$\mathrm{med}\,T-\hat T(n_{\rm species})$",
                    "ylabel": r"$\mathrm{med}\,T-\hat T(n_{\rm species},\,n_{\rm species}[g])$"}))
    # figure 2: per held-out tree probe with an external gluon or without a trained neighbour, the parts' misses
    # (additive fit) against T_g's: a part on y = x carries T_g's miss
    recs = []
    pa = {"T_R": ("T_R", "C1", "o", r"$\ln|\mathcal{M}|^2-\ln F_R$"),
          "prop": ("propagators", "sky", "s", r"$\ln F_R-\ln F_P$, propagators"),
          "coup": ("couplings", "orange", "D", r"$\ln F_P-\ln F_g$, couplings")}
    for i, gi in enumerate((1, 2)):
        for n, g in grp.items():
            if g == gi and ("add", "prop", n) in M:
                for k in pa:
                    recs.append({"panel": i, "arm": k, "x": round(M[("add", "T_g", n)], 3), "y": round(M[("add", k, n)], 3)})
    draw(eq_panels({"out": os.path.join(FIGS, "fgpair_level_parts"), "records": recs,
                    "arms": {k: {"label": v[3], "color": v[1], "marker": v[2], "line": "", "ms": 3} for k, v in pa.items()},
                    "panels": [{"label": LGROUPS[1]}, {"label": LGROUPS[2]}],
                    "xlabel": r"$\mathrm{med}\,T_g-\hat T_g(n_{\rm species})$",
                    "ylabel": r"$\mathrm{med}\,y-\hat y(n_{\rm species})$"}, room=0.8))
    for gi in (1, 2):   # how much of T_g's miss each part carries: median |miss| and the least-squares slope on T_g's
        ns = [n for n, g in grp.items() if g == gi and ("add", "prop", n) in M]
        x = np.array([M[("add", "T_g", n)] for n in ns])
        print(json.dumps({"parts_group": gi, "n": len(ns), **{
            f"{k}_slope": round(float(np.polyfit(x, [M[("add", k, n)] for n in ns], 1)[0]), 2) for k in pa}}))


# ---------------------------------------------------------------- Q2: the interference term
IPROCS = [("v4_uux_wpwm", r"$u\bar u\to W^+W^-$"), ("dc_dux_wpwmwm", r"$d\bar u\to W^+W^-W^-$"),
          ("v4_ddx_aahz", r"$d\bar d\to\gamma\gamma HZ$"), ("dc_udx_wpwpwm", r"$u\bar d\to W^+W^+W^-$"),
          ("v4_ddx_wpwmzz", r"$d\bar d\to W^+W^-ZZ$"), ("dc_uux_zzz", r"$u\bar u\to ZZZ$"),
          ("dc_ddx_zzz", r"$d\bar d\to ZZZ$"), ("dc_ccx_zzz", r"$c\bar c\to ZZZ$"), ("dc_ssx_zzz", r"$s\bar s\to ZZZ$"),
          ("dc_ccx_zhh", r"$c\bar c\to ZHH$"), ("dc_ssx_wpemvex", r"$s\bar s\to W^+e^-\bar\nu_e$")]


def single_flow():
    """[(axis, probe)] of every held-out design-set probe of groups 0-2 with quark or antiquark beams and only
    colourless finals (no quark, top or gluon): one colour flow, so C / I is free of colour factors"""
    _, S, L = F.load()
    col = lambda q: 1 <= abs(q) <= 6 or q == 21
    out = []
    for x in S["rows"]:
        if x["lr"] is None or x["axis"] not in S["design_sets"]:
            continue
        pd = L[x["name"]]["pdgs"]
        if F.group(x, pd) in (0, 1, 2) and all(1 <= abs(q) <= 5 for q in pd[:2]) and not any(col(q) for q in pd[2:]):
            out.append((x["axis"], x["name"]))
    return out


def interf_data():
    pe = json.load(open(os.path.join(DATA, "per_event.json")))["probes"]
    _, S, _ = F.load()
    lr = {x["name"]: x for x in S["rows"] if x["axis"] != "val"}
    out = {}
    for p, lab in IPROCS:
        f = os.path.join(DATA, f"interf_read_{p}.json")
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        (k,) = [k for k in pe if k.split("/")[1] == p]
        e = pe[k]
        rows = np.array(e["rows"])
        a = {x: np.asarray(d[x], float)[rows] for x in ("lnM2", "lnANS", "lnC", "lnI", "lnFg", "lnFR", "sqrt_shat")}
        lm = np.asarray(e["lnM2"])
        assert np.abs(a["lnM2"] - lm).max() < 2e-3, (p, float(np.abs(a["lnM2"] - lm).max()))   # same events, row by row
        tg = lm - a["lnFg"]
        out[p] = {"label": lab, "Tg": tg, "TR": lm - a["lnFR"], "CI": a["lnC"] - a["lnI"], "rest": tg - (a["lnC"] - a["lnI"]),
                  "dg": np.asarray(e["pred_g"]) - lm, "dR": np.asarray(e["pred_R"]) - lm, "shat": a["sqrt_shat"],
                  "ans_check": float(np.abs(a["lnANS"] - a["lnM2"]).max()), "n_diag": d["n_diag"],
                  "m_g": lr[p]["m_g"], "m_R": lr[p]["m_R"], "lr": lr[p]["lr"]}
    return out


sig = lambda v: float((np.quantile(v, .84) - np.quantile(v, .16)) / 2)


def interf():
    from scipy.stats import spearmanr
    D = interf_data()
    order = sorted(D, key=lambda p: -D[p]["lr"])   # F_g's worst first
    per = []
    for p in order:
        d = D[p]
        x = {"proc": p, "n": len(d["Tg"]), "n_diag": d["n_diag"], "ans_check": round(d["ans_check"], 4),
             "lr": round(d["lr"], 3), "m_g": round(d["m_g"], 3), "m_R": round(d["m_R"], 3),
             "sd_Tg": round(sig(d["Tg"]), 2), "sd_CI": round(sig(d["CI"]), 2), "sd_rest": round(sig(d["rest"]), 2),
             "sd_TR": round(sig(d["TR"]), 2), "med_CI": round(float(np.median(d["CI"])), 2),
             "corr_CI_rest": round(float(np.corrcoef(d["CI"], d["rest"])[0, 1]), 2) if d["CI"].std() > 0 else None}
        ad = np.abs(d["dg"] - np.median(d["dg"]))
        ci = np.abs(d["CI"] - np.median(d["CI"]))
        x["rho_absdg_absCI"] = round(float(spearmanr(ad, ci).statistic), 2) if d["CI"].std() > 0 else None
        x["rho_absdR_absCI"] = round(float(spearmanr(np.abs(d["dR"] - np.median(d["dR"])), ci).statistic), 2) \
            if d["CI"].std() > 0 else None
        q = np.quantile(d["shat"], [0, .2, .4, .6, .8, 1])   # sqrt(s_hat) quintiles of these events
        b = np.clip(np.searchsorted(q, d["shat"], side="right") - 1, 0, 4)
        x["region"] = [{"sd_CI": round(sig(d["CI"][b == i]), 2), "m_g": round(float(np.median(np.abs(d["dg"][b == i]))), 3),
                        "m_R": round(float(np.median(np.abs(d["dR"][b == i]))), 3)} for i in range(5)]
        x["rho_region_sdCI_lr"] = round(float(spearmanr([r["sd_CI"] for r in x["region"]],
                                                        [np.log10(r["m_g"] / r["m_R"]) for r in x["region"]]).statistic), 2)
        per.append(x)
        print(json.dumps(x))
    lrs, sci = [x["lr"] for x in per], [x["sd_CI"] for x in per]
    print(json.dumps({"procs": len(per), "rho_lr_sdCI": round(float(spearmanr(lrs, sci).statistic), 2),
                      "n_sdCI_gt_sdTg": sum(x["sd_CI"] > x["sd_Tg"] for x in per),
                      "n_with_interference": sum(x["sd_CI"] > 0 for x in per),
                      **{f"{k}_{f.__name__}": f(x[k] for x in per) for k in ("corr_CI_rest", "rho_absdg_absCI", "rho_absdR_absCI")
                         for f in (min, max)},
                      "sd_ratio_CI_Tg_min": round(min(x["sd_CI"] / x["sd_Tg"] for x in per), 1),
                      "sd_ratio_CI_Tg_max": round(max(x["sd_CI"] / x["sd_Tg"] for x in per), 1),
                      "ans_check_max": max(x["ans_check"] for x in per)}))
    # figure 1: per process, the spread over events of T_g, of ln(C/I) and of T_g - ln(C/I) (each minus its median)
    recs = []
    for gi, p in enumerate(order):
        for arm, v in (("Tg", D[p]["Tg"]), ("CI", D[p]["CI"]), ("rest", D[p]["rest"])):
            recs += [{"arm": arm, "group": gi, "y": round(float(u), 3)} for u in v - np.median(v)]
    groups = [f"{D[p]['label']}, " + rf"$m_g/m_R={D[p]['m_g'] / D[p]['m_R']:.2f}$" for p in order]
    draw({"kind": "box", "out": os.path.join(FIGS, "fgpair_interf_spread"), "records": recs, "groups": groups,
          "arms": {"Tg": {"label": r"$\ln(|\mathcal{M}|^2/F_g)$, the $F_g$ target", "color": "C0"},
                   "CI": {"label": r"$\ln(C/I)$, the interference", "color": "orange", "hatch": "////"},
                   "rest": {"label": r"$\ln(|\mathcal{M}|^2/F_g)-\ln(C/I)$", "color": "sky", "hatch": "...."}},
          "xlabel": r"$y-\mathrm{med}\,y$ over events", "row_in": 0.45, "legend": "upper right", "xscale": "symlog",
          "xlinthresh": 1.0, "xlim": [-30, 30], "xticks": [-10, -1, 0, 1, 10],
          "xticklabels": ["$-10$", "$-1$", "$0$", "$1$", "$10$"]})
    # figure 2: per sqrt(s_hat) quintile, m of each run against the spread of ln(C/I) there, one panel per process
    show = [p for p in order if D[p]["CI"].std() > 0][:3] + ["dc_ddx_zzz"]
    recs = []
    for i, p in enumerate(show):
        x = next(r for r in per if r["proc"] == p)
        for arm in ("g", "R"):
            recs += [{"panel": i, "arm": arm, "x": r["sd_CI"], "y": r["m_" + arm]} for r in x["region"]]
    draw({"kind": "panels", "out": os.path.join(FIGS, "fgpair_interf_error"), "records": recs,
          "panels": [{"label": D[p]["label"]} for p in show], "ncols": 2, "sharey": False,
          "arms": {"g": {"label": "trained on " + F.ARMS["g"]["label"], "color": "C0", "marker": "o"},
                   "R": {"label": "trained on " + F.ARMS["R"]["label"], "color": "C1", "marker": "s", "open": True}},
          "xlabel": r"$(q_{84}-q_{16})/2$ of $\ln(C/I)$ in a $\sqrt{\hat s}$ quintile",
          "ylabel": rf"$\mathrm{{med}}\,|\Delta|$", "yscale": "log", "legend": "lower right", "legend_panel": 3})
    return per


def claims():
    global DRAW
    DRAW = False
    out = {}
    for name, fn in (("level", level), ("interf", interf)):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            fn()
        for line in buf.getvalue().splitlines():
            d = json.loads(line)
            if "fit" in d:
                out.setdefault("rms", {})[f"{d['fit']}_{d['y']}"] = d
            elif "group" in d:
                out.setdefault("lgroup", {})[str(d["group"])] = d
            elif "probe" in d:
                out.setdefault("probe", {})[d["probe"]] = d
            elif "parts_group" in d:
                out.setdefault("parts", {})[str(d["parts_group"])] = d
            elif "proc" in d:
                out.setdefault("proc", {})[d["proc"]] = d
            else:
                out["interf"] = d
    print(json.dumps(out))


def selftest():
    f = feat_glu([2, -2, 23, 21])
    assert len(f) == 2 * len(F.content_features([2, -2, 23, 21])) and f[len(f) // 2:].sum() == F.content_features([2, -2, 23, 21]).sum()
    assert feat_glu([2, -2, 23])[len(f) // 2:].sum() == 0
    X = np.c_[np.arange(10.0), np.ones(10)]
    assert np.allclose(ridge(X, 2 * X[:, 0] + 1), [2, 1], atol=0.05)
    assert abs(sig(np.random.default_rng(0).normal(0, 2, 200000)) - 2) < 0.03
    print("selftest ok")


if __name__ == "__main__":
    {"level": level, "interf": interf, "claims": claims, "selftest": selftest}[sys.argv[1]]()
