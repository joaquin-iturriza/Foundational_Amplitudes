"""Figures of KIT's two-loop datasets (plan kit_twoloop_data; Joaquin 2026-12-04: "Can you look into the 2 loop data?
Make sure it makes sense, show me how it looks like, etc?").

Writes one tools/plot.py spec per figure and draws it; specs and figures go to backups/kit_2026-12-04/figs (gitignored:
they hold KIT's confidential values).

    .venv-cpu/bin/python analysis/kit_twoloop/figs.py [name ...]     (no name: every figure)
"""
import json, os, subprocess, sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from checks import D2L, KIT, groups, pairs_y   # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
FIGS = os.path.join(KIT, "figs")
TT = {"gg": r"$gg\to t\bar t$", "uu": r"$q\bar q\to t\bar t$"}
BETA = r"$\beta=\sqrt{1-4m_t^2/s}$"
SPLIT_TT = {"bulk_train/bulk": ("train", "blue", "o"), "bulk_test/bulk": ("bulk test", "green", "s"),
            "hard_test/threshold_beta_0.0125_0.05": ("threshold test", "vermillion", "^"),
            "hard_test/threshold_beta_0.05_0.1": ("threshold test", "vermillion", "^"),
            "hard_test/threshold_beta_0.1_0.2": ("threshold test", "vermillion", "^"),
            "hard_test/high_energy_beta_0.999": ("high-energy test", "purple", "D")}


def draw(name, spec):
    os.makedirs(FIGS, exist_ok=True)
    spec["out"] = os.path.join(FIGS, name)
    f = os.path.join(FIGS, name + ".spec.json")
    json.dump(spec, open(f, "w"))
    sys.stdout.flush()   # our lines out before plot.py writes to the same stdout
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


def scatter_arms(split_map):
    arms = {}
    for _, (lab, col, mk) in split_map.items():
        arms.setdefault(lab, {"label": lab, "color": col, "marker": mk, "line": "", "ms": 2})
    return arms


def tt_ratio_beta(ch):
    h = h5py.File(os.path.join(D2L, f"ho_{ch}_tt.h5"), "r")
    recs = [{"arm": SPLIT_TT[k][0], "x": float(b), "y": float(r)} for k, g in groups(h).items()
            for b, r in zip(g["singular_var"][:], g["ratio_to_born"][:])]
    return {"kind": "metric", "records": recs, "arms": scatter_arms(SPLIT_TT), "process": TT[ch],
            "xlabel": BETA, "ylabel": r"$A^{(2)}/A^{(0)}$", "yscale": "symlog", "ylinthresh": 10, "room": True,
            "legend": "lower right", "process_loc": "upper right"}


FIGURES = {"tt_gg_ratio_beta": lambda: tt_ratio_beta("gg"), "tt_qq_ratio_beta": lambda: tt_ratio_beta("uu")}


BETA_IDX = (0, 3, 7, 15, 39, 63, -2, -1)   # positions in the sorted distinct beta lines (first, threshold bins, bulk, last)
SEQ = ["#440154", "#46327e", "#365c8d", "#277f8e", "#1fa187", "#4ac16d", "#a0da39", "#fde725"]


def tt_ratio_cos(ch):
    h = h5py.File(os.path.join(D2L, f"ho_{ch}_tt.h5"), "r")
    recs, arms = [], {}
    lines = np.unique(np.round(np.concatenate([g["singular_var"][:] for g in groups(h).values()]), 6))
    BETA_LINES = [float(lines[i]) for i in BETA_IDX]
    for g in groups(h).values():
        for b, c, r in zip(g["singular_var"][:], g["cos_theta"][:], g["ratio_to_born"][:]):
            for i, L in enumerate(BETA_LINES):
                if abs(b - L) < 1e-6:
                    recs.append({"arm": f"b{i}", "x": float(c), "y": float(r)})
    for i, L in enumerate(BETA_LINES):
        arms[f"b{i}"] = {"label": None, "color": SEQ[i], "marker": "o", "ms": 2}
    return {"kind": "metric", "records": recs, "arms": arms, "process": TT[ch], "xlabel": r"$\cos\theta$",
            "ylabel": r"$A^{(2)}/A^{(0)}$", "yscale": "symlog", "ylinthresh": 10,
            "cbar": {"label": r"$\beta$", "colors": SEQ, "ticklabels": [str(L) for L in BETA_LINES]}}


def tt_A_beta():
    recs = []
    arms = {"A2gg": {"label": r"$A^{(2)}$, $gg$", "color": "blue", "marker": "o", "line": "", "ms": 2},
            "A0gg": {"label": r"$A^{(0)}$, $gg$", "color": "sky", "marker": "o", "line": "", "ms": 2},
            "A2uu": {"label": r"$A^{(2)}$, $q\bar q$", "color": "vermillion", "marker": "s", "line": "", "ms": 2},
            "A0uu": {"label": r"$A^{(0)}$, $q\bar q$", "color": "orange", "marker": "s", "line": "", "ms": 2}}
    for ch in ("gg", "uu"):
        h = h5py.File(os.path.join(D2L, f"ho_{ch}_tt.h5"), "r")
        for g in groups(h).values():
            for b, a2, a0 in zip(g["singular_var"][:], g["twoloop_A"][:], g["born_A"][:]):
                recs += [{"arm": "A2" + ch, "x": float(b), "y": float(a2)}, {"arm": "A0" + ch, "x": float(b), "y": float(a0)}]
    return {"kind": "metric", "records": recs, "arms": arms, "xlabel": BETA,   # the legend names both processes
            "ylabel": r"$A^{(2)}$, $A^{(0)}$", "yscale": "symlog", "ylinthresh": 0.01, "ylim": [-30, 3000],
            "legend": "upper left", "ncol": 2}


def sgnlog(v):
    return np.sign(v) * np.log10(1 + np.abs(v))


def hist_recs(arm, v, edges, steps=False):
    c, _ = np.histogram(v, edges)
    if steps:   # each bin as a flat step across its width; an empty bin is NaN, so no line crosses it
        return [{"arm": arm, "x": float(e), "y": float(n) if n > 0 else float("nan")}
                for lo, hi, n in zip(edges[:-1], edges[1:], c) for e in (lo, hi)]
    x = (edges[:-1] + edges[1:]) / 2
    return [{"arm": arm, "x": float(a), "y": float(n)} for a, n in zip(x, c) if n > 0]


def hist_spec(series, xlabel, process, n_bins=60, transform=sgnlog, steps=False):
    """series: [(arm, label, colour, values)]; counts per bin on a log axis, bins on the union of the arms."""
    vals = [transform(np.asarray(v)) for *_, v in series]
    edges = np.linspace(min(v.min() for v in vals), max(v.max() for v in vals), n_bins + 1)
    recs, arms = [], {}
    for (arm, lab, col, _), v in zip(series, vals):
        recs += hist_recs(arm, v, edges, steps)
        arms[arm] = {"label": lab, "color": col, "marker": None, "line": "-"}
    return {"kind": "metric", "records": recs, "arms": arms, "process": process, "xlabel": xlabel,
            "ylabel": "points per bin", "yscale": "log", "room": True}


def tt_ratio_hist():
    s = []
    for ch, lab, col in (("gg", r"$gg\to t\bar t$", "blue"), ("uu", r"$q\bar q\to t\bar t$", "vermillion")):
        h = h5py.File(os.path.join(D2L, f"ho_{ch}_tt.h5"), "r")
        s.append((ch, lab, col, np.concatenate([g["ratio_to_born"][:] for g in groups(h).values()])))
    sp = hist_spec(s, r"$\mathrm{sgn}(R)\log_{10}(1+|R|)$, $R=A^{(2)}/A^{(0)}$", None, 40, steps=True)
    sp.pop("process")
    return sp


HH = r"$gg\to HH$"
MHH = r"$m_{HH}$ [GeV]"
SPLIT_HH = {"bulk_train/bulk": ("train", "blue", "o"), "bulk_test/bulk": ("bulk test", "green", "s"),
            "hard_test/top_threshold_mHH_340_360": ("top-threshold test", "vermillion", "^"),
            "hard_test/high_energy_mHH_1600_5600": ("high-energy test", "purple", "D"),
            "aux/he_grid_mHH_below_1600": ("extended grid", "grey", "x")}


def hh_scatter(key, ylabel, yscale="log", splits=None, f=lambda g, k: g[k][:], **kw):
    h = h5py.File(os.path.join(D2L, "ho_gg_hh.h5"), "r")
    recs = []
    sm = {k: v for k, v in SPLIT_HH.items() if splits is None or k in splits}
    for k, g in groups(h).items():
        if k in sm:
            recs += [{"arm": sm[k][0], "x": float(m), "y": float(y)} for m, y in zip(g["singular_var"][:], f(g, key))]
    sp = {"kind": "metric", "records": recs, "arms": scatter_arms(sm), "process": HH, "xlabel": MHH,
          "ylabel": ylabel, "yscale": yscale, "room": True}
    sp.update(kw)
    return sp


def hh_ours():
    """our loop-induced gg -> HH |M|^2 over hhgrid's Born.grid at our points, both at alpha_s(m_HH/2)
    (checks.overlap, which gives the binned numbers)."""
    from scipy.interpolate import CloughTocher2DInterpolator
    from checks import alpha_s, OUT
    h = h5py.File(os.path.join(D2L, "ho_gg_hh.h5"), "r")
    G = [h[k] for k in ("bulk_train/bulk", "bulk_test/bulk", "hard_test/top_threshold_mHH_340_360")]
    pts = np.concatenate([np.c_[g["singular_var"][:], g["cos_theta"][:]] for g in G])
    interp = CloughTocher2DInterpolator(pts, np.log(np.concatenate([g["born"][:] for g in G])))
    v = json.load(open(os.path.join(OUT, "ours_site.json")))["v4_gg_hh_loop_250-6000GeV"]
    m, c, a = np.array(v["sqrt_s"]), np.abs(np.array(v["cos"])), np.array(v["alphas"])
    q = np.array(v["target"]) / np.exp(interp(m, c)) * (np.array([alpha_s(x / 2) for x in m]) / a) ** 2
    ok = np.isfinite(q)
    recs = [{"arm": "r", "x": float(x), "y": float(y)} for x, y in zip(m[ok], q[ok])]
    return {"kind": "metric", "records": recs, "process": HH, "xlabel": MHH,
            "arms": {"r": {"label": "ours, $m_t=172.5$ GeV,\nover hhgrid, $m_t=173$ GeV", "color": "blue", "marker": "o",
                           "line": "", "ms": 2}},
            "ylabel": r"$\frac{|\mathcal{M}|^2_{\rm ours}}{B_{\rm hhgrid}}\,\frac{\alpha_s^2(m_{HH}/2)}{\alpha_{s,\rm ours}^2}$",
            "yscale": "log", "ylim": [0.05, 50], "process_loc": "lower right"}


UU = r"$e^+e^-\to u\bar ugg$"
FAM = {"soft": ("soft gluon, $x$", "vermillion", "o"), "coll_qg": (r"$q\to qg$ collinear, $y$", "blue", "s"),
       "coll_gg": (r"$g\to gg$ collinear, $y$", "green", "^")}
SVAR = r"$x=2E_g/\sqrt{s}$, $y=s_{ab}/s$"


def uu_file():
    return h5py.File(os.path.join(D2L, "ho_ee_uugg.h5"), "r")


def binned(arm, x, y, edges, t=lambda v: v):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi)
        if m.sum() < 10:
            continue
        q16, q50, q84 = t(np.quantile(y[m], [.16, .5, .84]))   # a monotonic t keeps the quantiles
        out.append({"arm": arm, "x": float(np.sqrt(lo * hi)), "y": float(q50), "yerr": [float(q50 - q16), float(q84 - q50)]})
    return out


def uu_limits(f, ylabel, yscale="symlog", lt=10, ylim=None, t=lambda v: v):
    h, recs = uu_file(), []
    edges = np.logspace(-7, -2, 16)
    for fam in FAM:
        ks = [k for k in groups(h) if k.startswith("hard_test/" + fam)]
        x = np.concatenate([h[k]["singular_var"][:] for k in ks])
        y = np.concatenate([f(h[k]) for k in ks])
        recs += binned(fam, x, y, edges, t)
    arms = {k: {"label": v[0], "color": v[1], "marker": v[2]} for k, v in FAM.items()}
    return {"kind": "metric", "records": recs, "arms": arms, "process": UU, "xlabel": SVAR, "ylabel": ylabel,
            "xscale": "log", "yscale": yscale, "ylinthresh": lt, "ylim": ylim, "legend": "upper right",
            "process_loc": "lower right"}


def uu_bulk_ymin():
    g = uu_file()["bulk_train/bulk"]
    y = pairs_y(g["momenta"][:])
    ymin = np.min(list(y.values()), 0)
    edges = np.logspace(-2, np.log10(ymin.max()) + 1e-9, 13)
    recs = binned("H1", ymin, g["H1"][:], edges, sgnlog) + binned("H2", ymin, g["H2"][:], edges, sgnlog)
    return {"kind": "metric", "records": recs, "process": UU,
            "arms": {"H2": {"label": r"$H^{(2)}$", "color": "vermillion", "marker": "s"},   # drawn first: H1 on top
                     "H1": {"label": r"$H^{(1)}$", "color": "blue", "marker": "o"}},
            "xlabel": r"$y_{\min}=\min_{ij} s_{ij}/s$", "ylabel": r"$\mathrm{sgn}(H)\log_{10}(1+|H|)$", "xscale": "log",
            "room": True}


def uu_H2_hist():
    h = uu_file()
    s = [("bulk", "bulk", "black", h["bulk_train/bulk"]["H2"][:])]
    for fam, k in (("soft", "soft_x_1e-07_1e-06"), ("coll_qg", "coll_qg_y_1e-07_1e-06"), ("coll_gg", "coll_gg_y_1e-07_1e-06")):
        lab = {"soft": r"soft, $x<10^{-6}$", "coll_qg": r"$q\to qg$, $y<10^{-6}$", "coll_gg": r"$g\to gg$, $y<10^{-6}$"}[fam]
        s.append((fam, lab, FAM[fam][1], h["hard_test/" + k]["H2"][:]))
    sp = hist_spec(s, r"$\mathrm{sgn}(H^{(2)})\log_{10}(1+|H^{(2)}|)$", UU, steps=True)
    sp.update({"room": False, "ylim": [0.5, 1e7], "legend": "upper right", "process": None})
    return sp


def uu_born_hist():
    h = uu_file()
    G = groups(h)
    s = [("bulk", "bulk", "black", np.concatenate([G[k]["born_lc"][:] / G[k]["me2_mg_full_colour"][:] for k in G if k.startswith("bulk")]))]
    for fam in FAM:
        ks = [k for k in G if k.startswith("hard_test/" + fam)]
        s.append((fam, FAM[fam][0].split(",")[0], FAM[fam][1],
                  np.concatenate([G[k]["born_lc"][:] / G[k]["me2_mg_full_colour"][:] for k in ks])))
    sp = hist_spec(s, r"$B_{\rm LC}/|\mathcal{M}|^2_{\rm MG,\,full\,colour}$", UU, transform=lambda v: v, steps=True)
    sp.update({"room": False, "ylim": [0.5, 1e7], "legend": "upper right", "process": None})
    return sp


def uu_azimuth():
    h, recs = uu_file(), []
    arms = {}
    for (k, lab), col in zip((("azimuth_gg_y_0.001", r"$y=10^{-3}$"), ("azimuth_gg_y_1e-05", r"$y=10^{-5}$"),
                              ("azimuth_gg_y_1e-07", r"$y=10^{-7}$")), ("green", "blue", "vermillion")):
        g = h["hard_test/" + k]
        grp, phi, H2 = g["group"][:], g["phi"][:], g["H2"][:]
        rel = np.empty_like(H2)
        for i in np.unique(grp):
            m = grp == i
            rel[m] = H2[m] / np.mean(H2[m])
        for p in np.unique(np.round(phi, 9)):
            m = np.isclose(phi, p, atol=1e-9)
            q16, q50, q84 = np.quantile(rel[m], [.16, .5, .84])
            recs.append({"arm": k, "x": float(p), "y": float(q50), "yerr": [float(q50 - q16), float(q84 - q50)]})
        arms[k] = {"label": lab, "color": col, "marker": "o"}
    return {"kind": "metric", "records": recs, "arms": arms, "process": UU, "xlabel": r"$\phi$",
            "ylabel": r"$H^{(2)}(\phi)/\langle H^{(2)}\rangle_\phi$", "room": True}


FIGURES.update({
    "tt_gg_ratio_cos": lambda: tt_ratio_cos("gg"), "tt_qq_ratio_cos": lambda: tt_ratio_cos("uu"),
    "tt_A_beta": tt_A_beta, "tt_ratio_hist": tt_ratio_hist,
    "hh_ratio_mhh": lambda: hh_scatter("ratio_to_born", r"$V/B$", splits=list(SPLIT_HH)[:3]),
    "hh_virt_mhh": lambda: hh_scatter("virt_fin_noas", r"$V_{\rm fin}/\alpha_s^2$", "symlog", ylinthresh=1e-3,
                                      room=False, ylim=[-0.05, 30], legend="upper right", process_loc="upper left"),
    "hh_relerr_mhh": lambda: hh_scatter("virt_fin_noas", r"$\delta V_{\rm fin}/|V_{\rm fin}|$", "log",
                                        f=lambda g, k: np.abs(g["virt_fin_noas_err"][:] / g[k][:])),
    "hh_ours_over_kit": hh_ours,
    "uugg_H2_limits": lambda: uu_limits(lambda g: g["H2"][:], r"$\mathrm{sgn}(H^{(2)})\log_{10}(1+|H^{(2)}|)$",
                                         "linear", t=sgnlog),
    "uugg_H1_limits": lambda: uu_limits(lambda g: g["H1"][:], r"$H^{(1)}$", ylim=[-1e4, 1e5]),
    "uugg_H2_over_H1sq": lambda: uu_limits(lambda g: g["H2"][:] / (g["H1"][:] ** 2 / 2),
                                           r"$H^{(2)}/(\frac{1}{2}H^{(1)\,2})$", "symlog", 1, [-1e4, 1e5]),
    "uugg_bulk_ymin": uu_bulk_ymin, "uugg_H2_hist": uu_H2_hist, "uugg_born_ratio_hist": uu_born_hist,
    "uugg_azimuth": uu_azimuth,
})


def main():
    for n in sys.argv[1:] or FIGURES:
        draw(n, FIGURES[n]())


if __name__ == "__main__":
    main()
