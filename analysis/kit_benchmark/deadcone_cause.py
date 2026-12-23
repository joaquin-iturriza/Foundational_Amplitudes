"""kit_benchmark: why the final setup misses the fall of |M|^2 towards the top's direction in e+e- -> t t~ g, read from
networks that exist (no training). ln(|M|^2/F) against 1 - cos theta_tg, each curve less its value in the bin at 0.08:

  target   the exact |M|^2 over the factor F each network's target divides out, and what the network predicts for it:
             none      LLoCa on ln|M|^2, one seed (kit_zoom.json "scratch")
             emission  LLoCa on |M|^2 times the emission scales (physics_scales.qperp_logs), one seed ("emis_m")
             antenna   L-GATr slim on R, F = s^2/(s_tg s_t~g), three seeds (kit_zoom_kit41.json "final")
             massive   (kit44) L-GATr slim with F_m/2 in R's place, three seeds
  F_m      the same exact |M|^2 over candidate factors no network has trained on:
             eikonal   S = s_tt~ s/(s_tg s_t~g) - m^2 s/s_tg^2 - m^2 s/s_t~g^2, the massive eikonal, 0 at theta = 0
             massive   2 S + s_tg/s_t~g + s_t~g/s_tg, positive everywhere; at m = 0 the full q q~ g antenna

|M|^2 and the predictions are kit_zoom.py's medians per bin; ln F is the median over events drawn as the stratum is
(tools/kit_ttg.py, x in [0.25, 0.35], kit_zoom's "band", where every event passes the training cut),
so ln(|M|^2/F) is a difference of medians; "median_vs_event" is what the fall would change by, event by event, with F_m in |M|^2's place. "missed": the share of the target's fall
the network does not follow, (prediction - truth in the deepest bin)/(fall of ln(|M|^2/F) from 0.08 to the deepest bin).

    python3 analysis/kit_benchmark/deadcone_cause.py kit44   # step 44's network on F_m added, figure scalars/ttg44_deadcone_target
    python3 analysis/kit_benchmark/deadcone_cause.py   # figure scalars/ttg_deadcone_target, JSON last line"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from kit41_figs import K44, LIM, PROC, TTG, draw, ttg  # noqa: E402
from kit_ttg import M_TOP, SQRTS, cut, dot, from_top_angle  # noqa: E402
from physics_scales import qperp_logs  # noqa: E402
from seed_bars import load  # noqa: E402

M, LN = M_TOP, np.log(10)


def factors(ev):
    t, b, g = ev[:, 2], ev[:, 3], ev[:, 4]
    s, tg, bg, tb = SQRTS ** 2, 2 * dot(t, g), 2 * dot(b, g), 2 * dot(t, b)
    S = tb * s / (tg * bg) - M ** 2 * s / tg ** 2 - M ** 2 * s / bg ** 2
    F = {"none": np.zeros(len(ev)), "emission": -qperp_logs(ev), "antenna": np.log(s ** 2 / (tg * bg)),
         "eikonal": np.log(np.clip(S, 1e-300, None)), "massive": np.log(2 * np.clip(S, 0, None) + tg / bg + bg / tg)}
    x, xb = 1 - 2 * t[:, 0] / SQRTS, 1 - 2 * b[:, 0] / SQRTS   # self-check: s_tg = s (1 - 2 E_t~/sqrt s), also with masses
    assert np.allclose(tg, s * xb, rtol=1e-6) and np.allclose(bg, s * x, rtol=1e-6)
    return F


def main():
    z = {"new": ttg()["fams"]["coll_tg"]["band"], "old": load("kit_zoom.json")[TTG]["fams"]["coll_tg"]["band"]}
    x = np.array(z["new"]["x"]); truth = LN * np.array(z["new"]["truth"]); n = len(x) - 1
    assert np.allclose(z["old"]["truth"], z["new"]["truth"])
    rng = np.random.default_rng(0); lF, pp = {}, []
    for c in x:   # events at the bin's own 1 - cos theta
        ev = from_top_angle(rng.uniform(0.25, 0.35, 20000), np.full(20000, 1 - c), rng.uniform(0, 2 * np.pi, 20000), M, rng)
        assert cut(ev).all()   # every event of the read passes the training cut
        q = factors(ev); pp.append({k: (np.median(q["massive"]) - np.median(v), np.median(q["massive"] - v)) for k, v in q.items()})
        for k, v in q.items():
            lF.setdefault(k, []).append(np.median(v))
    recs, out = [], {}
    NET = {"none": ("old", "scratch"), "emission": ("old", "emis_m"), "antenna": ("new", "final"), **({"massive": ("new", "mantenna")} if K44 else {})}
    for k, f in lF.items():
        T = truth - np.array(f); T0 = T[n]; fall = float(T0 - T[0])
        prox = [(pp[n][k][j] - pp[0][k][j]) for j in (0, 1)]   # the fall with F_m for |M|^2: difference of medians, median of differences
        out[k] = {"fall": fall, "median_vs_event": float(prox[1] - prox[0]), "range": float(T.max() - T.min())}
        if k == "eikonal":   # rises by 11: numbers only, it would flatten every other curve
            continue
        recs += [{"arm": k + "_t", "x": float(a), "y": float(b - T0)} for a, b in zip(x, T)]
        if k in NET:
            c, a = NET[k]
            e = LN * np.array([r["pred"] for r in z[c]["arms"][a]]) - truth   # [seeds x bins]
            p = np.median(e, 0) + T - T0
            recs += [{"arm": k, "x": float(q), "y": float(v)} for q, v in zip(x, p)]
            out[k].update(error=float(np.median(e[:, 0])), seeds=len(e), missed=float(np.median(e[:, 0]) / fall))
    st = {"none": ("grey", "o", r"$F=1$"), "emission": ("blue", "D", r"$F=1/q_\perp^2$"), "antenna": ("vermillion", "s", r"$F=s^2/(s_{tg}s_{\bar tg})$"),
          "massive": ("green", "v" if K44 else None, r"$F=2S_m+\frac{s_{tg}}{s_{\bar tg}}+\frac{s_{\bar tg}}{s_{tg}}$")}
    arms = {}
    for k, (c, m, l) in st.items():
        arms[k + "_t"] = {"label": l, "color": c, "marker": None}
        if m:
            arms[k] = {"label": None, "color": c, "marker": m, "line": "", "open": K44}   # open: the massive target's line runs under its markers
    arms["k"] = {"label": "markers: networks", "color": "black", "marker": None, "line": "", "key": True}
    draw({"kind": "metric", "records": recs, "arms": arms, "xscale": "log", "xlabel": LIM["coll_tg"][1], "process": PROC, "process_loc": "lower right", "legend": "upper left", "legend_pt": "min",
          "h_mult": 1.6, "ylim": [-2.3, None], "fit_top": True, "fit_pad": 0.06, "ylabel": r"$\log(|\mathcal{M}|^2/F)-\log(|\mathcal{M}|^2/F)_{0.08}$"}, "scalars/ttg_deadcone_target")
    print(json.dumps(out, indent=1).replace("\n", " "))


if __name__ == "__main__":
    main()
