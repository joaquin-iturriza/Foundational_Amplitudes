"""kit_benchmark step 44: why e+e- -> t t~ g with a soft gluon improves when the massive antenna F_m/2 takes R's place, read event by event
from the predictions of step 41's R runs and step 44's F_m runs (no training). For a soft gluon |M|^2/F_m depends on the gluon's direction
no more, only on the tops' angle to the beam; |M|^2/F_R (F_R = s^2/(s_tg s_t~g)) keeps D = ln(F_m/2) - ln F_R, a function of the gluon's direction. Per bin of x = 2 E_g/sqrt s, target T = ln(|M|^2/F), error e = ln(pred/true), a seed at a time:

  spread    median |T - median T| over the bin's events: mostly the tops' angle to the beam (the Born), under both factors
  err       median |e|
  offset    median |e - median e|: the error left when the bin's common shift is taken out
  angle     median |e - g(T_R)|, g the median of e in 20 equal-count bins of T_R: the error left when any function of T_R is taken out
  slope     least-squares slope of e on T_R within the bin (about -0.2 for a prediction blind to the gluon's direction, the Born diluting it)
  *_D       angle, slope and the curve g with D, the gluon's direction, in T_R's place (slope_D: -1 a prediction blind to the direction, 0 one that follows it); dspread: median |D - median D|

Rule, written before the read: in the deepest bin the error on R is called a loss of the direction when angle <= err/2 and offset > err/2 for
the median seed (a shift common to all directions when offset <= err/2; neither: open).
Read 2026-12-23: open (angle 0.0331 against err/2 = 0.0330). T_R was the wrong variable: it varies as much under F_m (spread 0.69 both), with the tops'
angle to the beam. AFTER that read the same rule is applied with D, "label_D"; both labels are printed and told.

    python3 analysis/kit_benchmark/soft44.py collect   # a CPU job on CC; again once it has ended -> data/rerun_final/soft44.json
    python3 analysis/kit_benchmark/soft44.py           # the read, figure scalars/ttg44_soft_direction (g against D, deepest bin), JSON last line"""
import json, os, shlex, sys
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
RF = os.path.join(H, "data", "rerun_final") + os.sep
P = "fa_ee_ttg_me2"
SITE = r'''
import json, sys
import numpy as np, h5py
sys.path.insert(0, ".")
from tools import kit_hardps as kh
RUNS, LN = json.loads(sys.argv[1]), np.log(10)
dot = lambda a, b: a[:, 0] * b[:, 0] - (a[:, 1:] * b[:, 1:]).sum(-1)
cat = lambda f, k: np.concatenate([f["hard_test"][s][k][:] for s in STS])
with h5py.File(kh.h5_path("fa_ee_ttg"), "r") as T:
    STS = sorted(s for s in T["hard_test"] if s.startswith("soft_x_"))
    p, x, t = cat(T, "momenta").astype(float), cat(T, "singular_var"), LN * cat(T, "log10_me2")
q, b, g = p[:, 2], p[:, 3], p[:, 4]
s, tg, bg, tb = dot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1]), 2 * dot(q, g), 2 * dot(b, g), 2 * dot(q, b)
M2q, M2b = dot(q, q), dot(b, b)   # each event's own masses, as experiment.massive_antenna_log takes them
S = s * (tb / (tg * bg) - M2q / tg ** 2 - M2b / bg ** 2)
F = {"final": np.log(s ** 2 / (tg * bg)), "mantenna": np.log(S + (tg / bg + bg / tg) / 2)}
E = {a: [] for a in RUNS}
for a, ds in RUNS.items():
    for d in ds:
        with h5py.File(d + "/kit_benchmark/predictions.h5", "r") as f:
            E[a].append(LN * cat(f, "log10_me2") - t)
TR, D, md = t - F["final"], F["mantenna"] - F["final"], np.median
i = np.digitize(np.log10(x), np.arange(-7, 0.01, 0.2)) - 1
out = {"x": [], "n": [], "m_t": float(np.sqrt(md(M2q))), "S_min": float((S * tg * bg / s ** 2).min()), **{a: {k: [] for k in ("spread", "err", "offset", "angle", "slope", "curve", "angle_D", "slope_D", "curve_D")} for a in E}}
for k in np.unique(i):
    m = i == k
    if m.sum() < 200:
        continue
    out["x"].append(float(md(x[m]))); out["n"].append(int(m.sum()))
    G = [(v[m], np.argsort(np.argsort(v[m])) * 20 // m.sum()) for v in (TR, D)]
    for a, es in E.items():
        o, T = out[a], (t - F[a])[m]
        o["spread"].append(float(md(np.abs(T - md(T)))))
        rows = []
        for e in es:
            e = e[m]; row = [float(md(np.abs(e))), float(md(np.abs(e - md(e))))]
            for v, r in G:
                c = np.array([md(e[r == j]) for j in range(20)])
                row += [float(md(np.abs(e - c[r]))), float(np.polyfit(v, e, 1)[0]), c.tolist()]
            rows.append(row)
        for n, v in zip(("err", "offset", "angle", "slope", "curve", "angle_D", "slope_D", "curve_D"), zip(*rows)):
            o[n].append(list(v))
    for n, (v, r) in zip(("TR", "D"), G):
        out.setdefault(n, []).append([float(md(v[r == j])) for j in range(20)])
    out.setdefault("dspread", []).append(float(md(np.abs(D[m] - md(D[m])))))
print("SOFT44 " + json.dumps(out))
'''


def main():
    if sys.argv[1:] == ["collect"]:
        sys.path.insert(0, os.path.join(H, "..", ".."))
        from analysis.common.readers import site_python
        runs = {a: json.load(open(RF + f"runs_kit{n}.json"))[P][a] for a, n in (("final", 41), ("mantenna", 44))}
        json.dump(site_python(SITE, [shlex.quote(json.dumps(runs))], "SOFT44"), open(RF + "soft44.json", "w"))
        return
    d, out = json.load(open(RF + "soft44.json")), {}
    from kit41_figs import ARMS, PROC, draw, rec
    from kit_ttg import M_TOP
    assert abs(d["m_t"] - M_TOP) < 1e-2 and d["S_min"] > -1e-6 and d["S_min"] < 1e-3, (d["m_t"], d["S_min"])   # a wrong mass lifts S_m's zero at theta = 0
    z = {a: json.load(open(RF + f"kit_zoom_kit{n}.json"))[P]["fams"]["soft_x"]["all"]["arms"][a] for a, n in (("final", 41), ("mantenna", 44))}
    for a in z:
        for b in (0, len(d["x"]) // 2, -1):
            r = {k: float(np.median(d[a][k][b])) for k in ("err", "offset", "angle", "slope", "angle_D", "slope_D")}
            r["spread"], r["seeds"] = d[a]["spread"][b], d[a]["err"][b]
            out[f"{a}.{'deep' if b == 0 else 'shallow' if b == -1 else 'mid'}"] = r
            print(f"{a:9s} x {d['x'][b]:.2g} n {d['n'][b]}", {k: np.round(v, 5).tolist() for k, v in r.items()})
        assert np.allclose(d[a]["err"][0], [q["lnmed"][0] for q in z[a]], rtol=1e-3), "not kit_zoom.py's deepest bin"
    r = out["final.deep"]
    for n, k in (("label", "angle"), ("label_D", "angle_D")):
        out[n] = "a loss of the direction" if r[k] <= r["err"] / 2 < r["offset"] else "a common shift" if r["offset"] <= r["err"] / 2 else "open"
    out["dspread"] = d["dspread"][0]
    D, C = np.array(d["D"][0]), {k: np.array(d[k]["curve_D"][0]) for k in z}
    recs = [rec(C[k][:, j], arm=k, x=float(x)) for k in C for j, x in enumerate(D)]
    y0 = float(np.median(C["final"], 0) @ np.ones(len(D)) / len(D) + D.mean())   # the blind prediction: slope -1 through the R networks' mean point
    recs += [{"arm": "blind", "x": float(x), "y": y0 - float(x)} for x in D]
    for k in C:
        out[k + ".span"] = float(np.ptp(np.median(C[k], 0)))
        out[k + ".slope_D_seeds"] = d[k]["slope_D"][0]
    draw({"kind": "metric", "records": recs, "arms": {"final": ARMS["final"], "mantenna": {"color": "green", "marker": "v", "label": "slim, massive antenna"},
          "blind": {"color": "black", "marker": None, "line": "--", "label": "blind to the direction"}}, "xlabel": r"$\log(F_m/2F_R)$", "ylabel": r"$\mathrm{med}\,\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})$",
          "process": PROC, "process_loc": "lower left", "legend": "upper right", "legend_pt": "min", "hline": 0}, "scalars/ttg44_soft_direction")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
