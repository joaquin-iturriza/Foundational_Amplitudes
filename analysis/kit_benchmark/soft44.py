"""kit_benchmark step 44: why e+e- -> t t~ g with a soft gluon improves when the massive antenna F_m/2 takes R's place, read event by event
from the predictions of step 41's R runs and step 44's F_m runs (no training). For a soft gluon |M|^2/F_m no longer depends on the gluon's
direction, |M|^2/F_R (F_R = s^2/(s_tg s_t~g)) does. Per bin of x = 2 E_g/sqrt s, target T = ln(|M|^2/F), error e = ln(pred/true), a seed at a time:

  spread    median |T - median T| over the bin's events: what the direction leaves in the target
  err       median |e|
  offset    median |e - median e|: the error left when the bin's common shift is taken out
  angle     median |e - g(T_R)|, g the median of e in 20 equal-count bins of T_R (the direction): the error left when any function of the
            direction is taken out
  slope     least-squares slope of e on T_R within the bin: -1 a prediction blind to the direction, 0 one that follows it

Rule, written before the read: in the deepest bin the error on R is called a loss of the direction when angle <= err/2 and offset > err/2 for
the median seed (a shift common to all directions when offset <= err/2; neither: open).

    python3 analysis/kit_benchmark/soft44.py collect   # a CPU job on CC; again once it has ended -> data/rerun_final/soft44.json
    python3 analysis/kit_benchmark/soft44.py           # the read, JSON last line"""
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
RUNS, LN, M2 = json.loads(sys.argv[1]), np.log(10), 172.5 ** 2
dot = lambda a, b: a[:, 0] * b[:, 0] - (a[:, 1:] * b[:, 1:]).sum(-1)
cat = lambda f, k: np.concatenate([f["hard_test"][s][k][:] for s in STS])
with h5py.File(kh.h5_path("fa_ee_ttg"), "r") as T:
    STS = sorted(s for s in T["hard_test"] if s.startswith("soft_x_"))
    p, x, t = cat(T, "momenta").astype(float), cat(T, "singular_var"), LN * cat(T, "log10_me2")
q, b, g = p[:, 2], p[:, 3], p[:, 4]
s, tg, bg, tb = dot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1]), 2 * dot(q, g), 2 * dot(b, g), 2 * dot(q, b)
S = s * (tb / (tg * bg) - M2 / tg ** 2 - M2 / bg ** 2)
F = {"final": np.log(s ** 2 / (tg * bg)), "mantenna": np.log(S + (tg / bg + bg / tg) / 2)}
E = {a: [] for a in RUNS}
for a, ds in RUNS.items():
    for d in ds:
        with h5py.File(d + "/kit_benchmark/predictions.h5", "r") as f:
            E[a].append(LN * cat(f, "log10_me2") - t)
TR, md = t - F["final"], np.median
i = np.digitize(np.log10(x), np.arange(-7, 0.01, 0.2)) - 1
out = {"x": [], "n": [], "S_min": float((S * tg * bg / s ** 2).min()), **{a: {k: [] for k in ("spread", "err", "offset", "angle", "slope", "curve")} for a in E}}
for k in np.unique(i):
    m = i == k
    if m.sum() < 200:
        continue
    out["x"].append(float(md(x[m]))); out["n"].append(int(m.sum()))
    r = np.argsort(np.argsort(TR[m])) * 20 // m.sum()
    for a, es in E.items():
        o, T = out[a], (t - F[a])[m]
        o["spread"].append(float(md(np.abs(T - md(T)))))
        rows = []
        for e in es:
            e = e[m]; c = np.array([md(e[r == j]) for j in range(20)])
            rows.append([float(v) for v in (md(np.abs(e)), md(np.abs(e - md(e))), md(np.abs(e - c[r])), np.polyfit(TR[m], e, 1)[0])] + [c.tolist()])
        for n, v in zip(("err", "offset", "angle", "slope", "curve"), zip(*rows)):
            o[n].append(list(v))
    out.setdefault("TR", []).append([float(md(TR[m][r == j])) for j in range(20)])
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
    z = {a: json.load(open(RF + f"kit_zoom_kit{n}.json"))[P]["fams"]["soft_x"]["all"]["arms"][a] for a, n in (("final", 41), ("mantenna", 44))}
    for a in z:
        for b in (0, len(d["x"]) // 2, -1):
            r = {k: float(np.median(d[a][k][b])) for k in ("err", "offset", "angle", "slope")}
            r["spread"], r["seeds"] = d[a]["spread"][b], d[a]["err"][b]
            out[f"{a}.{'deep' if b == 0 else 'shallow' if b == -1 else 'mid'}"] = r
            print(f"{a:9s} x {d['x'][b]:.2g} n {d['n'][b]}", {k: np.round(v, 5).tolist() for k, v in r.items()})
        assert np.allclose(d[a]["err"][0], [q["lnmed"][0] for q in z[a]], rtol=1e-3), "not kit_zoom.py's deepest bin"
    r = out["final.deep"]
    out["label"] = ("a loss of the direction" if r["angle"] <= r["err"] / 2 < r["offset"] else "a common shift" if r["offset"] <= r["err"] / 2 else "open")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
