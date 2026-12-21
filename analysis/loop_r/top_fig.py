"""loop_r step 27: the figure of the top side of b b~ -> W+W- (u side, the top-exchange graphs).

For each top-mass pair (m1 < m2), c0(m2) - c0(m1) at fixed |u| is read as DA + DB ln(s/GeV^2): DB from the two lowest
energies each pair has (sqrt s = 100 and 300 TeV), DA = Dc0(100 TeV) - DB ln s(100 TeV). The same read is made on
MadLoop's labels and on top_pv's values at the same momenta, all at mu^2 = 1 GeV^2 as the closed form
(dks/top_regge.lp_total_width, build widths), drawn as a line. With the tree top width the poles depend on m_t (c2 moves
by up to 1.8e-2 at m_t 500), so Dc0 depends on mu: top_pv is evaluated at mu^2 = 1 directly (top_regge.classes), and
MadLoop's labels (mu^2 = s) are moved to mu^2 = 1 by top_pv's own c0(mu^2 = 1) - c0(mu^2 = s) at the point (MadLoop's
c2 equals top_pv's to 1e-7 on these points, data/top_scan_16e_read.txt; its c1 is not stored). Judged points only: v = |u|/s >= top_scan.VMIN (one decade above MadLoop's onset), v <= 1e-3.

    .venv-cpu/bin/python analysis/loop_r/top_fig.py           # -> figs/top_dc0.{png,pdf}, data/top_dc0_records.json
    .venv-cpu/bin/python analysis/loop_r/top_fig.py facts     # numbers for the text
"""
import json
import math
import os
import subprocess
import sys

import numpy as np
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, FIGS = os.path.join(HERE, "data"), os.path.join(HERE, "figs")
sys.path.insert(0, os.path.join(HERE, "dks"))
import top_regge as R  # noqa: E402
from top_scan import VMIN  # noqa: E402

LO, HI = "100000", "300000"
VMAX = 1e-3
WIDTH = {m: R.width(m) for m in (100.0, 172.5, 300.0, 500.0)}   # top_pv's widths, the builds' card widths
SCAN, HELD = os.path.join(DATA, "top_scan_16e.json"), os.path.join(DATA, "top_pv.json")
PRED = os.path.join(DATA, "top_scan_pred4.json")
PAIRS = ((100.0, 172.5), (172.5, 300.0), (172.5, 500.0))
COL = {PAIRS[0]: "blue", PAIRS[1]: "vermillion", PAIRS[2]: "green"}
KEY = {100.0: "v4_bbx_wpwm_mt100_nlo:u", 172.5: "v4_bbx_wpwm_nlo:u", 500.0: "v4_bbx_wpwm_mt500_nlo:u"}


MU = os.path.join(DATA, "top_dc0_pv_mu.json")


def _ml(mt, rs, held):
    """(v, MadLoop c0 at mu^2 = s, stored top_pv c0 at mu^2 = s)"""
    if held:
        e = json.load(open(HELD))[f"{mt:g}:{rs}"]
        return np.array(e["v"]), np.array(e["c0_madloop"], float), np.array(e["c0_pv"], float)
    S, P = json.load(open(SCAN)), json.load(open(PRED))
    assert np.allclose(S[KEY[mt]][rs]["v"], P[KEY[mt]][rs]["v"])
    return (np.array(S[KEY[mt]][rs]["v"]), np.array(S[KEY[mt]][rs]["c0_ml"], float),
            np.array(P[KEY[mt]][rs]["c0"], float))


def _pv(a):
    mt, rs, v, mu2 = a
    c = R.classes(mt, float(rs), v, WIDTH[mt], mu2=mu2)["all"]
    return c[1] / c[0]


def pv_mu():
    """top_pv at mu^2 = 1 and mu^2 = s on every judged point (cached in data/top_dc0_pv_mu.json)"""
    if os.path.exists(MU):
        return {tuple(json.loads(k)): x for k, x in json.load(open(MU)).items()}
    from concurrent.futures import ProcessPoolExecutor
    tasks = []
    for p in PAIRS:
        for mt in p:
            for rs in (LO, HI):
                v = _ml(mt, rs, p == (172.5, 300.0))[0]
                for vv in v[(v >= VMIN[rs] / 1.0001) & (v <= VMAX * 1.0001)]:
                    tasks += [(mt, rs, float(vv), 1.0), (mt, rs, float(vv), float(rs) ** 2)]
    tasks = sorted(set(tasks))
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        out = dict(zip(tasks, ex.map(_pv, tasks, chunksize=1)))
    json.dump({json.dumps(list(k)): x for k, x in out.items()}, open(MU, "w"))
    return out


def get(mt, rs, src, held):
    """(v, c0 at mu^2 = 1) at the judged points; src 'ml' (MadLoop, moved by top_pv's mu shift) or 'pv'"""
    T = pv_mu()
    v, ml, pvs = _ml(mt, rs, held)
    J = (v >= VMIN[rs] / 1.0001) & (v <= VMAX * 1.0001)
    v, ml, pvs = v[J], ml[J], pvs[J]
    p1 = np.array([T[(mt, rs, float(x), 1.0)] for x in v])
    ps_ = np.array([T[(mt, rs, float(x), float(rs) ** 2)] for x in v])
    assert np.allclose(ps_, pvs, rtol=0, atol=1e-6), (mt, rs, np.abs(ps_ - pvs).max())
    return v, (ml + p1 - ps_ if src == "ml" else p1)


PVV = 10.0 ** np.arange(-10.0, -2.99, 0.2)   # our evaluation alone also runs below MadLoop's onset
PVX = os.path.join(DATA, "top_dc0_pv_ext.json")
R9 = float(HI) ** 2 / float(LO) ** 2   # s2 / s1: equal |u| at 300 TeV is v / 9


def pv1(tasks):
    """top_pv c0 at mu^2 = 1 for [(mt, rs, v)], computed once and kept in data/top_dc0_pv_ext.json"""
    T = {tuple(json.loads(k)): x for k, x in json.load(open(PVX)).items()} if os.path.exists(PVX) else {}
    key = lambda t: (t[0], t[1], float("%.12e" % t[2]), 1.0)
    miss = sorted({key(t) for t in tasks} - set(T))
    if miss:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(os.cpu_count()) as ex:
            T.update(zip(miss, ex.map(_pv, miss, chunksize=1)))
        json.dump({json.dumps(list(k)): x for k, x in T.items()}, open(PVX, "w"))
    return np.array([T[key(t)] for t in tasks])


def pair_read(m1, m2, src):
    """[(|u|, DA, DB)]: Dc0 at 100 TeV and at 300 TeV at the same |u| (v / 9), both from direct evaluations, no
    interpolation of c0 itself. src 'pv': our evaluation on the grid PVV. src 'ml': MadLoop's judged 100 TeV points;
    at 300 TeV MadLoop = top_pv(v / 9) + a spline in ln v of (MadLoop - top_pv), which is flat (~1e-4)"""
    s1, s2 = float(LO) ** 2, float(HI) ** 2
    if src == "pv":
        v1 = PVV
        d1 = pv1([(m2, LO, v) for v in v1]) - pv1([(m1, LO, v) for v in v1])
        d2 = pv1([(m2, HI, v / R9) for v in v1]) - pv1([(m1, HI, v / R9) for v in v1])
    else:
        h = (m1, m2) == (172.5, 300.0)
        (v1, a1), (_, b1) = get(m1, LO, "ml", h), get(m2, LO, "ml", h)
        (w, a2), (_, b2) = get(m1, HI, "ml", h), get(m2, HI, "ml", h)
        (_, p2a), (_, p2b) = get(m1, HI, "pv", h), get(m2, HI, "pv", h)
        off = (b2 - a2) - (p2b - p2a)
        J = np.isfinite(off)
        o = np.argsort(w[J])
        f = CubicSpline(np.log(w[J][o]), off[J][o])
        ok = np.isfinite(b1 - a1) & (v1 / R9 >= w[J].min() / 1.0001) & (v1 / R9 <= w[J].max() * 1.0001)
        v1, d1 = v1[ok], (b1 - a1)[ok]
        d2 = (pv1([(m2, HI, v / R9) for v in v1]) - pv1([(m1, HI, v / R9) for v in v1])) + f(np.log(v1 / R9))
    db = (d2 - d1) / math.log(s2 / s1)
    return [(v * s1, x - y * math.log(s1), y) for v, x, y in zip(v1, d1, db)]


def records():
    recs, arms = [], {}
    for p in PAIRS:
        m1, m2 = p
        tag = f"{m1:g}->{m2:g}"
        arms[f"key {tag}"] = {"label": rf"$m_{{t,1}} = {m1:g}$, $m_{{t,2}} = {m2:g}$ GeV", "color": COL[p],
                              "marker": None, "line": "-", "key": True}
        # marker size encodes the evaluation: MadLoop a ring around our evaluation's dot, both visible where they agree
        arms[f"ml {tag}"] = {"label": None, "color": COL[p], "marker": "o", "line": "", "open": True, "ms": 8}
        arms[f"pv {tag}"] = {"label": None, "color": COL[p], "marker": "o", "line": "", "ms": 3}
        arms[f"cf {tag}"] = {"label": None, "color": COL[p], "marker": None, "line": "-"}
        for src in ("ml", "pv"):
            for u, da, db in pair_read(m1, m2, src):
                recs += [{"panel": 0, "arm": f"{src} {tag}", "x": u, "y": da},
                         {"panel": 1, "arm": f"{src} {tag}", "x": u, "y": db}]
        for x in 10.0 ** np.arange(0.0, 7.01, 0.1):
            a2, b2 = R.lp_total_width(x, m2, WIDTH[m2])
            a1, b1 = R.lp_total_width(x, m1, WIDTH[m1])
            recs += [{"panel": 0, "arm": f"cf {tag}", "x": float(x), "y": a2 - a1},
                     {"panel": 1, "arm": f"cf {tag}", "x": float(x), "y": b2 - b1}]
    arms["zero"] = {"label": "published universal one-loop\nterms (no internal $m_t$)", "color": "grey",
                    "marker": None, "line": "--"}
    recs += [{"panel": pn, "arm": "zero", "x": x, "y": 0.0} for pn in (0, 1) for x in (1.0, 1e7)]
    arms["key ml"] = {"label": "MadLoop", "color": "black", "marker": "o", "line": "", "open": True, "ms": 8,
                      "key": True}
    arms["key pv"] = {"label": "our evaluation of the\nsame one-loop graphs", "color": "black", "marker": "o",
                      "line": "", "ms": 3, "key": True}
    arms["key cf"] = {"label": "closed form, leading power\nin $|u|/s$", "color": "black", "marker": None,
                      "line": "-", "key": True}
    return recs, arms


def facts(recs):
    """max |MadLoop - closed form| and |top_pv - closed form| per pair and panel, the closed form at the point"""
    lines = []
    for p in PAIRS:
        m1, m2 = p
        tag = f"{m1:g}->{m2:g}"
        for pan, nm in ((0, "DA"), (1, "DB")):
            for src in ("ml", "pv"):
                pts = [r for r in recs if r["arm"] == f"{src} {tag}" and r["panel"] == pan]
                d = [abs(r["y"] - (R.lp_total_width(r["x"], m2, WIDTH[m2])[pan]
                                   - R.lp_total_width(r["x"], m1, WIDTH[m1])[pan])) for r in pts]
                xs = [r["x"] for r in pts]
                lines.append(f"{tag} {nm} {src}: n {len(pts)}, |u| {min(xs):.2g}..{max(xs):.3g} GeV^2, "
                             f"max |x - closed| {max(d):.2e}, median {float(np.median(d)):.2e}")
    for p in PAIRS:
        tag = f"{p[0]:g}->{p[1]:g}"
        for pan, nm in ((0, "DA"), (1, "DB")):
            a = {round(math.log10(r["x"]), 6): r["y"] for r in recs if r["arm"] == f"ml {tag}" and r["panel"] == pan}
            b = {round(math.log10(r["x"]), 6): r["y"] for r in recs if r["arm"] == f"pv {tag}" and r["panel"] == pan}
            lines.append(f"{tag} {nm} MadLoop - ours: max {max(abs(a[k] - b[k]) for k in a if k in b):.2e} "
                         f"on {sum(k in b for k in a)} common points, "
                         f"range of ours {min(b.values()):+.2f}..{max(b.values()):+.2f}")
    for p in PAIRS:   # the small-|u| plateau: our evaluation against the closed form below |u| = 1e5 GeV^2
        m1, m2 = p
        tag = f"{m1:g}->{m2:g}"
        for pan, nm in ((0, "DA"), (1, "DB")):
            d = [abs(r["y"] - (R.lp_total_width(r["x"], m2, WIDTH[m2])[pan] - R.lp_total_width(r["x"], m1, WIDTH[m1])[pan]))
                 for r in recs if r["arm"] == f"pv {tag}" and r["panel"] == pan and r["x"] < 1e5]
            lines.append(f"{tag} {nm} ours - closed at |u| < 1e5 GeV^2: max {max(d):.2e}")
    u, (m1, m2) = 100.0, PAIRS[2]   # the plateau gap against sqrt s: Dc0 - closed form at |u| = 100 GeV^2
    a = [R.lp_total_width(u, m, WIDTH[m]) for m in (m1, m2)]
    for rs in ("100000", "300000", "1000000", "3000000"):
        v = u / float(rs) ** 2
        d = float(pv1([(m2, rs, v)])[0] - pv1([(m1, rs, v)])[0])
        cf = (a[1][0] - a[0][0]) + (a[1][1] - a[0][1]) * math.log(float(rs) ** 2)
        lines.append(f"gap {m1:g}->{m2:g} |u| = 100 GeV^2, sqrt s {int(rs) // 1000} TeV: Dc0 - closed {d - cf:+.2e}, "
                     f"m2^2/s {m2 ** 2 / float(rs) ** 2:.1e}")
    return "\n".join(lines)


def main():
    recs, arms = records()   # ~4 min the first time (top_pv on every point), then from data/top_dc0_pv_mu.json
    json.dump(recs, open(os.path.join(DATA, "top_dc0_records.json"), "w"))
    xl = r"$|u|$ [GeV$^2$]"
    spec = {"kind": "panels", "out": os.path.join(FIGS, "top_dc0"), "records": recs, "arms": arms,
            "sharey": False, "xscale": "log", "xlabel": xl, "ncols": 2, "legend_spare": True,
            "legend_pt": "min",
            "panels": [{"label": "", "ylabel": r"$\Delta A = \Delta c_0 - \Delta B\,\ln(s/{\rm GeV}^2)$", "xlabel": xl},
                       {"label": "", "ylabel": r"$\Delta B = d\,\Delta c_0 / d\ln s$", "xlabel": xl}]}
    sp = os.path.join(FIGS, "top_dc0.spec.json")
    json.dump(spec, open(sp, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(HERE, "..", "..", "tools", "plot.py"), sp], check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["facts"]:
        print(facts(json.load(open(os.path.join(DATA, "top_dc0_records.json")))))
    else:
        main()
