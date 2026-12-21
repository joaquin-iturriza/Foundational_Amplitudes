"""loop_r step 27 rev 16b (design_step27.txt): the m_t = 100 / 500 MadLoop scan of b b~ -> W+W-'s top side, its
prediction from dks/top_pv.py and its reader, fixed before the job.

The MadLoop - top_pv offset (rev 16b item 1). top_pv.to_hv adds the self-energy's HV rational term as +C_F x the top
Born. That term is kappa (P/ - m) between two tree top propagators, i.e. ((u - m^2)/D) x the top Born, D = u - m^2 +
i m Gamma (MadGraph's Breit-Wigner). The missing piece is
    dhv = C_F Re tr[M0_t (-i m Gamma / D) ...] / |M0|^2    (dhv(); 0 at zero width, O((Gamma/m)^2) in c0),
which is the whole stable-region offset c0_MadLoop - c0_top_pv on data/top_pv.json (offset_read). So top_pv + dhv is
the prediction; top_pv.to_hv itself is left unchanged here (other files are built on it).
    .venv-cpu/bin/python analysis/loop_r/dks/top_scan.py selftest
    .venv-cpu/bin/python analysis/loop_r/dks/top_scan.py offset    # dhv against top_pv.json -> data/top_scan_offset.txt
    .venv-cpu/bin/python analysis/loop_r/dks/top_scan.py pred      # top_pv + dhv on the scan's 4 energies -> data/top_scan_pred4.json
    .venv-cpu/bin/python analysis/loop_r/dks/top_scan.py regge     # zero-width closed form vs top_pv, 100/172.5, 172.5/500
    .venv-cpu/bin/python analysis/loop_r/dks/top_scan.py predread  # the prediction's readouts -> data/top_scan_pred4_read.txt
    .venv-cpu/bin/python analysis/loop_r/dks/top_scan.py compare   # data/top_scan.json (the job) against the prediction
    .venv-cpu/bin/python analysis/loop_r/dks/top_scan.py triage    # row E's triage (rev 16d) -> data/top_scan_triage.txt
"""
import contextlib
import io
import json
import math
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for _d in (HERE, ROOT, os.path.join(ROOT, "tools")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
CF = 4 / 3
MTS = (100.0, 172.5, 500.0)
SQ = ("100000", "300000", "1000000", "3000000")
# judged ranges (rev 16b item 4): one decade above each energy's MadLoop onset
# (the grid's "4e-8" and "4e-7" points are 10^-7.4 and 10^-6.4, included)
# 1000 TeV: 10^-5.8 = 1.6e-6, one decade above 172.5's onset 1.6e-7 (rev 16c item 2; rev 16b had 1e-6)
VMIN = {"100000": 10 ** -7.4, "300000": 10 ** -6.4, "1000000": 10 ** -5.8, "3000000": 1e-5}
TOL_1A = 0.01               # rev 15e's onset criterion, pointwise about dhv_i + (o_m - dhv_m) (rev 16c item 1)
TOL_1B = (0.05, 5e-6)       # |o_m - dhv_m| <= max(5% of dhv_m, 5e-6): 5e-6 is 5x MadLoop's stable-region scatter (offset_read)
TOL_2 = 0.05                # rev 15b's readout tolerance
NOV = 7 / 12
PRED = os.path.join(DATA, "top_scan_pred4.json")
SCAN = os.path.join(DATA, "top_scan.json")


def key(mt):
    from analysis.loop_r.top_heldout import OLD_NLO, name
    return OLD_NLO + ":u" if mt == 172.5 else name(mt) + "_nlo:u"


# ---------------------------------------------------------------- the derived offset
def dhv(a):
    """(m_t, sqrt s, v) -> C_F Re[sum tr(M0_t (-i m Gamma/D) M0^+)] / sum |M0|^2 at the build width"""
    import mpmath as mp
    import top_pv as T
    mt, rs, v = a
    pt = T.Point(rs, v, mt, width_tree=T.width(mt))
    I = mp.mpc(0, 1)
    p1s, p2s = T.slash(pt.p1), T.slash(pt.p2)
    num = den = mp.mpf(0)
    for e1 in T.polvecs(pt.k1):
        for e2 in T.polvecs(pt.k2):
            M0, M0t, _, _, _, _, D = pt.tree(e1, e2)
            B = T.bar(M0)
            tr = lambda X: np.trace(X.dot(p1s).dot(B).dot(p2s))
            den += mp.re(tr(M0))
            num += mp.re(tr(M0t) * (-I * pt.mt * pt.wt / D))
    return float(T.CF * num / den)


def _pool(f, tasks):
    import top_pv as T
    [T.width(t[0]) for t in tasks]   # cached before the fork
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        return list(ex.map(f, tasks, chunksize=4))


def offset_read():
    """dhv on every finite point of top_pv.json (m_t 172.5 and 300), against c0_MadLoop - c0_top_pv; rev 16b's bars
    (1a), (1b) applied to those two masses with the scan's judged ranges (where the energies overlap)"""
    import top_pv as T
    P = json.load(open(os.path.join(DATA, "top_pv.json")))
    tasks, idx = [], []
    for k, e in P.items():
        m, rs = k.split(":")
        for i, v in enumerate(e["v"]):
            if e["c0_madloop"][i] is not None and np.isfinite(e["c0_madloop"][i]):
                tasks.append((float(m), float(rs), float(v)))
                idx.append((k, i))
    r = dict(zip(idx, _pool(dhv, tasks)))
    lines = ["c0_MadLoop - c0_top_pv (dev) against dhv on data/top_pv.json; stable: v >= VMIN (1 and 10 TeV: all v)"]
    by_m = {}
    for k, e in P.items():
        m, rs = k.split(":")
        g2 = (T.width(float(m)) / float(m)) ** 2
        v = np.array(e["v"])
        dev = np.array(e["c0_madloop"], float) - np.array(e["c0_pv"], float)
        d = np.array([r.get((k, i), np.nan) for i in range(len(v))])
        J = np.isfinite(dev) & (v >= VMIN.get(rs, 0.0))
        res = dev[J] - d[J]
        lines.append(f"  m_t {m:>5s} {int(rs) // 1000:5d} TeV: {J.sum():2d} points, median dev {np.median(dev[J]):+.4e} "
                     f"= {np.median(dev[J]) / g2:.3f} (Gamma/m)^2, median dhv {np.median(d[J]):+.4e}, "
                     f"max |dev - dhv| {np.abs(res).max():.1e}, median |dev - dhv| {np.median(np.abs(res)):.1e}")
        if rs in VMIN:
            by_m.setdefault(float(m), []).append((dev[J], d[J]))
    for m, xs in by_m.items():
        dev, d = np.concatenate([x[0] for x in xs]), np.concatenate([x[1] for x in xs])
        o, dm = float(np.median(dev)), float(np.median(d))
        lines.append(f"  bars on m_t {m:g} (100-1000 TeV judged): (1a) max |dev - dhv - (o_m - dhv_m)| = "
                     f"{np.abs(dev - d - (o - dm)).max():.1e} (old |dev - o_m|: {np.abs(dev - o).max():.1e}) "
                     f"(<= {TOL_1A}); (1b) o_m {o:+.4e}, dhv_m {dm:+.4e}, |diff| {abs(o - dm):.1e} "
                     f"(<= {max(TOL_1B[0] * abs(dm), TOL_1B[1]):.1e})")
    return "\n".join(lines)


# ---------------------------------------------------------------- the prediction on the scan's points
def pred(out=PRED):
    """top_regge.scanpred's layout at the 4 energies: rev 16's data/top_scan_pred.json supplies 1000 and 3000 TeV
    (same code, same points), 100 and 300 TeV are computed by top_regge.scanpred; dhv is added per point"""
    import top_regge as R
    old = json.load(open(os.path.join(DATA, "top_scan_pred.json")))
    R.SCAN_SQ = (1e5, 3e5)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        pass
    try:
        new = R.scanpred(out=f.name)
    finally:
        os.unlink(f.name)
    for k in new:
        for rs in ("1000000", "3000000"):
            new[k][rs] = old[k][rs]
    tasks = [(new[k]["m_t"], float(rs), float(v)) for k in new for rs in SQ for v in new[k][rs]["v"]]
    d = dict(zip(tasks, _pool(dhv, tasks)))
    for k in new:
        for rs in SQ:
            new[k][rs]["dhv"] = [d[(new[k]["m_t"], float(rs), float(v))] for v in new[k][rs]["v"]]
    json.dump(new, open(out, "w"), indent=1)
    return new


# ---------------------------------------------------------------- zero-width closed form against top_pv (rev 16b item 5)
def regge_check(pairs=((100.0, 172.5), (172.5, 500.0))):
    """per pair, at zero width: DB(u) (top_regge.DB) and DA(u) (rev 17's top_regge.lp_total) against top_pv's zero-width
    A, B (top_regge.read_AB, mu^2 = 1, from sqrt s 1e8 and 1e9 GeV), per class for DB; |u| = 1e-3 .. 1e3 m1^2"""
    import top_regge as R
    lines = []
    for m1, m2 in pairs:
        us = [float(x) * m1 ** 2 for x in 10.0 ** np.arange(-3, 3.01, 0.5)]
        z = R.read_AB(us, (m1, m2), 0.0)
        lines.append(f"m_t {m1:g} -> {m2:g}, zero width, mu^2 = 1; |u|/m1^2 : DB closed | top_pv TT LL S all "
                     f"(class residual max) ; DA closed (rev 17 lp) | top_pv (residual)")
        w = 0.0
        for u in us:
            f = lambda c, n: z[(c, m2, u)][n] - z[(c, m1, u)][n]
            om = lambda c, m: (R.omega_v if c in ("TT", "LL") else R.omega_s)(u, m * m)
            cls = max(abs(f(c, 1) + 2 * CF * (om(c, m2) - om(c, m1))) for c in ("TT", "LL", "S"))
            db, da = R.DB(u, m1, m2), R.DA_lp(u, m1, m2)
            w = max(w, cls, abs(f("all", 1) - db), abs(f("all", 0) - da))
            lines.append(f"  {u / m1 ** 2:7.1e}: {db:+.5f} | {f('TT', 1):+.5f} {f('LL', 1):+.5f} {f('S', 1):+.5f} "
                         f"{f('all', 1):+.5f} ({cls:.1e}) ; {da:+.5f} | {f('all', 0):+.5f} ({f('all', 0) - da:+.1e})")
        lines.append(f"  max residual {w:.1e}; c_inf = {R.c_inf(m1, m2):.4f}")
    return "\n".join(lines)


# ---------------------------------------------------------------- the reader
def _masked(d, J):
    """a copy of d[key] with c0 set to NaN outside the judged points J[(mt, rs)]"""
    out = {}
    for mt in MTS:
        e = d[key(mt)]
        out[key(mt)] = {rs: dict(e[rs], c0=np.where(J[(mt, rs)], np.array(e[rs]["c0"], float), np.nan).tolist())
                        for rs in SQ if rs in e}
    return out


def _windows(dd, mt):
    from analysis.loop_r.dks.top_chk import main as chk
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(dd, f)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return chk(f.name, key(mt), mt)
    finally:
        os.unlink(f.name)


def readouts(dd, m1, m2):
    """{("DB", lo, |u|): .., ("cl", rs, v): .., ("pl", rs): ..} on a masked layout"""
    import top_dmt as D
    A, B = dd[key(m1)], dd[key(m2)]
    out = {}
    for lo, hi in (("100000", "300000"), ("1000000", "3000000")):
        for u, b, *_ in D.s_slope(A, B, lo, hi):
            out[("DB", lo, round(math.log(u), 6))] = (u, b)
    for rs in SQ:
        v = np.array(A[rs]["v"])
        dc = np.array(B[rs]["c0"], float) - np.array(A[rs]["c0"], float)
        vm, um, c = D.local_slopes(v, dc, float(rs) ** 2, m1, m2)
        sel = (vm <= 1.2e-2) & (um >= 3 * m2 ** 2)
        for a, x in zip(vm[sel], c[sel]):
            out[("cl", rs, round(math.log(a), 6))] = (a, x)
        p = D.plateau(vm, um, c, m2)
        if p is not None:
            out[("pl", rs)] = p
    return out


def corrected(P):
    """the prediction top_pv + dhv in the job's layout"""
    return {key(mt): {rs: dict(P[key(mt)][rs], c0=(np.array(P[key(mt)][rs]["c0"]) + np.array(P[key(mt)][rs]["dhv"])).tolist())
                      for rs in SQ} for mt in MTS}


def pred_read(pred=PRED):
    """the prediction's readouts on the judged points (v >= VMIN): DB(u) from 100 -> 300 TeV beside 1000 -> 3000 TeV,
    c_loc's plateau per energy, fwd_top's a per window, and dhv's median per mass"""
    import top_pv as T
    P = json.load(open(pred))
    Q = corrected(P)
    J = {(mt, rs): np.array(P[key(mt)][rs]["v"]) >= VMIN[rs] / 1.0001 for mt in MTS for rs in SQ}
    Q = _masked(Q, J)
    lines = []
    for mt in MTS:
        h = np.concatenate([np.array(P[key(mt)][rs]["dhv"])[J[(mt, rs)]] for rs in SQ])
        g2 = (T.width(mt) / mt) ** 2
        lines.append(f"m_t {mt:g}: dhv median over judged points {np.median(h):+.4e} ({np.median(h) / g2:.3f} (Gamma/m)^2), "
                     f"range {h.min():+.2e} .. {h.max():+.2e}")
        w = _windows(Q, mt)
        lines.append("  fwd_top a per window: " + "; ".join(
            f"{int(rs) // 1000}TeV k{k} {x['regime'][:5]} {x['fwd_top'][0]:+.3f}({x['fwd_top'][1]:.3f})"
            for rs, ws in w.items() for k, x in ws.items() if x["regime"] != "wide"))
    for m1, m2 in ((100.0, 172.5), (172.5, 500.0)):
        r = readouts(Q, m1, m2)
        lines.append(f"pair {m1:g} -> {m2:g}: DB(u), |u|/m1^2 : 100 -> 300 TeV / 1000 -> 3000 TeV")
        us = sorted({k[2] for k in r if k[0] == "DB"}, reverse=True)
        cell = lambda lo, lu: "%+.3f" % r[("DB", lo, lu)][1] if ("DB", lo, lu) in r else "  -   "
        lines.append("  " + " ".join(f"{math.exp(lu) / m1 ** 2:.1e}:{cell('100000', lu)}/{cell('1000000', lu)}" for lu in us))
        lines.append("  c_loc plateau (v <= 1e-3, |u| >= 1e3 m2^2) median (min..max, n): " + "; ".join(
            f"{int(rs) // 1000} TeV " + ("none" if ("pl", rs) not in r else "%.3f (%.3f..%.3f, %d)" % r[("pl", rs)])
            for rs in SQ))
    return "\n".join(lines)


def scan_compare(scan=SCAN, pred=PRED, verbose=True):
    """rev 16b's bars (1a), (1b), (2) on the job's output against top_pv + dhv; returns (row, lines, status)"""
    S = scan if isinstance(scan, dict) else json.load(open(scan))
    P = pred if isinstance(pred, dict) else json.load(open(pred))
    if "stop" in S or "error" in S:
        return "no read", [f"the job did not label: {S.get('stop') or S.get('error')}"], {}
    lines, J, status = [], {}, {}
    Pc = corrected(P)
    for mt in MTS:
        ks, kp = S[key(mt)], P[key(mt)]
        devs, dh = [], []
        for rs in SQ:
            v = np.array(ks[rs]["v"])
            assert np.allclose(v, kp[rs]["v"], rtol=1e-12), (mt, rs)
            dev = np.array(ks[rs]["c0"], float) - np.array(kp[rs]["c0"], float)
            J[(mt, rs)] = np.isfinite(dev) & (v >= VMIN[rs] / 1.0001)
            devs.append(dev)
            dh.append(np.array(kp[rs]["dhv"]))
        jd = np.concatenate([d[J[(mt, rs)]] for d, rs in zip(devs, SQ)])
        jh = np.concatenate([h[J[(mt, rs)]] for h, rs in zip(dh, SQ)])
        if jd.size == 0:   # no judged point came back finite: no physics row can be read for this mass
            status[mt] = "none"
            lines.append(f"m_t {mt:g}: no judged point returned a finite c0: status none")
            continue
        o, hm = float(np.median(jd)), float(np.median(jh))
        fails = []
        for d, h, rs in zip(devs, dh, SQ):
            v = np.array(ks[rs]["v"])
            r = d - h - (o - hm)   # (1a) pointwise: dhv's shape is predicted, only the constant o_m - dhv_m is free
            bad = J[(mt, rs)] & (np.abs(r) > TOL_1A)
            fails += [(rs, float(x), float(y)) for x, y in zip(v[bad], r[bad])]
            # the onset, unjudged: first v going down with |r| > 0.01 among MadLoop's returned points
            fin = np.isfinite(r)
            on = next((x for x, y in zip(v[fin], r[fin]) if abs(y) > TOL_1A), None)
            nb = int(ks[rs].get("n_bad", (~fin).sum()))
            lines.append(f"  m_t {mt:g} {int(rs) // 1000} TeV: judged {int(J[(mt, rs)].sum())} (v >= {VMIN[rs]:g}), "
                         f"n_bad {nb}, onset (|dev - dhv - (o_m - dhv_m)| > 0.01) at v {'none' if on is None else '%.1e' % on}")
        ok1b = abs(o - hm) <= max(TOL_1B[0] * abs(hm), TOL_1B[1])
        # a failure in the lowest judged decade of its energy only reads as the onset sitting higher than the estimate
        low = bool(fails) and all(x < 10 * VMIN[rs] for rs, x, _ in fails)
        status[mt] = "P" if not fails and ok1b else "B" if not fails else "Alow" if low else "A"
        lines.insert(len(lines) - len(SQ), f"m_t {mt:g}: (1a) {len(fails)} judged points beyond {TOL_1A} of dhv_i + (o_m - dhv_m) "
                     f"{'(' + ', '.join('%s TeV v %.1e %+.3f' % (int(r) // 1000, x, y) for r, x, y in fails[:8]) + ')' if fails else ''}; "
                     f"(1b) o_m {o:+.3e} against dhv_m {hm:+.3e}: {'ok' if ok1b else 'FAIL'}; status {status[mt]}")
    # (2) readouts on judged points: MadLoop against top_pv + dhv, by the same readers
    M, Q = _masked(S, J), _masked(Pc, J)
    f2 = []
    for m1, m2 in ((100.0, 172.5), (172.5, 500.0)):
        rm, rq = readouts(M, m1, m2), readouts(Q, m1, m2)
        for k in rm:
            if k in rq:
                a, b = (rm[k][1], rq[k][1]) if k[0] != "pl" else (rm[k][0], rq[k][0])
                if abs(a - b) > TOL_2:
                    f2.append(f"{m1:g}->{m2:g} {k[0]} {k[1]} {math.exp(k[2]) if len(k) > 2 else '':} {a:+.3f}/{b:+.3f}")
        n = sum(k in rq for k in rm)
        pl = {rs: (rm.get(("pl", rs), [None])[0], rq.get(("pl", rs), [None])[0]) for rs in SQ}
        lines.append(f"(2) pair {m1:g} -> {m2:g}: {n} readouts compared; c_loc plateau MadLoop/pred "
                     + " ".join(f"{int(rs) // 1000}TeV:{'-' if a is None else '%.3f' % a}/{'-' if b is None else '%.3f' % b}"
                                for rs, (a, b) in pl.items()))
    for mt in MTS:
        wm, wq = _windows(M, mt), _windows(Q, mt)
        for rs, ws in wm.items():
            for k, w in ws.items():
                q = wq.get(rs, {}).get(k)
                if q is None or w["regime"] == "wide":
                    continue
                a, d = w["fwd_top"][:2]
                if 3 * d < NOV and abs(a - q["fwd_top"][0]) > max(3 * d, TOL_2):
                    f2.append(f"m_t {mt:g} {int(rs) // 1000} TeV k{k} a {a:+.3f}/{q['fwd_top'][0]:+.3f}")
    lines.append(f"(2) {len(f2)} readouts beyond tolerance" + (": " + "; ".join(f2[:12]) if f2 else ""))
    if "none" in status.values():
        bad = [f"{m:g}" for m, x in status.items() if x == "none"]
        return "no read", lines + [f"no read: m_t {', '.join(bad)} returned no finite judged point; rerun the job "
                                   "after reading its log"], status
    s1, s5 = status[100.0], status[500.0]
    if status[172.5] != "P" or (s1 in ("A",) and s5 in ("A",)):
        row = "E"
    elif s1 == "A":
        row = "C"
    elif s5 == "A":
        row = "B"
    elif "Alow" in (s1, s5):
        row = "F"
    elif "B" in (s1, s5):
        row = "G"
    else:
        row = "D" if f2 else "A"
    lines.append(f"ROW {row} (status 100 {s1}, 172.5 {status[172.5]}, 500 {s5})")
    return row, lines, status


# ---------------------------------------------------------------- row E's triage (rev 16d)
def _c2(a):
    """(m_t, sqrt s, v, dps) -> top_pv's double-pole coefficient at the build width"""
    import mpmath as mp
    import top_pv as T
    mt, rs, v, dps = a
    with mp.workdps(dps):
        return float(T.Point(rs, v, mt, width_tree=T.width(mt)).c0()[0][0])


def _c0(a):
    import top_pv as T
    mt, rs, v, dps = a
    return T.compute(mt, rs, v, dps=dps)[0]


def _c0_double(a):
    """top_pv's c0 at (m_t, sqrt s, v) on forward_synth.events' double-precision momenta (s, t, u and the W masses as
    the job's rows carry them) instead of the exact kinematics; returns (c0, s rel, u rel, m_W^2 rel)"""
    import mpmath as mp
    import top_pv as T
    from analysis.loop_r.forward_synth import events
    mt, rs, v = a
    p = events(rs, "u", float(T.MW), float(T.MW), np.array([v]))[0][0]
    m = [[mp.mpf(float(x)) for x in row] for row in p]
    d = lambda x, y: x[0] * y[0] - x[1] * y[1] - x[2] * y[2] - x[3] * y[3]
    s = d([m[0][i] + m[1][i] for i in range(4)], [m[0][i] + m[1][i] for i in range(4)])
    u = d([m[0][i] - m[3][i] for i in range(4)], [m[0][i] - m[3][i] for i in range(4)])
    s0, p1, p2, k1, k2 = T.kinematics(rs, v)
    u0 = d([p1[i] - k2[i] for i in range(4)], [p1[i] - k2[i] for i in range(4)])
    keep = T.kinematics
    T.kinematics = lambda *_: (s, m[0], m[1], m[2], m[3])
    try:
        c = T.compute(mt, rs, v)[0]
    finally:
        T.kinematics = keep
    return c, float(s / s0 - 1), float(u / u0 - 1), float(d(m[3], m[3]) / T.MW ** 2 - 1)


def triage(scan=SCAN, pred=PRED):
    """rev 16d (+ (vi), rev 16e): (i) the scan's labels of the existing build against rev 14's (top_heldout.json, same momenta);
    (ii) top_pv at dps 60 / 100 on 3000 TeV (1a) failures; (iii) the 3000 TeV residual c0_ML - c0_pv - dhv per v;
    (iv) the m_t 500 drops against MadLoop's per-point double-pole guard |c2 - c2_pred| <= 1e-3 |c2_pred| evaluated
    with top_pv's c2 at the build width; (v) the 100 -> 172.5 DB excess against the 3000 TeV offsets / ln 9"""
    S, P = json.load(open(scan)), json.load(open(pred))
    H = json.load(open(os.path.join(DATA, "top_heldout.json")))
    L = ["row E triage (design_step27.txt rev 16d)"]
    k = key(172.5)
    for rs in SQ[:3]:
        a, b = np.array(S[k][rs]["c0"], float), np.array(H[k][rs]["c0"], float)
        assert np.allclose(S[k][rs]["v"], H[k][rs]["v"])
        L.append(f"(i) 172.5 {int(rs) // 1000} TeV: scan vs top_heldout.json max |dc0| {np.nanmax(np.abs(a - b)):.1e}, "
                 f"NaN pattern differs at {int((np.isnan(a) != np.isnan(b)).sum())} points")
    res = {}
    for mt in (100.0, 172.5):
        r, p = S[key(mt)]["3000000"], P[key(mt)]["3000000"]
        res[mt] = np.array(r["c0"], float) - np.array(p["c0"]) - np.array(p["dhv"])
    v3 = np.array(S[k]["3000000"]["v"])
    pts = [(172.5, 0), (172.5, 5), (172.5, 10), (100.0, 0), (100.0, 10)]
    lo = _pool(_c0, [(mt, 3e6, float(v3[j]), 60) for mt, j in pts])
    hi = _pool(_c0, [(mt, 3e6, float(v3[j]), 100) for mt, j in pts])
    for (mt, j), x, y in zip(pts, lo, hi):
        c = P[key(mt)]["3000000"]["c0"][j]
        L.append(f"(ii) m_t {mt:g} 3000 TeV v {v3[j]:.1e}: top_pv stored {c:+.6f}, dps 60 {x:+.6f}, dps 100 {y:+.6f}")
    for mt in (100.0, 172.5):
        L.append(f"(iii) m_t {mt:g} 3000 TeV residual by v: " + " ".join(
            f"{x:.0e}:{y:+.3f}" for x, y in zip(v3, res[mt]) if x >= 1e-6 and np.isfinite(y)))
    for rs in SQ:
        r = S[key(500.0)][rs]
        v, bad = np.array(r["v"]), np.isnan(np.array(r["c0"], float))
        if not bad[0]:
            continue
        i = int(np.argmin(bad)) - 1   # the end of the contiguous large-|u| block from v = 0.1 down
        js = [i - 1, i, i + 1, i + 2]
        c2 = _pool(_c2, [(500.0, float(rs), float(v[j]), 30) for j in js])
        L.append(f"(iv) m_t 500 {int(rs) // 1000} TeV: dropped {int(bad.sum())}, large-|u| block v >= {v[i]:.1e} "
                 f"(|u| >= {v[i] * float(rs) ** 2 / 500 ** 2:.2f} m^2); top_pv |c2 + 8/3| at the edge: "
                 + " ".join(f"v {v[j]:.1e} {'dropped' if bad[j] else 'kept'} {abs(c + 8 / 3):.2e}" for j, c in zip(js, c2))
                 + f" (guard {1e-3 * 8 / 3:.2e})")
    d = res[172.5] - res[100.0]
    sel = (v3 >= 1e-5) & (v3 <= 1.2e-4)
    L.append(f"(v) (res_172.5 - res_100) at 3000 TeV, v 1e-5 .. 1.1e-4 (the DB rows' |u| = 1e8 .. 1e9), / ln 9: "
             + " ".join(f"{x / math.log(9):+.3f}" for x in d[sel]) + " (the reported DB excess: +0.065 .. +0.067)")
    # (vi) rev 16e: the job's double-precision momenta instead of the exact kinematics
    pts = [(172.5, 3e6, 1e-3), (172.5, 3e6, 1e-4), (100.0, 3e6, 1e-3), (172.5, 1e6, 1e-3)]
    for (mt, rs, v), (c, ds, du, dm) in zip(pts, _pool(_c0_double, pts)):
        c_ex = _c0((mt, rs, v, None))
        L.append(f"(vi) m_t {mt:g} {int(rs) // 1000} TeV v {v:.0e}: top_pv on the double momenta {c:+.6f}, exact {c_ex:+.6f} "
                 f"(diff {c - c_ex:+.1e}); momenta's s rel {ds:+.1e}, u rel {du:+.1e}, m_W^2 rel {dm:+.1e}")
    return "\n".join(L)


# ---------------------------------------------------------------- rev 16e: the build-width guard, the arms, the read
C2_TOL = 1e-3 * 8 / 3     # label_events' per-point double-pole guard, 1e-3 |c2_pred|
C2_VALID = C2_TOL / 10    # the guard is validated when MadLoop's c2 scatters about top_pv's by less than this
TOL_Q = 5e-4              # the 1000 TeV quad / double control: the 1000 TeV residual the double labels already reach
STEP_V = (1e-4, 6e-3)     # the v window where the 3000 TeV double-precision step is flat (rev 16d triage (iii))
PRED_C2 = os.path.join(DATA, "top_scan_pred4_c2.json")
SCAN16E = os.path.join(DATA, "top_scan_16e.json")


def c2pred(out=PRED_C2, pred=PRED):
    """top_pv's double-pole coefficient at the build width on every point of the prediction grid (dps 30: equal to the
    dps-60 c2 in double on two points, 500 GeV 100 TeV v 1e-5 and 172.5 GeV 3000 TeV v 1e-3, rev 16e)"""
    P = json.load(open(pred))
    tasks = [(P[key(mt)]["m_t"], float(rs), float(v), 30) for mt in MTS for rs in SQ for v in P[key(mt)][rs]["v"]]
    r = dict(zip(tasks, _pool(_c2, tasks)))
    o = {key(mt): {rs: [r[(P[key(mt)]["m_t"], float(rs), float(v), 30)] for v in P[key(mt)][rs]["v"]] for rs in SQ}
         for mt in MTS}
    json.dump(o, open(out, "w"), indent=1)
    return o


def _arm_keys(S):
    """{(m_t, tag): key} of the job's arm sets"""
    from analysis.loop_r.top_heldout import parse, OLD
    out = {}
    for k in S:
        if k.startswith(OLD + "_mt") and k.endswith("_nlo:u"):
            mt, tag = parse(k[:-len("_nlo:u")])
            if tag:
                out[(mt, tag)] = k
    return out


def guard(rec, c2pv):
    """(new keep, old keep) per point of one label set: new = MadLoop returned c0 and c2 within C2_TOL of top_pv's
    build-width c2 and its rc is not 4xx; old = label_events' ok (c0 finite in the job's output)"""
    c0m, c2m = np.array(rec["c0_ml"], float), np.array(rec["c2"], float)
    rc = np.array(rec["rc"])
    new = np.isfinite(c0m) & np.isfinite(c2m) & (np.abs(c2m - np.array(c2pv)) <= C2_TOL) & (rc // 100 != 4)
    return new, np.isfinite(np.array(rec["c0"], float))


def _step(res, v):
    m = (v >= STEP_V[0] / 1.0001) & (v <= STEP_V[1] * 1.0001) & np.isfinite(res)
    return float(np.median(res[m])) if m.any() else float("nan")


def read16e(scan=SCAN16E, pred=PRED, c2=PRED_C2, verbose=True):
    """rev 16e's read: (1) the guard about top_pv's build-width c2 on every set, against label_events' guard;
    (2) the arms at 1000 / 3000 TeV; (3) the outcome (Q0 .. Q3, libraries, thresholds) as pre-stated in rev 16e;
    (4) rev 16c's bars on the guarded labels, with 3000 TeV on quad labels only under Q1. Returns (outcome, lines)"""
    S = scan if isinstance(scan, dict) else json.load(open(scan))
    P = pred if isinstance(pred, dict) else json.load(open(pred))
    C2 = c2 if isinstance(c2, dict) else json.load(open(c2))
    if "stop" in S or "error" in S:
        return "no read", [f"the job did not label: {S.get('stop') or S.get('error')}"]
    L = []
    arms = _arm_keys(S)
    sets = [(mt, "", key(mt)) for mt in MTS] + [(mt, tag, k) for (mt, tag), k in arms.items()]
    keep, spread, re5, re5_all = {}, {mt: [] for mt in MTS}, [], []
    L.append(f"(1) guard: |c2_ML - c2_pv(build width)| <= {C2_TOL:.3e}, rc not 4xx; spread = |c2_ML - c2_pv| over every "
             f"point that returned c0 and c2 without rc 4xx; m_t 500's transition and plateau are readmitted only if the "
             f"spread over its judged points with |c2_pv + 8/3| > {C2_TOL:.2e} (the points label_events' guard drops) "
             f"is < {C2_VALID:.2e}")
    for mt, tag, k in sets:
        for rs, rec in S[k].items():
            if not rs.isdigit() or "error" in rec:
                if rs.isdigit():
                    L.append(f"  {k} {int(rs) // 1000} TeV: label error: {rec['error'][-200:]}")
                continue
            v = np.array(rec["v"])
            new, old = guard(rec, C2[key(mt)][rs])
            keep[(mt, tag, rs)] = new
            c2pv = np.array(C2[key(mt)][rs])
            d = np.abs(np.array(rec["c2"], float) - c2pv)
            ret = np.isfinite(np.array(rec["c0_ml"], float)) & np.isfinite(d) & (np.array(rec["rc"]) // 100 != 4)
            J = ret & (v >= VMIN[rs] / 1.0001)
            spread[mt] += d[ret].tolist()
            if mt == 500.0:
                R = ret & (np.abs(c2pv + 8 / 3) > C2_TOL)
                re5 += d[R & J].tolist()
                re5_all += d[R].tolist()
            H = {h: int((np.array(rec["rc"]) // 100 == h).sum()) for h in (1, 2, 3, 4)}
            L.append(f"  {k} {int(rs) // 1000} TeV: kept new {int(new.sum())} old {int(old.sum())}; dropped by old only at v "
                     + (" ".join(f"{x:.1e}" for x in v[old & ~new]) or "-") + "; by new only at v "
                     + (" ".join(f"{x:.1e}" for x in v[new & ~old]) or "-")
                     + f"; max |dc2| judged {max(d[J], default=float('nan')):.1e}; rc hundreds (1 no test, 2 DP passed, "
                     f"3 quad passed, 4 unstable) {H}; cpu s/point {rec.get('cpu_s_per_point')}")
    L.append("  spread per mass (every returned point): " + ", ".join(
        f"m_t {mt:g} {max(x, default=float('nan')):.2e}" for mt, x in spread.items()))
    s5 = max(re5, default=float("inf"))
    valid = s5 < C2_VALID
    L.append(f"  m_t 500 readmitted points (|c2_pv + 8/3| > {C2_TOL:.2e}): spread judged {s5:.2e} over {len(re5)} "
             f"points (all v: {max(re5_all, default=float('nan')):.2e} over {len(re5_all)}): guard "
             + ("VALIDATED" if valid else "NOT validated: m_t 500 keeps label_events guard"))

    def res(mt, tag, rs):
        k = arms[(mt, tag)] if tag else key(mt)
        rec, p = S[k][rs], P[key(mt)][rs]
        c = np.where(keep[(mt, tag, rs)], np.array(rec["c0_ml"], float), np.nan)
        return np.array(rec["v"]), c, c - np.array(p["c0"]) - np.array(p["dhv"])

    # (2) the arms
    L.append(f"(2) arms: step = median of c0 - c0_pv - dhv over v {STEP_V[0]:g} .. {STEP_V[1]:g}; max |r| over judged "
             "points about the base build's (o_m - dhv_m) is not used: the step itself is the reading")
    st, ctl = {}, {}
    for mt, tag, k in [(mt, "", key(mt)) for mt in MTS] + sorted((m, t, k) for (m, t), k in arms.items()):
        for rs in ("1000000", "3000000"):
            if (mt, tag, rs) not in keep:
                continue
            v, c, r = res(mt, tag, rs)
            st[(mt, tag, rs)] = _step(r, v)
            J = v >= VMIN[rs] / 1.0001
            line = f"  m_t {mt:g} {tag or 'DP default'} {int(rs) // 1000} TeV: step {st[(mt, tag, rs)]:+.4f}"
            if tag and (mt, "", rs) in keep:
                _, c0, _ = res(mt, "", rs)
                dd = np.abs(c - c0)[J & np.isfinite(c - c0)]
                ctl[(mt, tag, rs)] = float(dd.max()) if dd.size else float("nan")
                line += f"; max |arm - DP default| judged {ctl[(mt, tag, rs)]:.1e}"
            L.append(line)
    # (3) the outcome, pre-stated in rev 16e
    g = lambda mt, tag, rs: st.get((mt, tag, rs), float("nan"))
    # an outcome needs every one of these sets; an absent or unreadable one is no read, never an outcome
    need = [(f"m_t {mt:g} qp 1000 TeV control", ctl.get((mt, "qp", "1000000"), float("nan"))) for mt in (100.0, 172.5)] \
        + [(f"m_t {mt:g} {t or 'DP default'} 3000 TeV step", g(mt, t, "3000000")) for mt in (100.0, 172.5) for t in ("qp", "")]
    miss = [n for n, x in need if not np.isfinite(x)]
    if miss:
        L.append("(3) no read: " + ", ".join(miss) + " missing")
        if verbose:
            print("\n".join(L))
        return "no read: " + ", ".join(miss) + " missing", L
    q0 = all(ctl.get((mt, "qp", "1000000"), float("inf")) <= TOL_Q for mt in (100.0, 172.5))
    q = {mt: g(mt, "qp", "3000000") for mt in (100.0, 172.5)}
    d = {mt: g(mt, "", "3000000") for mt in (100.0, 172.5)}
    if not q0:
        out = "Q0: the 1000 TeV quad control differs from double beyond 5e-4: the double 1000 TeV labels (rev 14, 16b) are suspect"
    elif all(abs(q[m]) <= TOL_1A for m in q):
        out = "Q1: quad removes the 3000 TeV step: MadLoop's double precision is wrong there; 3000 TeV is judged on quad labels"
    elif all(abs(q[m] - d[m]) <= TOL_1A for m in q):
        out = "Q3: quad keeps the step: not precision"
    else:
        out = "Q2: quad moves the step only partway: precision is part of it; 3000 TeV is not judged"
    lib = {t: g(172.5, t, "3000000") for t in ("redct", "redcol", "thr")}
    out += "; libraries (172.5, 3000 TeV, double): " + ", ".join(
        f"{t} not labelled" if not np.isfinite(x) else f"{t} step {x:+.4f} ({'removes it' if abs(x) <= TOL_1A else 'keeps it'})"
        for t, x in lib.items())
    L.append("(3) " + out)
    # (4) rev 16c's bars on the guarded labels
    G = {"build": S["build"]}
    for mt in MTS:
        G[key(mt)] = {}
        for rs in SQ:
            src = (mt, "qp") if (out.startswith("Q1") and rs == "3000000" and (mt, "qp", rs) in keep) else (mt, "")
            rec = S[arms[src] if src[1] else key(mt)][rs]
            use_new = valid or mt != 500.0
            c = np.where(keep[(*src, rs)], np.array(rec["c0_ml"], float), np.nan) if use_new else np.array(rec["c0"], float)
            G[key(mt)][rs] = dict(S[key(mt)][rs], c0=c.tolist(), n_bad=int((~np.isfinite(c)).sum()))
        if out.startswith("Q1") and (mt, "qp", "3000000") not in keep:
            L.append(f"(4) m_t {mt:g}: no quad set at 3000 TeV; its 3000 TeV stays on double labels")
    row, lines, _ = scan_compare(G, P, False)
    L += ["(4) " + x for x in lines]
    if verbose:
        print("\n".join(L))
    return out.split(":")[0] + " / ROW " + row, L


def read16h(scan=SCAN16E, pred=PRED):
    """rev 16h: 1000 TeV on the quad labels. Per mass with a quad set, r = MadLoop c0 - (top_pv + dhv) on the judged
    points (v >= VMIN), its median and max |r - median|, quad beside double; and the largest |quad - double| per v
    range, which bounds the double labels where no quad set exists (m_t 500)"""
    S = scan if isinstance(scan, dict) else json.load(open(scan))
    P = pred if isinstance(pred, dict) else json.load(open(pred))
    rs, L = "1000000", ["rev 16h: 1000 TeV, MadLoop - (top_pv + dhv) on judged points (v >= %.2e)" % VMIN["1000000"]]
    for mt, q in ((100.0, "v4_bbx_wpwm_mt100_qp_nlo:u"), (172.5, "v4_bbx_wpwm_mt172p5_qp_nlo:u")):
        p = P[key(mt)][rs]
        v = np.array(p["v"])
        J = v >= VMIN[rs] / 1.0001
        c = {}
        for tag, k in (("double", key(mt)), ("quad", q)):
            c[tag] = np.array(S[k][rs]["c0_ml"], float)
            r = (c[tag] - np.array(p["c0"]) - np.array(p["dhv"]))[J]
            m = float(np.median(r))
            i = int(np.argmax(np.abs(r - m)))
            L.append(f"  m_t {mt:g} {tag}: median {m:+.2e}, max |r - median| {abs(r[i] - m):.2e} at v {v[J][i]:.1e}")
        dd = np.abs(c["quad"] - c["double"])
        for lo, hi in ((VMIN[rs], 1e-2), (1e-2, 0.1001)):
            K = J & (v >= lo / 1.0001) & (v <= hi)
            L.append(f"  m_t {mt:g} |quad - double| over v {lo:.1e} .. {min(hi, 0.1):.1e}: max {dd[K].max():.2e}")
    p = P[key(500.0)][rs]   # m_t 500 has no quad set at 1000 TeV: its double residual per v range, beside the bounds above
    v = np.array(p["v"])
    J = v >= VMIN[rs] / 1.0001
    r = np.array(S[key(500.0)][rs]["c0_ml"], float) - np.array(p["c0"]) - np.array(p["dhv"])
    m = float(np.nanmedian(r[J]))
    for lo, hi in ((VMIN[rs], 1e-2), (1e-2, 0.1001)):
        K = J & (v >= lo / 1.0001) & (v <= hi) & np.isfinite(r)
        L.append(f"  m_t 500 double |r - median| over v {lo:.1e} .. {min(hi, 0.1):.1e}: max {np.abs(r[K] - m).max():.2e} "
                 f"({int(K.sum())} points)")
    return L


# ---------------------------------------------------------------- selftest
def _synth():
    """a prediction layout on the scan's grid without top_pv: c0 = fwd_top's form, dhv = C_F (Gamma/m)^2 x/(1+x)"""
    from analysis.loop_r.top_heldout import V
    g = {100.0: 9.39e-4, 172.5: 8.646e-3, 500.0: 8.19e-2}
    P = {}
    for mt in MTS:
        P[key(mt)] = {"m_t": mt}
        for rs in SQ:
            s = float(rs) ** 2
            x = V * s / mt ** 2
            Lm = np.log(s / (V * s + mt ** 2))
            P[key(mt)][rs] = {"v": V.tolist(), "c0": (CF * Lm ** 2 - 3 * CF * Lm + 0.1 * math.log(mt) * Lm).tolist(),
                              "dhv": (CF * g[mt] ** 2 * x / (1 + x)).tolist(), "Urun.dl": [0.0] * len(V)}
    return P


def _fake(P, f):
    """MadLoop stand-in: top_pv + dhv + f(mt, rs, v), with MadLoop's onset noise below VMIN/10"""
    S = {"build": {}}
    rng = np.random.default_rng(1)
    for mt in MTS:
        S[key(mt)] = {}
        for rs in SQ:
            r = P[key(mt)][rs]
            v = np.array(r["v"])
            c = np.array(r["c0"]) + np.array(r["dhv"]) + f(mt, rs, v)
            c = np.where(v < VMIN[rs] / 10, c + rng.normal(0, 1, len(v)), c)
            S[key(mt)][rs] = dict(r, c0=c.tolist(), n_bad=0)
    return S


def _fake16e(P, step=0.186, qp=0.0, ctl=0.0, noise=1e-6, libs=None):
    """rev 16e's job stand-in on _synth's grid: raw fields, c2 shifted at 500 by a build-width term the old guard
    drops; the double sets carry `step` at 3000 TeV, the quad arms `qp` (and `ctl` at 1000 TeV); libs: {tag: step}"""
    from analysis.loop_r.top_heldout import V, name, ARMS_16E
    rng = np.random.default_rng(3)
    C2 = {}
    for mt in MTS:
        C2[key(mt)] = {rs: (-8 / 3 - (1.8e-2 if mt == 500.0 else 1e-5) * (V * float(rs) ** 2 / mt ** 2)
                            / (1 + V * float(rs) ** 2 / mt ** 2)).tolist() for rs in SQ}
    def rec(mt, rs, f):
        r = P[key(mt)][rs]
        c = np.array(r["c0"]) + np.array(r["dhv"]) + f
        c2 = np.array(C2[key(mt)][rs]) + rng.normal(0, noise, len(V))
        old = np.abs(c2 + 8 / 3) <= C2_TOL
        return dict(r, c0=np.where(old, c, np.nan).tolist(), c0_ml=c.tolist(), c2=c2.tolist(), rc=[211] * len(V),
                    n_bad=int((~old).sum()))
    S = {"build": {}}
    for mt in MTS:
        S[key(mt)] = {rs: rec(mt, rs, step if rs == "3000000" else 0.0) for rs in SQ}
    libs = libs or {}
    for mt, tag, sq in ARMS_16E:
        f = {"qp": lambda rs: qp if rs == "3000000" else ctl}.get(tag, lambda rs: libs.get(tag, step))
        S[name(mt, tag) + "_nlo:u"] = {str(int(rs)): rec(mt, str(int(rs)), f(str(int(rs)))) for rs in sq}
    return S, C2


def selftest16e():
    P = _synth()
    S, C2 = _fake16e(P)
    o, L = read16e(S, P, C2, False)
    assert o == "Q1 / ROW A", (o, [x for x in L if "ROW" in x or x.startswith("(3)")])
    assert any("VALIDATED" in x for x in L) and any("by new only at v" in x and "by new only at v -" not in x for x in L)
    assert read16e(*_fake16e(P, qp=0.186)[:1], P, C2, False)[0].startswith("Q3 / ROW E")
    assert read16e(_fake16e(P, ctl=1e-3)[0], P, C2, False)[0].startswith("Q0")
    assert read16e(_fake16e(P, qp=0.09)[0], P, C2, False)[0].startswith("Q2 / ROW E")
    S, C2n = _fake16e(P, noise=1e-3)
    o, L = read16e(S, P, C2n, False)
    assert any("NOT validated" in x for x in L), L[:3]
    S, _ = _fake16e(P)   # c2_ML off by 1e-3 on the readmitted 500 points only: within C2_TOL, so kept, but not validated
    for k, mt in [(key(500.0), 500.0)] + [(k, m) for (m, t), k in _arm_keys(S).items() if m == 500.0]:
        for rs, r in S[k].items():
            c2pv = np.array(C2[key(mt)][rs])
            r["c2"] = np.where(np.abs(c2pv + 8 / 3) > C2_TOL, np.array(r["c2"]) + 1e-3, r["c2"]).tolist()
    o, L = read16e(S, P, C2, False)
    assert any("NOT validated" in x for x in L), [x for x in L if "readmitted" in x]
    o, L = read16e(_fake16e(P, libs={"redcol": 0.0})[0], P, C2, False)
    assert "redcol step +0.0000 (removes it)" in L[[x.startswith("(3)") for x in L].index(True)], L
    S, _ = _fake16e(P)
    S[_arm_keys(S)[(172.5, "redct")]]["3000000"] = {"error": "STOP Only CutTools and Ninja", "label_s": 1.0}
    assert read16e(S, P, C2, False)[0] == "Q1 / ROW A"   # an arm's label error loses only that arm
    o, L = read16e(S, P, C2, False)
    assert "redct not labelled" in L[[x.startswith("(3)") for x in L].index(True)], L
    # a quad set an outcome needs, dropped or errored: no read, never Q0 / Q2
    for mt, rs in ((172.5, "1000000"), (100.0, "3000000")):
        S, _ = _fake16e(P)
        S[_arm_keys(S)[(mt, "qp")]][rs] = {"error": "STOP Only CutTools and Ninja", "label_s": 1.0}
        o = read16e(S, P, C2, False)[0]
        assert o.startswith("no read:") and f"m_t {mt:g} qp" in o, o
        S, _ = _fake16e(P)
        del S[_arm_keys(S)[(mt, "qp")]][rs]
        o = read16e(S, P, C2, False)[0]
        assert o.startswith("no read:") and f"m_t {mt:g} qp" in o, o
    print("selftest16e ok")


def selftest():
    selftest16e()
    P = _synth()
    z = lambda mt, rs, v: 0 * v
    assert scan_compare(_fake(P, z), P, False)[0] == "A"
    # a synthetic constant offset not in the model: (1a) holds, (1b) fails at that mass -> G
    row, _, st = scan_compare(_fake(P, lambda mt, rs, v: (2e-3 if mt == 500.0 else 0) + 0 * v), P, False)
    assert row == "G" and st[500.0] == "B" and st[100.0] == "P", (row, st)
    # a constant offset inside (1b)'s 5e-6 floor at 100: still A
    assert scan_compare(_fake(P, lambda mt, rs, v: (3e-6 if mt == 100.0 else 0) + 0 * v), P, False)[0] == "A"
    # failures growing with |u| at 500 -> B
    grow = lambda mt, rs, v: np.where(mt == 500.0, 0.03 * np.clip(np.log10(v * float(rs) ** 2 / mt ** 2), 0, None), 0)
    row, _, st = scan_compare(_fake(P, grow), P, False)
    assert row == "B" and st[500.0] == "A", (row, st)
    # failure at 100 only -> C; at both masses -> E; in the lowest judged decade only -> F
    assert scan_compare(_fake(P, lambda mt, rs, v: np.where((mt == 100.0) & (v > 1e-3), 0.05, 0)), P, False)[0] == "C"
    assert scan_compare(_fake(P, lambda mt, rs, v: np.where((mt != 172.5) & (v > 1e-3), 0.05, 0)), P, False)[0] == "E"
    low = lambda mt, rs, v: np.where((mt == 500.0) & (v >= VMIN[rs] / 1.0001) & (v < 2 * VMIN[rs]), 0.05, 0)
    row, _, st = scan_compare(_fake(P, low), P, False)
    assert row == "F" and st[500.0] == "Alow", (row, st)
    # the 172.5 control failing -> E whatever the new masses do
    assert scan_compare(_fake(P, lambda mt, rs, v: np.where((mt == 172.5) & (v > 1e-2), 0.05, 0)), P, False)[0] == "E"
    # only (2) fails: (1a) bounds c0 to 0.01, so the readouts can move only through the reader's other input, the
    # job's own U parts (a reader artefact); a 0.2 L^2 in the job's Urun.dl at 500 moves fwd_top's a there -> D
    S = _fake(P, z)
    for rs in SQ:
        r = S[key(500.0)][rs]
        r["Urun.dl"] = (0.2 * np.log(1 / np.array(r["v"])) ** 2).tolist()
    row, _, st = scan_compare(S, P, False)
    assert row == "D" and st[500.0] == "P", (row, st)
    assert scan_compare({"stop": "x"}, P, False)[0] == "no read"
    # a mass whose judged points all come back NaN is no read, not a physics row (repo-reviewer FIX 087242723)
    row, _, st = scan_compare(_fake(P, lambda mt, rs, v: np.where(mt == 500.0, np.nan, 0)), P, False)
    assert row == "no read" and st[500.0] == "none", (row, st)
    # rev 16c: Gaussian noise sigma 2e-3 on the judged 500 GeV / 100 TeV points over top_pv + dhv is P and row A
    # pointwise; the old |dev - o_m| <= 0.01 (dhv's own 0 .. 8.9e-3 spread plus the noise) fails it
    rng = np.random.default_rng(7)
    def noisy(mt, rs, v):
        return np.where((mt == 500.0) & (rs == "100000") & (v >= VMIN[rs] / 1.0001), rng.normal(0, 2e-3, len(v)), 0)
    S = _fake(P, noisy)
    row, _, st = scan_compare(S, P, False)
    assert row == "A" and st[500.0] == "P", (row, st)
    d = np.concatenate([np.array(S[key(500.0)][rs]["c0"]) - np.array(P[key(500.0)][rs]["c0"]) for rs in SQ])
    jj = np.concatenate([np.array(P[key(500.0)][rs]["v"]) >= VMIN[rs] / 1.0001 for rs in SQ])
    assert (np.abs(d[jj] - np.median(d[jj])) > TOL_1A).any(), "the old (1a) should fail on this case"
    # dhv at one point of top_pv.json (m_t 300, 100 TeV, v = 10^-3.4): c0_MadLoop - c0_top_pv there is +1.1050e-3
    d = dhv((300.0, 1e5, 10 ** -3.4))
    assert abs(d - 1.1049e-3) < 2e-7, d
    print("selftest ok")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if cmd == "selftest":
        selftest()
    elif cmd == "offset":
        t = offset_read()
        open(os.path.join(DATA, "top_scan_offset.txt"), "w").write(t + "\n")
        print(t)
    elif cmd == "pred":
        pred()
    elif cmd == "regge":
        t = regge_check()
        open(os.path.join(DATA, "top_scan_regge_check.txt"), "w").write(t + "\n")
        print(t)
    elif cmd == "predread":
        t = pred_read()
        open(os.path.join(DATA, "top_scan_pred4_read.txt"), "w").write(t + "\n")
        print(t)
    elif cmd == "compare":
        print("\n".join(scan_compare(verbose=False)[1]))   # every return path, the early "no read" ones too
    elif cmd == "c2pred":
        c2pred()
    elif cmd == "read16h":
        t = "\n".join(read16h())
        print(t)
        open(os.path.join(DATA, "top_scan_16h_read.txt"), "w").write(t + "\n")
    elif cmd == "read16e":
        t = "\n".join(read16e(verbose=False)[1])
        open(os.path.join(DATA, "top_scan_16e_read.txt"), "w").write(t + "\n")
        print(t)
    elif cmd == "triage":
        t = triage()
        open(os.path.join(DATA, "top_scan_triage.txt"), "w").write(t + "\n")
        print(t)
    else:
        sys.exit(__doc__)
