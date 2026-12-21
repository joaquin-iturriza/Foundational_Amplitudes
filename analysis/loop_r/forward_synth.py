"""loop_r step 26 (design analysis/loop_r/design_step26.txt rev 4, design reviewed 2026-12-18): c0's own asymptotic L^2
coefficient against U's on the 2 -> 2 sides whose Born exchanges nothing, on synthetic points labelled by the truth's
own evaluator.

Per side: 2 -> 2 events placed at |t_side|/s = 10^-1 ... 10^-6 (5 per decade, fixed azimuth; t side |(p0-p2)^2|,
u side |(p0-p3)^2|) at sqrt s = 1, 10, 100 TeV, on a side with a massive final down to 10^-10 at 100 TeV (|t| = 1 GeV^2
<< M_V^2 << s), the final masses the pool's own; labelled with mg5_pipeline_final.lhe_label_virt (the catalog's
evaluator at its settings), c0 = value/born, ok False counted and left out. U on the same points, each with its parts
(dl, soft, fwd, ...): Urun, the U of the finished V/B - U runs (forward=True, soft_x0 0.7, the U in force); Uch and
Uch_nosoft, the proposed forward='channel' with the soft term on and off; the colour-correlated Borns by
tools/colour_born (setup + colour_correlations), checked against the pool's sidecar on 5 pool events (< 1e-9, else
the side is not read). Per series: a(k), the L^2 coefficient of a L^2 + b L + c over |t|/s in [10^-(k+1), 10^-(k-1)];
a_inf = a(k_max), d = max(|a(k_max) - a(k_max - 1)|, the fit's coefficient error from its residuals). Outcome per U on
Delta = a_inf(c0 - U) (outcome()): ii no term, iv U over-subtracts, i a term c0 has that U lacks; iii on every side
when a control fails: b b~ -> b b~ t and b g -> b g t (c0 - U_dl at C_A = 3 within 3 d), b b~ -> gamma gamma t
(truth - qqv_closed.py one constant, spread <= 1e-6 of c0's, in either Born convention), every cc check.
    python3 analysis/loop_r/forward_synth.py collect   # CC CPU job -> data/forward_synth.json
    python3 analysis/loop_r/forward_synth.py summary   # controls, per side and sqrt s: a_inf and d of each series, outcomes
    python3 analysis/loop_r/forward_synth.py amp_read  # step 27: U_amp on the v2 points -> data/forward_amp_read.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "data", "forward_synth.json")
OUT_ALL = os.path.join(HERE, "data", "forward_synth_all.json")   # v2: every side of every 2 -> 2 pool (sides_all)
SQRTS = (1e3, 1e4, 1e5)
V = 10.0 ** -np.arange(1, 6.0001, 0.2)          # |t_side|/s, 5 per decade
V_MASSIVE = 10.0 ** -np.arange(1, 10.0001, 0.2)  # a massive final at 100 TeV: |t| down to 1 GeV^2 << M_V^2 << s
SIDES = [  # the 16 no-exchange sides (forward_cat facts none_sides @b4ad6c969) and 3 controls
    "v4_bbx_bbx_nlo:u", "v4_bbx_ccx_qcdborn_nlo:u", "v4_bg_ab_nlo:u", "v4_bg_bz_nlo:t", "v4_db_bd_nlo:t",
    "v4_ddx_bbx_qcdborn_nlo:u", "v4_ddx_ccx_qcdborn_nlo:u", "v4_ddx_ddx_nlo:u", "v4_ddx_wpwm_nlo:t", "v4_dg_ad_nlo:u",
    "v4_dg_dz_nlo:t", "v4_dg_uwm_nlo:t", "v4_ds_ds_nlo:u", "v4_dsx_cxu_nlo:t", "v4_us_cd_nlo:t", "v4_uux_wpwm_nlo:u",
    "v4_bbx_bbx_nlo:t", "v4_bg_bg_nlo:t", "v4_bbx_aa_nlo:t"]


def sides_all():
    """v2 (the corrected-U design's input): both sides of every 2 -> 2 one-loop pool forward_cat reads (catalog_v4 and
    the hand pair), the exchange sides included"""
    from analysis.loop_r.forward_cat import pools
    return [f"{n}:{s}" for n, _ in pools() for s in "tu"]


def events(sqrts, side, m2, m3, V=V):
    """(n, 4, 4) momenta, p0 = +z, p1 = -z, the final X (leg 2 on the t side, 3 on the u side) at |(p0 - p_X)^2| = v s
    for each v in V that the masses allow; returns (momenta, v kept)"""
    s, E = sqrts ** 2, sqrts / 2
    mX, mY = (m2, m3) if side == "t" else (m3, m2)
    EX = (s + mX ** 2 - mY ** 2) / (2 * sqrts)
    P = np.sqrt(max(EX ** 2 - mX ** 2, 0.0))
    c = (EX - (mX ** 2 + V * s) / (2 * E)) / P          # t = mX^2 - 2E(EX - P cos) = -v s
    keep = np.abs(c) <= 1
    c, v = c[keep], V[keep]
    sn = np.sqrt(1 - c ** 2)
    n = len(c)
    p = np.zeros((n, 4, 4))
    p[:, 0] = [E, 0, 0, E]
    p[:, 1] = [E, 0, 0, -E]
    X, Y = (2, 3) if side == "t" else (3, 2)
    p[:, X] = np.stack([np.full(n, EX), P * sn, np.zeros(n), P * c], 1)
    p[:, Y] = np.stack([np.full(n, sqrts - EX), -P * sn, np.zeros(n), -P * c], 1)
    return p, v


def coeffs(v, y, full=False):
    """{k: (a, its error from the fit's residuals)}: the L^2 coefficient of a L^2 + b L + c over |t|/s in
    [10^-(k+1), 10^-(k-1)], L = ln(1/v), for every k the points cover; full: (a, da, b, db)"""
    L = np.log(1 / v)
    out = {}
    for k in range(1, int(round(-np.log10(v.min())))):
        m = (v <= 10.0 ** -(k - 1) * 1.0001) & (v >= 10.0 ** -(k + 1) / 1.0001) & np.isfinite(y)
        if m.sum() >= 6:
            c, cov = np.polyfit(L[m], y[m], 2, cov="unscaled")
            res = y[m] - np.polyval(c, L[m])
            s2 = float(res @ res) / max(m.sum() - 3, 1)
            e = np.sqrt(np.maximum(np.diag(cov) * s2, 0.0))
            out[k] = (float(c[0]), float(e[0])) + ((float(c[1]), float(e[1])) if full else ())
    return out


def settle(dec, i=0):
    """(coefficient i of the most forward window, d = max(its shift from the window one decade wider, its fit error),
    inf without one) of coeffs' {k: (a, da[, b, db])}, keys int or str; i = 0 the L^2 coefficient a, 1 the L one b"""
    k = max(dec, key=int)
    prev = next((dec[j] for j in dec if int(j) == int(k) - 1), None)
    c = dec[k][2 * i]
    return c, max(abs(c - prev[2 * i]) if prev is not None else np.inf, dec[k][2 * i + 1])


def a_inf(v, y):
    """(a_inf, d): a of the most forward window, d = max(its shift from the window one decade wider, its fit error)"""
    a = coeffs(v, y)
    if len(a) < 2:
        return None
    return settle(a, 0) + ({str(j): x[0] for j, x in a.items()},)


def t1x(pdg, X, cc=None, legs=None):
    """<T_1.T_X>/B (legs 0 and X; 0 when either is colourless): the pool's colour-correlated Borns (median over the
    points, constant for a pure-QCD Born) or loop_factor's colour matrix"""
    import loop_factor as LF
    if not (LF._massless_type(pdg[0]) and LF._massless_type(pdg[X])):
        return 0.0
    if cc is not None:
        legs = list(legs)
        return float(np.median(np.asarray(cc)[:, legs.index(0), legs.index(X)]))
    col, Mx = LF.colour_matrix(pdg)
    return float(Mx[col.index(0), col.index(X)])


def side_class(name, pdg, side, sub=False, cc=None, legs=None):
    """the class of a massless 2 -> 2 side (legs 0, 1 in; X = 2 on the t side, 3 on the u side) by what its Born
    exchanges, from loop_factor: 'gluon' or 'quark' (exchange_casimir C_x > 0: C_A or C_F; sub: 'quark_vv' where the
    finals are colourless, q q~ -> gamma gamma, on which U carries -3 C_F L), 'w' (a W between two quark lines),
    'mixed' (four quarks, nothing exchanged here and a gluon on the other side, the pool's Born mixing QCD and
    electroweak orders: no 'qcdborn' in its name), 'flavour' (nothing exchanged, legs 0 and X share colour:
    t1x not 0, from the pool's colour-correlated Borns cc (legs: their leg order) where given), 'none'"""
    import loop_factor as LF
    X = 2 if side == "t" else 3
    ty = [LF._massless_type(x) for x in pdg]
    C = LF.exchange_casimir(pdg, X)
    if C > 0:
        return "gluon" if C > 2 else "quark_vv" if sub and not any(ty[2:]) else "quark"
    if LF._w_side(pdg, X):
        return "w"
    if ty == ["q"] * 4 and "qcdborn" not in name and LF.exchange_casimir(pdg, 5 - X) > 0:
        return "mixed"
    return "flavour" if abs(t1x(pdg, X, cc, legs)) > 1e-12 else "none"


# the U of the finished V/B - U runs (forward=True, soft on), the proposed forward='channel' with the soft term on and off
US_STEP26 = (("Urun", dict(soft_x0=0.7, forward=True)), ("Uch", dict(soft_x0=0.7, forward="channel")),
             ("Uch_nosoft", dict(forward="channel")))


def label_points(name, pdg, p, prep=None, legs=None, us=US_STEP26):
    """(record, born) of the momenta p (n, legs, 4, the entry's row order) labelled with the entry's own evaluator
    (mg5_pipeline_final.lhe_label_virt): c0 = value/born, ok False left as nan and counted (n_bad); the
    colour-correlated Borns by tools/colour_born (prep = colour_born.setup(name), legs its coloured legs) when given;
    each U of `us` (tag, loop_factor keywords) with its parts (dl, soft, fwd, ...), so the term that is off is named.
    read_side's block (step 26), shared with synth5 (step 28)."""
    for d in (ROOT, os.path.join(ROOT, "tools")):
        if d not in sys.path:
            sys.path.insert(0, d)
    import mg5_pipeline_final as mg
    import colour_born as CB
    from loop_factor import loop_factor
    val, ok, born, _ = mg.lhe_label_virt(name, p)
    c0 = np.where(ok, val / born, np.nan)
    cc = np.stack([CB.colour_correlations(*prep[:3], q)[0] for q in p]) if prep else None
    Us = {}
    bc = lambda x: np.broadcast_to(np.asarray(x, np.float64), (len(p),))
    for tag, kw in us:
        parts = {}
        loop_factor(p, np.broadcast_to(np.asarray(pdg), (len(p), len(pdg))), cc=cc, cc_legs=legs, parts=parts, **kw)
        Us[tag] = sum(bc(x) for x in parts.values()) if parts else np.zeros(len(p))
        for k, x in parts.items():
            Us[f"{tag}.{k}"] = bc(x)
    r = {"c0": c0.tolist(), "n_bad": int((~ok).sum()), **{k: u.tolist() for k, u in Us.items()}}
    if cc is not None:   # <T_I.T_J>/B per point over cc_legs, so a U built later is evaluated on these points
        r["cc"], r["cc_legs"] = cc.tolist(), [int(x) for x in legs]
    return r, born


def read_side(key):
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import colour_born as CB
    from analysis.common.readers import find_pool
    from experiment import AmplitudeExperiment as E
    import datagen
    name, side = key.split(":")
    f = (find_pool(name, None, role="test", data_dir=datagen.frozen_dir(), any_window=True)   # any role: masses, cc check
         or find_pool(name, None, role="val", data_dir=datagen.frozen_dir(), any_window=True)
         or find_pool(name, None, role="train", data_dir=datagen.train_cache_dir(), any_window=True))
    a = np.asarray(np.load(f, mmap_mode="r")[:200], np.float64)
    pdg = [int(x) for x in a[0, 16:20]]
    pp = a[:, :16].reshape(-1, 4, 4)
    m2 = lambda q: float(np.sqrt(max(np.median(q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(1)), 0.0)))
    m_2, m_3 = m2(pp[:, 2]), m2(pp[:, 3])
    m_2, m_3 = (0.0 if x < 1e-3 else x for x in (m_2, m_3))
    legs, ccp = E._cc_born_of_pool(f, 5)
    prep = None
    out = {"pdg": pdg, "masses": [m_2, m_3]}
    if ccp is not None:   # the cc route on 5 pool events against the pool's sidecar
        prep = CB.setup(name)
        diff = max(float(np.abs(CB.colour_correlations(*prep[:3], pp[i])[0] - ccp[i]).max()) for i in range(5))
        out["cc_check_max"] = diff
        if not diff < 1e-9:
            out["skip"] = "cc check"
            return out
    for rs in SQRTS:
        p, v = events(rs, side, m_2, m_3, V_MASSIVE if (rs == SQRTS[-1] and max(m_2, m_3) > 0) else V)
        if len(v) < 10:
            continue
        r = {"v": v.tolist(), **label_points(name, pdg, p, prep, legs)[0]}
        if name == "v4_bbx_aa_nlo":
            from analysis.loop_r import qqv_closed as Q
            proc, s, t, u, mu2 = Q.agt_invariants(p, pdg)
            r["closed"] = Q.c_coeffs(proc, s, t, u, mu2)[2].tolist()
            r["closed4"] = Q.c_coeffs(proc, s, t, u, mu2, born4=True)[2].tolist()
        out[str(int(rs))] = r
    return out


CONTROLS = {"v4_bbx_bbx_nlo:t": "gluon", "v4_bg_bg_nlo:t": "gluon", "v4_bbx_aa_nlo:t": "closed"}


def outcome(D, Uo):
    """design rev 4, on Delta = a_inf(c0 - U): (ii) |Delta| <= 3 d; (iv) Delta beyond 3 d with the sign opposite to U's
    own present a_inf (U over-subtracts); (i) otherwise (a term c0 has that U lacks)"""
    if abs(D["a_inf"]) <= 3 * D["d"]:
        return "ii"
    if abs(Uo["a_inf"]) > 3 * Uo["d"] and np.sign(D["a_inf"]) != np.sign(Uo["a_inf"]):
        return "iv"
    return "i"


def summary(d):
    out = {}
    for key, e in d.items():
        if "error" in e or "skip" in e:
            out[key] = {k: e[k] for k in ("error", "skip", "cc_check_max") if k in e}
            continue
        o = out[key] = {"cc_check_max": e.get("cc_check_max")}
        for rs in [k for k in e if k.isdigit()]:
            r = e[rs]
            v, c0 = np.array(r["v"]), np.array(r["c0"], float)
            row = {"n_bad": r["n_bad"], "n": len(v)}
            if r["n_bad"]:   # the points the evaluator returned no value for, left out of every fit, listed apart
                row["bad_v"] = v[~np.isfinite(c0)].tolist()
                row["bad_vmax"] = float(v[~np.isfinite(c0)].max())
            Uk = [k for k in r if k.startswith("U")]
            for tag, y in [("c0", c0)] + [(k, np.array(r[k])) for k in Uk] + \
                          [("c0-" + k, c0 - np.array(r[k])) for k in ("Urun", "Uch", "Uch_nosoft", "Urun.dl") if k in r]:
                q = a_inf(v, y)
                if q:
                    row[tag] = {"a_inf": q[0], "d": q[1], "a": q[2]}
            for tag in ("closed", "closed4"):   # both Born conventions of qqv_closed.py: truth - closed form one constant?
                if tag in r:
                    res = c0 - np.array(r[tag])
                    row[tag + "_spread_rel"] = float(np.nanstd(res) / np.nanstd(c0))
            o[rs] = row
    # the controls (design (iii)): the gluon-exchange sides' c0 - U_dl at C_A within 3 d, MadLoop against the closed form
    # (either Born convention, the one passing named), every cc check below 1e-9
    ctl = {}
    for key, kind in CONTROLS.items():
        for rs, row in ((k, x) for k, x in out.get(key, {}).items() if k.isdigit()):
            if kind == "gluon":
                D = row.get("c0-Urun.dl")
                ctl[f"{key}@{rs}"] = bool(D and abs(D["a_inf"] - 3.0) <= 3 * D["d"])
            else:
                ok = [t for t in ("closed", "closed4") if row.get(t + "_spread_rel", 1.0) <= 1e-6]
                ctl[f"{key}@{rs}"] = ok[0] if ok else False
        if not any(k.startswith(key + "@") for k in ctl):
            ctl[key] = False   # a control that was not read fails
    ctl["cc"] = all(x.get("cc_check_max") is None or x["cc_check_max"] < 1e-9 for x in out.values())
    good = all(bool(v) for v in ctl.values())
    for key, o in out.items():
        for rs, row in ((k, x) for k, x in o.items() if k.isdigit()):
            for U in ("Urun", "Uch", "Uch_nosoft"):
                if row.get("c0-" + U) and row.get(U):
                    row["outcome_" + U] = outcome(row["c0-" + U], row[U]) if good else "iii"
    return {"controls": ctl, "controls_pass": good, "sides": out}


SITE = r'''
import json, sys, traceback
from analysis.loop_r.forward_synth import SIDES, read_side, sides_all
out = {}
for key in (sides_all() if sys.argv[1:] == ["v2"] else SIDES):
    try:
        out[key] = read_side(key)
    except Exception:
        out[key] = {"error": traceback.format_exc()[-1500:]}
print("FWDSYNTH " + json.dumps(out))
'''


CLASS = {  # the 16 sides by what the Born carries on that side (forward_cat facts none_sides), for the figure's markers
    "v4_bbx_bbx_nlo:u": "qq", "v4_bbx_ccx_qcdborn_nlo:u": "qq", "v4_db_bd_nlo:t": "qq", "v4_ddx_bbx_qcdborn_nlo:u": "qq",
    "v4_ddx_ccx_qcdborn_nlo:u": "qq", "v4_ddx_ddx_nlo:u": "qq", "v4_ds_ds_nlo:u": "qq",
    "v4_dsx_cxu_nlo:t": "fc", "v4_us_cd_nlo:t": "fc",
    "v4_bg_bz_nlo:t": "qgv", "v4_dg_dz_nlo:t": "qgv", "v4_dg_uwm_nlo:t": "qgv",
    "v4_bg_ab_nlo:u": "qga", "v4_dg_ad_nlo:u": "qga",
    "v4_ddx_wpwm_nlo:t": "ww", "v4_uux_wpwm_nlo:u": "ww"}


def plot(S, rs="1000", tag=""):
    """figs/forward_synth: a_inf(c0) against a_inf(U) per side at sqrt s = 1 TeV, one panel per U (the runs', per-side
    with the soft term on, per-side with it off); on the diagonal U takes out the amplitude's forward double log"""
    import subprocess
    assert sorted(CLASS) == sorted(SIDES[:16]), "CLASS is not the 16 sides"
    recs = []
    for i, U in enumerate(("Urun", "Uch", "Uch_nosoft")):
        for side, cl in CLASS.items():
            o = S["sides"][side][rs]
            recs.append({"panel": i, "arm": cl, "x": o[U]["a_inf"], "y": o["c0"]["a_inf"], "yerr": o["c0"]["d"],
                         "xerr": o[U]["d"]})
    lo, hi = min(min(r["x"], r["y"]) for r in recs) - 0.2, max(max(r["x"], r["y"]) for r in recs) + 0.2
    recs += [{"panel": i, "arm": "diag", "x": v, "y": v} for i in range(3) for v in (lo, hi)]
    mk = lambda lab, c, m: {"label": lab, "color": c, "marker": m, "line": ""}
    spec = {"kind": "panels", "out": "analysis/loop_r/figs/forward_synth" + tag, "records": recs,
            "panels": [{"label": "as trained", "xlabel": r"$a_\infty(U)$"},
                       {"label": "per side, soft on", "xlabel": r"$a_\infty(U)$"},
                       {"label": "per side, soft off", "xlabel": r"$a_\infty(U)$"}],
            "ylabel": rf"$a_\infty(V/B)$, $\sqrt{{\hat s}}={int(rs) // 1000}$ TeV", "xscale": "linear", "yscale": "linear",
            "arms": {"diag": {"label": r"$a_\infty(V/B)=a_\infty(U)$", "color": "grey", "marker": None, "line": "--"},
                     "qq": mk(r"$qq'\to qq'$, side without exchange", "blue", "D"),
                     "fc": mk(r"$us\to cd$, $d\bar s\to\bar c u$", "grey", "^"),
                     "qgv": mk(r"$qg\to qZ$, $qg\to q'W$", "red", "o"),
                     "qga": mk(r"$qg\to\gamma q$, $u$ side", "orange", "s"),
                     "ww": mk(r"$q\bar q\to W^+W^-$, side without exchange", "green", "v")}}
    f = os.path.join(HERE, "data", "curve_specs", f"forward_synth{tag}.json")
    json.dump(spec, open(f, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


def amp_read(d):
    """step 27 test (i) (design rev 3): on the placed points of every side (data/forward_synth_all.json), U_amp =
    loop_factor forward='amplitude' (soft_x0 0.7 as configured; its skip acts where the gluon cannot be soft) rebuilt
    on the same momenta (events(), the stored v and masses) and colour-correlated Borns (stored per point); per side and
    sqrt s: a_inf and d of c0 - U_amp, of U_amp and of c0 - U_run, the rebuilt U_dl's largest difference from the
    stored one, and (A4) per decade k the L^2 and L coefficients of c0 - U_dl and of c0 - U_amp on the massive sides"""
    sys.path.insert(0, ROOT)
    from loop_factor import loop_factor
    out = {}
    for key, e in d.items():
        if "error" in e or "skip" in e:
            out[key] = {"skip": e.get("skip") or "error"}
            continue
        side = key.split(":")[1]
        m2, m3 = e["masses"]
        o = out[key] = {}
        for rs in [k for k in e if k.isdigit()]:
            r = e[rs]
            Vg = V_MASSIVE if (int(rs) == int(SQRTS[-1]) and max(m2, m3) > 0) else V
            p, v = events(float(rs), side, m2, m3, Vg)
            assert np.allclose(v, r["v"]), (key, rs, "placed points differ from the stored ones")
            cc = np.asarray(r["cc"]) if "cc" in r else None
            pdg = np.broadcast_to(np.asarray(e["pdg"]), (len(p), 4))
            parts = {}
            loop_factor(p.reshape(len(p), -1), pdg, soft_x0=0.7, forward="amplitude", cc=cc, cc_legs=r.get("cc_legs"),
                        parts=parts)
            bc = lambda x: np.broadcast_to(np.asarray(x, np.float64), (len(p),))
            Ua = sum(bc(x) for x in parts.values()) if parts else np.zeros(len(p))
            c0, dl = np.array(r["c0"], float), np.array(r["Urun.dl"], float)
            row = {"dl_rebuilt_max": float(np.abs(bc(parts.get("dl", 0.0)) - dl).max()), "terms": sorted(parts)}
            for tag, y in (("c0-Uamp", c0 - Ua), ("Uamp", Ua), ("c0-Urun", c0 - np.array(r["Urun"], float)),
                           ("c0-Udl", c0 - dl), ("c0", c0)):
                q = a_inf(v, y)
                if q:
                    row[tag] = {"a_inf": q[0], "d": q[1]}
            if True:   # per decade, [a, da, b, db] (the L^2 and L coefficients, their fit errors); every side (single logs)
                for tag, y in (("c0-Udl", c0 - dl), ("c0-Uamp", c0 - Ua)):
                    row["decades_" + tag] = {str(k): list(x) for k, x in coeffs(v, y, full=True).items()}
            o[rs] = row
    return out


SETTLE = 0.01   # par:loopr_forward_synth's settling bar on d


def placed_facts(amp, cat, synth):
    """step 27 (a): the forward verdict per side on placed points, the rule of step 27 (a) / par:loopr_forward_synth:
    a side settles when d < SETTLE; on a massless side with an exchange (C_x > 0) a_inf(c0 - U_dl) = C_x holds when
    settled and |a_inf - C_x| <= 3 d; under U_amp a side keeps no double log when |a_inf(c0 - U_amp)| <= 3 d (settled
    or not, the unsettled listed). Per sqrt s and class (gluon C_x = 3, quark C_x = 4/3 massless, massive exchange,
    none): counts, a ranges, and the sides U_amp leaves."""
    out = {}
    for rs in ("1000", "10000", "100000"):
        o = out[rs] = {}
        for k, e in amp.items():
            if "skip" in e or rs not in e or "c0-Uamp" not in e[rs]:
                continue
            p, side = k.split(":")
            C = cat[p]["C_x"][side]
            massive = max(synth[k]["masses"]) > 0
            cls = "none" if C <= 0 else "massive" if massive else "gluon" if C > 2 else "quark"
            c = o.setdefault(cls, {"n": 0, "settled": 0, "holds": 0, "a": [], "amp_left": [], "amp_unsettled": []})
            c["n"] += 1
            r, ra = e[rs].get("c0-Udl"), e[rs]["c0-Uamp"]
            if r and cls in ("gluon", "quark") and r["d"] < SETTLE:
                c["settled"] += 1
                c["a"].append(r["a_inf"])
                c["holds"] += abs(r["a_inf"] - C) <= 3 * r["d"]
            if abs(ra["a_inf"]) > 3 * ra["d"]:
                c["amp_left"].append([k, round(ra["a_inf"], 3), round(ra["d"], 3)])
            elif ra["d"] >= SETTLE:
                c["amp_unsettled"].append([k, round(ra["a_inf"], 3), round(ra["d"], 3)])
        for c in o.values():
            a = c.pop("a")
            if a:
                c["a_min"], c["a_max"] = round(min(a), 3), round(max(a), 3)
            c["n_amp_left"], c["n_amp_unsettled"] = len(c["amp_left"]), len(c["amp_unsettled"])
    # massive exchange sides at 100 TeV, per decade k (window |t|/s in [1e-(k+1), 1e-(k-1)]): k = 3..4 lies inside the
    # pools' |t|/s < 0.01 window with |t| >= 1e5 GeV^2 >= 12 M_V^2 (k = 2 reaches |t|/s = 0.1, power corrections in
    # |t|/s: repo-review FIX at 338bebe63 and at ab25eb289), k = 9 is |t| <= 100 GeV^2 < M_V^2; the top-exchange side
    # (b b~ -> W+W- u, the listed gap) apart
    rng = lambda xs: [round(min(xs), 2), round(max(xs), 2)]
    m = {}
    for k, e in amp.items():
        p, side = k.split(":")
        if "skip" in e or cat[p]["C_x"][side] <= 0 or max(synth[k]["masses"]) == 0 or k == "v4_bbx_wpwm_nlo:u":
            continue
        for tag in ("c0-Udl", "c0-Uamp"):
            dk = e["100000"]["decades_" + tag]
            m.setdefault(tag + ".above", []).extend(dk[str(j)][0] for j in range(3, 5))
            m.setdefault(tag + ".k9", []).append(dk["9"][0])
    out["massive_100TeV"] = {"n": len(m["c0-Udl.k9"]), **{t: rng(x) for t, x in m.items()}}
    return out


def amp_plot():
    """step 27: the forward L^2 coefficient left by U as trained (forward=True) against U_amp (forward="amplitude"), per
    side where the two differ. Panels: placed points at sqrt s = 1 TeV and 100 TeV (a_inf, d; data/forward_amp_read.json),
    and the pools' own |t_side|/s < 0.01 window (forward_cat amp_test, sides with a verdict; sigma as there), where on
    the massive quark-exchange sides the published remainder's own coefficient on the same events (a4_pools.json,
    test (ii')) is drawn beside. Classes as placed_facts."""
    import subprocess
    sys.path.insert(0, ROOT)
    from analysis.loop_r.forward_cat import amp_test
    amp = json.load(open(os.path.join(HERE, "data", "forward_amp_read.json")))
    cat = json.load(open(os.path.join(HERE, "data", "forward_cat.json")))
    syn = json.load(open(OUT_ALL))
    dks = json.load(open(os.path.join(HERE, "data", "a4_pools.json")))
    # drawn in this order (the few massless-final quark sides last, above the rest)
    CL = {"none": ("no exchange", "grey", "^"), "massive": ("quark exchange, massive final", "red", "D"),
          "top": (r"top-quark exchange, forward term as in $U$", "black", "v"),
          "gluon": ("gluon exchange", "blue", "o"), "quark": ("quark exchange, massless final", "green", "s")}

    def cls(k):
        p, side = k.split(":")
        C = cat[p]["C_x"][side]
        if k == "v4_bbx_wpwm_nlo:u":
            return "top"
        return "none" if C <= 0 else "massive" if max(syn[k]["masses"]) > 0 else "gluon" if C > 2 else "quark"
    arms = {c: {"label": lab, "color": col, "marker": m, "line": "", "key": True} for c, (lab, col, m) in CL.items()}
    for c, (lab, col, m) in CL.items():
        arms[c + "_open"] = {"label": None, "color": col, "marker": m, "line": "", "open": True}
    arms["diag"] = {"label": None, "color": "black", "marker": None, "line": ":"}
    arms["zero"] = {"label": None, "color": "black", "marker": None, "line": "--"}
    recs = []
    for i, rs in enumerate(("1000", "100000")):
        for k, e in amp.items():
            r = e.get(rs, {})
            if "skip" in e or "c0-Uamp" not in r or "c0-Urun" not in r:
                continue
            a, b = r["c0-Urun"], r["c0-Uamp"]
            if abs(a["a_inf"] - b["a_inf"]) < 1e-3 and cls(k) != "top":   # U_amp = U_run there; the top side drawn anyway (its legend entry)
                continue
            c = cls(k) + ("_open" if b["d"] >= SETTLE and cls(k) != "top" else "")   # open: fit not settled
            recs.append({"panel": i, "arm": c, "x": a["a_inf"], "xerr": a["d"], "y": b["a_inf"], "yerr": b["d"]})
    T = amp_test(cat)["pools"]
    later = []
    for p, e in T.items():
        for side in "tu":
            f = e[side]
            if f["verdict"] in ("pass", "fail", "no verdict") or (cls(f"{p}:{side}") == "top" and "a_r" in f and f["a_r"] is not None):
                k = f"{p}:{side}"
                recs.append({"panel": 2, "arm": cls(k), "x": f["a_r"], "xerr": f["sig_r"], "y": f["a_ramp"],
                             "yerr": f["sig_ramp"], "side": k})
                if k in dks:   # test (ii'): U_amp's coefficient against the published remainder's, same events
                    later.append({"panel": 3, "arm": "massive", "x": dks[k]["a_dks"][0], "xerr": dks[k]["a_dks"][1],
                                  "y": dks[k]["a_amp"][0], "yerr": dks[k]["a_amp"][1]})
    recs += later
    for i in range(3):
        recs += [{"panel": i, "arm": "zero", "x": x, "y": 0.0} for x in (-5.0, 3.5)]
    recs += [{"panel": 3, "arm": "diag", "x": x, "y": x} for x in (-0.2, 0.35)]
    recs += [{"panel": i, "arm": "diag", "x": x, "y": x} for i in range(3) for x in (-2.5, 1.0)]
    spec = {"kind": "panels", "out": "analysis/loop_r/figs/forward_amp", "records": recs, "arms": arms, "ncols": 2,
            "legend_spare": True, "sharey": False,
            "panels": [{"label": r"placed, $\sqrt{\hat s}=1\,$TeV"}, {"label": r"placed, $\sqrt{\hat s}=100\,$TeV", "ylim": [-1.65, None]},
                       {"label": r"pools, $|t_{\rm side}|/\hat s<0.01$"},
                       {"label": r"pools, massive final", "xlabel": r"$L^2$ coefficient, published remainder",
                        "ylabel": r"$L^2$ coefficient of $V/B-U_{\rm amp}$"}],
            "xlabel": r"$L^2$ coefficient of $V/B-U$, $U$ as trained",
            "ylabel": r"$L^2$ coefficient of $V/B-U_{\rm amp}$", "panel_loc": "upper left"}
    f = os.path.join(HERE, "data", "curve_specs", "forward_amp.json")
    os.makedirs(os.path.dirname(f), exist_ok=True)
    json.dump(spec, open(f, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


def _proc_tex(p):
    """a pool name as its process, e.g. v4_bbx_zz_nlo -> $b\\bar b\\to ZZ$"""
    P = {"b": "b", "bx": r"\bar b", "d": "d", "dx": r"\bar d", "u": "u", "ux": r"\bar u", "s": "s", "c": "c",
         "cx": r"\bar c", "g": "g", "a": r"\gamma", "z": "Z", "wp": "W^+", "wm": "W^-"}
    name = p.replace("_nlo", "").replace("uubar_ZZ", "v4_uux_zz").replace("uubar_ddbar", "v4_uux_ddx")
    via = " via gluon" if "qcdborn" in name else ""
    a, b = name.replace("_qcdborn", "").split("_")[1:3]

    def toks(x):
        out = []
        while x:
            for t in sorted(P, key=len, reverse=True):
                if x.startswith(t):
                    out.append(P[t])
                    x = x[len(t):]
                    break
            else:
                raise ValueError(p)
        return " ".join(out)
    return f"${toks(a)} \\to {toks(b)}${via}"


def amp_rows(rs="100000"):
    """his 12-05 "Why exactly wouldn't there be another one?", one comparison: on every 2 -> 2 one-loop side where the
    published forward limits change U, the ln^2 coefficient left in V/B - U with U as trained against U with those
    limits (U_amp), placed points at sqrt s = 100 TeV (a_inf +- d, data/forward_amp_read.json); rows grouped by what the
    Born exchanges; a side identical to the other side of its process is drawn once"""
    import subprocess
    amp = json.load(open(os.path.join(HERE, "data", "forward_amp_read.json")))
    cat = json.load(open(os.path.join(HERE, "data", "forward_cat.json")))
    syn = json.load(open(OUT_ALL))
    G = [("gluon", "a gluon exchanged in that channel"), ("quark", "a light quark exchanged, massless final state"),
         ("massive", r"a light quark exchanged, $W$, $Z$ or $\gamma$ final"), ("top", "a top quark exchanged"),
         ("flavour", "a quark pair exchanged (flavour exchange)"),
         ("mixed", "four quarks, QCD and electroweak Borns mixed"),
         ("none", "nothing exchanged in that channel")]

    def cls(k):
        """side_class on massless sides (flavour, mixed and W sides apart); massive finals by C_x"""
        if ROOT not in sys.path:   # loop_factor, which side_class reads
            sys.path.insert(0, ROOT)
        p, side = k.split(":")
        if k == "v4_bbx_wpwm_nlo:u":
            return "top"
        if max(syn[k]["masses"]) > 0:
            return "massive" if cat[p]["C_x"][side] > 0 else "none"
        c = side_class(p, syn[k]["pdg"], side, cc=syn[k]["1000"].get("cc"), legs=syn[k]["1000"].get("cc_legs"))
        return {"w": "none"}.get(c, c)
    rows = {}
    for k, e in amp.items():
        r = e.get(rs, {})
        if "skip" in e or "c0-Uamp" not in r:
            continue
        a, b = r["c0-Urun"], r["c0-Uamp"]
        if abs(a["a_inf"] - b["a_inf"]) < 1e-3 and cls(k) != "top":
            continue
        rows[k] = (cls(k), a, b)
    recs, heads = [], []
    for g, title in G:
        ks = sorted((k for k in rows if rows[k][0] == g), key=lambda k: -abs(rows[k][1]["a_inf"]))
        first = True
        done = set()
        for k in ks:
            p, side = k.split(":")
            o = f"{p}:{'u' if side == 't' else 't'}"
            same = (o in rows and rows[o][0] == g and abs(rows[o][1]["a_inf"] - rows[k][1]["a_inf"]) < 1e-3
                    and abs(rows[o][2]["a_inf"] - rows[k][2]["a_inf"]) < 1e-3)
            if p in done and same:
                continue
            done.add(p)
            lab = _proc_tex(p) + (r", $|t|$ or $|u|\to0$" if same else (r", $|t|\to0$" if side == "t" else r", $|u|\to0$"))
            if first:
                heads.append([k, title])
                first = False
            for arm, x in (("run", rows[k][1]), ("amp", rows[k][2])):
                recs.append({"arm": arm, "row": k, "label": lab, "x": x["a_inf"], "xerr": [x["d"], x["d"]]})
    arms = {"run": {"label": r"$U$ as trained", "color": "vermillion", "marker": "o", "line": ""},
            "amp": {"label": r"$U$ + published" "\n" r"forward limits", "color": "blue",
                    "marker": "s", "line": ""}}
    left = [(k, rows[k][0], round(rows[k][2]["a_inf"], 4), round(rows[k][2]["d"], 4)) for k in rows
            if abs(rows[k][2]["a_inf"]) > 3 * rows[k][2]["d"]]
    json.dump({"rs": rs, "drawn": len(rows), "unchanged": sum(1 for k, e in amp.items() if k not in rows),
               "left_resolved": left,
               "max_unchanged_a": max(abs(e[rs]["c0-Urun"]["a_inf"]) for k, e in amp.items() if k not in rows)},
              open(os.path.join(HERE, "data", "forward_amp_rows_facts.json"), "w"), indent=1)
    n = len({d["row"] for d in recs}) + len(heads)
    spec = {"kind": "ranked", "out": "analysis/loop_r/figs/forward_amp_rows", "records": recs, "arms": arms,
            "order": "given", "headings": heads, "legend": "lower left", "vlines": [0.0],
            "xlabel": r"coefficient of $\ln^2(\hat s/|t|)$ left as $|t|\to0$ (or $|u|$)", "h_mult": n / 8.0}
    f = os.path.join(HERE, "data", "curve_specs", "forward_amp_rows.json")
    json.dump(spec, open(f, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


def amp_facts():
    """the numbers of figs/forward_amp: per sqrt s the sides where U_amp differs from U as trained, their |a_inf| range
    under each (settled ones: d < SETTLE), the unchanged top side; the pools' test (ii) verdict counts and its numbers on
    the sides it fails; test (ii') under rev 10 (data/a4_pools_judged.json): Z sides passing, largest |a(R)| on Z and W
    sides, largest |b(R)| on W sides"""
    sys.path.insert(0, ROOT)
    from analysis.loop_r.forward_cat import amp_test
    amp = json.load(open(os.path.join(HERE, "data", "forward_amp_read.json")))
    cat = json.load(open(os.path.join(HERE, "data", "forward_cat.json")))
    dks = json.load(open(os.path.join(HERE, "data", "a4_pools_judged.json")))
    out = {}
    for rs in ("1000", "100000"):
        ch = [(r["c0-Urun"], r["c0-Uamp"]) for e in amp.values() if "skip" not in e for r in [e.get(rs, {})]
              if "c0-Uamp" in r and "c0-Urun" in r and abs(r["c0-Urun"]["a_inf"] - r["c0-Uamp"]["a_inf"]) >= 1e-3]
        st = [b for a, b in ch if b["d"] < SETTLE]
        out[rs] = {"n_changed": len(ch), "run_abs_max": max(abs(a["a_inf"]) for a, b in ch),
                   "n_settled": len(st), "amp_settled_abs_max": max(abs(b["a_inf"]) for b in st),
                   "amp_abs_max": max(abs(b["a_inf"]) for a, b in ch)}
    out["top_100TeV"] = amp["v4_bbx_wpwm_nlo:u"]["100000"]["c0-Uamp"]
    at = amp_test(cat)
    out["pools"] = {v.replace(" ", "_"): len(x) for v, x in at["by_verdict"].items()}
    # test (ii)'s own numbers on the sides it fails (a_run, a_amp, their sigma), beside (ii')'s below
    out["fails"] = {s: {k: at["pools"][s.split(":")[0]][s.split(":")[1]][k] for k in ("a_r", "sig_r", "a_ramp", "sig_ramp")}
                    for s in at["by_verdict"].get("fail", [])}
    f = out["fails"].values()
    out["fails_range"] = {"a_r_min": min(x["a_r"] for x in f), "a_r_max": max(x["a_r"] for x in f),
                          "a_ramp_min": min(x["a_ramp"] for x in f), "a_ramp_max": max(x["a_ramp"] for x in f),
                          "sig_ramp_max": max(x["sig_ramp"] for x in f),
                          "sig_r_min": min(x["sig_r"] for x in f), "sig_r_max": max(x["sig_r"] for x in f),
                          "a_r_pull_max": max(abs(x["a_r"]) / x["sig_r"] for x in f)}
    # test (ii') (a4_dks.py judge): Z sides under design rev 10, W sides (their own DKS amplitude) under rev 11
    S = dks["sides"]
    W = [o for o in S.values() if o["reference"].startswith("W")]
    Z = [o for o in S.values() if not o["reference"].startswith("W")]
    out["dks"] = {"n": len(S), "z_n": dks["z_n"], "z_pass": dks["z_pass"], "z_abs_a_R_max": dks["z_abs_a_R_max"],
                  "z_b_R_pull_max": max(abs(o["b_R"]) / o["sig_b_R"] for o in Z),
                  "w_n": len(W), "w_abs_a_R_max": dks["w_abs_a_R_max"],
                  "w_abs_b_R_max": max(abs(o["b_R"]) for o in W), "w_sig_b_R_at_max": max(W, key=lambda o: abs(o["b_R"]))["sig_b_R"],
                  "a_amp_min": min(o["a_amp"] for o in S.values()), "a_amp_max": max(o["a_amp"] for o in S.values()),
                  "t_over_M2_max": max(o["t_over_M2_median"] for o in S.values())}
    # single logs U_amp leaves (it carries -3 C_F L on q q~ -> V V' only): the L coefficient b of c0 - U_amp in the
    # last decade at 100 TeV on every massless side (no cut), with the a_inf and d of that side; per class (as
    # placed_facts; the four-quark sides with a mixed-order Born apart) the range of b over the sides whose a_inf
    # settles (d < SETTLE) and the sides that do not
    syn = json.load(open(OUT_ALL))
    out["single_100TeV"], by = {}, {}
    for k, e in amp.items():
        if "skip" in e or max(syn[k]["masses"]) > 0:
            continue
        dk = e["100000"]["decades_c0-Uamp"]
        a, da, b, db = dk[max(dk, key=int)]
        q = e["100000"]["c0-Uamp"]
        p, side = k.split(":")
        c = side_class(p, syn[k]["pdg"], side, sub=True, cc=syn[k]["1000"].get("cc"), legs=syn[k]["1000"].get("cc_legs"))
        c = {"mixed": "mixed_order", "w": "none", "flavour": "none"}.get(c, c)   # this paragraph's classes
        out["single_100TeV"][k] = {"cls": c, "b": round(b, 2), "db": round(db, 2), "a_inf": round(q["a_inf"], 3),
                                   "d": round(q["d"], 3)}
        o = by.setdefault(c, {"settled": [], "unsettled": []})
        o["settled" if q["d"] < SETTLE else "unsettled"].append(b)
    out["single_by_class"] = {c: {"n": len(o["settled"]) + len(o["unsettled"]), "n_settled": len(o["settled"]),
                                  **({"b_min": round(min(o["settled"]), 2), "b_max": round(max(o["settled"]), 2)}
                                     if o["settled"] else {}),
                                  **({"unsettled_b_min": round(min(o["unsettled"]), 2),
                                      "unsettled_b_max": round(max(o["unsettled"]), 2)} if o["unsettled"] else {})}
                              for c, o in by.items()}
    # fig:loopr_forward_amp lower left, the plotted pool sides other than the massive and top ones: those off a = 0 by more
    # than OFF0 lie within pull_max errors of it (read from the drawn spec, curve_specs/forward_amp.json)
    OFF0 = 0.05
    sp = json.load(open(os.path.join(HERE, "data", "curve_specs", "forward_amp.json")))
    oth = [r for r in sp["records"] if r["panel"] == 2 and r["arm"].split("_")[0] in ("none", "gluon", "quark")]
    out["pools_other"] = {"off0": OFF0, "n": len(oth), "pull_max": round(max(abs(r["y"]) / r["yerr"] for r in oth if abs(r["y"]) > OFF0), 1)}
    mo = [r for r in sp["records"] if r["panel"] == 2 and r["arm"].startswith("massive") and r["side"] not in out["fails"]]
    out["pools_massive_other"] = {"n": len(mo), "pull_max": round(max(abs(r["y"]) / r["yerr"] for r in mo), 1)}
    print(json.dumps(out))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "amp_facts":
        amp_facts()
        sys.exit(0)
    if cmd == "amp_rows":   # his 12-05 question: figs/forward_amp_rows (one comparison, one row per side)
        amp_rows()
        sys.exit(0)
    if cmd == "amp_plot":   # step 27: figs/forward_amp (U as trained against U_amp, placed points and pools)
        amp_plot()
        sys.exit(0)
    if cmd == "placed_facts":   # step 27 (a): the forward verdicts on placed points (par:loopr_forward_cx)
        print(json.dumps(placed_facts(json.load(open(os.path.join(HERE, "data", "forward_amp_read.json"))),
                                      json.load(open(os.path.join(HERE, "data", "forward_cat.json"))),
                                      json.load(open(OUT_ALL)))))
        sys.exit(0)
    if cmd == "collect":
        sys.path.insert(0, ROOT)
        from analysis.common.readers import site_python
        d = site_python(SITE, ["v1"], "FWDSYNTH", job=True, timeout=600, job_timeout=21600)
        json.dump(d, open(OUT, "w"), indent=1)
        print(json.dumps(summary(d)))
    elif cmd == "collect_all":   # v2: every side (sides_all), the same read per side
        sys.path.insert(0, ROOT)
        from analysis.common.readers import site_python
        d = site_python(SITE, ["v2"], "FWDSYNTH", job=True, timeout=600, job_timeout=21600)
        json.dump(d, open(OUT_ALL, "w"), indent=1)
        print(json.dumps(summary(d)["controls"]))
    elif cmd == "plot":
        S = summary(json.load(open(OUT)))
        for rs in ("1000", "10000", "100000"):   # one figure per sqrt s, the same layout
            plot(S, rs, f"_{int(rs) // 1000}TeV")
    elif cmd == "amp_read":   # step 27 test (i) and A4: data/forward_amp_read.json from data/forward_synth_all.json
        r = amp_read(json.load(open(OUT_ALL)))
        json.dump(r, open(os.path.join(HERE, "data", "forward_amp_read.json"), "w"), indent=1)
        print(json.dumps({k: {rs: row.get("c0-Uamp") for rs, row in o.items() if isinstance(row, dict)}
                          for k, o in r.items()}))
    elif cmd == "summary":
        print(json.dumps(summary(json.load(open(OUT)))))
    elif cmd == "selftest":
        # placed kinematics: |(p0 - p_X)^2|/s = v on each side, momentum conserved, masses on shell
        for side, (m2, m3) in (("t", (0, 0)), ("u", (91.19, 0)), ("t", (80.4, 80.4))):
            p, v = events(1e4, side, m2, m3)
            X = 2 if side == "t" else 3
            q = p[:, 0] - p[:, X]
            assert np.allclose(-(q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(1)) / 1e8, v, rtol=1e-6)
            assert np.allclose(p[:, 0] + p[:, 1], p[:, 2] + p[:, 3])
            assert np.allclose(p[:, 2, 0] ** 2 - (p[:, 2, 1:] ** 2).sum(1), m2 ** 2, atol=1e-3)
        L = np.log(1 / V)
        q = a_inf(V, 0.4 * L ** 2 - 2 * L + 1)
        assert abs(q[0] - 0.4) < 1e-9 and q[1] < 1e-8, q
        # the outcome rule, one case each, and iii when a control fails
        A = lambda a, d=0.01: {"a_inf": a, "d": d}
        assert outcome(A(0.02), A(-0.7)) == "ii" and outcome(A(0.46), A(-0.67)) == "iv" and outcome(A(0.5), A(0.2)) == "i"
        assert outcome(A(0.5), A(0.001)) == "i"
        Lv = np.log(1 / V)
        side = lambda c0a, ua: {"1000": {"v": V.tolist(), "n_bad": 0, "c0": (c0a * Lv ** 2 + Lv).tolist(),
                                         **{k: (ua * Lv ** 2).tolist() for k in ("Urun", "Uch", "Uch_nosoft", "Urun.dl")}}}
        dd = {"x:u": side(-0.21, -0.67), "v4_bbx_bbx_nlo:t": side(3.0, 0.0), "v4_bg_bg_nlo:t": side(3.0, 0.0),
              "v4_bbx_aa_nlo:t": side(1.0, 0.0)}
        dd["v4_bbx_aa_nlo:t"]["1000"]["closed"] = (np.array(dd["v4_bbx_aa_nlo:t"]["1000"]["c0"]) + 0.3).tolist()
        sm = summary(dd)
        assert sm["controls_pass"] and sm["sides"]["x:u"]["1000"]["outcome_Urun"] == "iv", sm["controls"]
        dd["v4_bg_bg_nlo:t"] = side(2.0, 0.0)
        assert summary(dd)["sides"]["x:u"]["1000"]["outcome_Urun"] == "iii"
        print("SELFTEST DONE")
    else:
        sys.exit(__doc__)
