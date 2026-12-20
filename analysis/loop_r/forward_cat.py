"""What the V/B - U target still holds in the high-energy forward limit, on every 2 -> 2 one-loop pool of catalog_v4 (training and held-out) and
the two hand-written pools of the forward read (plan loop_r step 19; docs/results.tex par:loopr_forward). Truth only.

Per pool: c0 = V/B (the stored target over its Born sidecar, the train, val and test rows found; the roles read
are recorded), U = the offset the V/B - U runs
subtract (loop_factor.loop_factor with forward on, soft_x0 0.7, the pool's colour-correlated Borns where it has them:
experiment._one_loop_target's call), r = c0 - U. Each side apart (t side |t| < |u|, u side |u| <= |t|,
t = (p1-p3)^2, u = (p1-p4)^2), y = a L^2 + b L + c fitted by least squares where |t|/s < 0.2 (L = ln(s/|t|) > ln 5),
over all sqrt s and over sqrt s > 500 GeV, 200-resample bootstrap (limits._fit). Noise of a coefficient:
sigma = hypot(bootstrap std, all-window value - high-window value), as the step 4 design.
Outcome (stated before the read): r keeps a forward double log on a side when |a_r| > 3 sigma_a; no verdict when
3 sigma_a >= 7/12 (half the smallest forward coefficient read, d d~'s 7/6). On b b~ -> gamma gamma (massless, pure quark
exchange) the single log -3 C_F L in U is confirmed when |b_r| <= 3 sigma_b on both sides.
    python3 analysis/loop_r/forward_cat.py collect   # a CPU job on CC (site_python) -> data/forward_cat.json
    python3 analysis/loop_r/forward_cat.py summary   # per pool and side: a, b of c0 and r, sigma, verdict (JSON)
    python3 analysis/loop_r/forward_cat.py closed_form   # v3: step 21, the L^2 of c0 - U_dl against C_x per side
    python3 analysis/loop_r/forward_cat.py facts  # the counts and ranges the write-up quotes (one JSON line)
    python3 analysis/loop_r/forward_cat.py plot   # figs/forward_cx.{png,pdf}: a(w) per side against C_x, by class
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "data", "forward_cat.json")
BAR = 7.0 / 12.0
READ_VERSION = 4   # 4 (step 27 test (ii), design rev 7): r under forward="amplitude" (ramp) beside them; 1: the training share only (ad88a495a); 2: every 2 -> 2 one-loop virtual, roles recorded;
# 3 (plan loop_r steps 21-23): nested windows, the power-corrected fit, r under forward="channel" beside today's
WINDOWS = (0.2, 0.05, 0.01)   # |t_side|/s below which a side is fitted (step 21's design)
LOOPS = "recipes/catalog_v4_loops.yaml"
HAND = {"uubar_ZZ_nlo": (192, 1000), "uubar_ddbar_qcdborn_nlo": (25, 1000)}   # limits.POOLS' windows


def pools():
    """(name, (lo, hi)): every one-loop virtual of catalog_v4 with two finals (recipes/catalog_v4_loops.yaml: n_loops 1,
    nfinal 2, kind virt; training and held-out roles alike), its window from the first generated catalog_v4 recipe that
    lists it (None: no recipe, the pool is looked up in any window), and the hand-written pair"""
    import glob
    import yaml
    cat = yaml.safe_load(open(os.path.join(ROOT, LOOPS)))["processes"]
    names = sorted(k for k, e in cat.items() if e.get("n_loops") == 1 and e.get("nfinal") == 2 and e.get("kind") == "virt"
                   and "_loop" not in k)   # loop-induced: no Born, no U (experiment._one_loop_target)
    win = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "recipes", "catalog_v4*.yaml"))):
        d = yaml.safe_load(open(f))
        for e in (d.get("processes") if isinstance(d, dict) else None) or []:
            if isinstance(e, dict) and "sqrts" in e:
                win.setdefault(e["name"], tuple(e["sqrts"]))
    return [(n, win.get(n)) for n in names] + list(HAND.items())


def read_one(name, win):
    sys.path.insert(0, ROOT)
    import datagen
    from analysis.common.readers import find_pool
    from analysis.loop_r.limits import _dot, _fit, FWD_Y
    from experiment import AmplitudeExperiment as E
    from loop_factor import loop_factor
    c0s, Us, Uchs, Udls, Uamps, ps, roles = [], [], [], [], [], [], []
    for role, d in (("train", datagen.train_cache_dir()), ("val", datagen.frozen_dir()), ("test", datagen.frozen_dir())):
        f = find_pool(name, win, role=role, data_dir=d, any_window=True)
        if f is None:
            continue
        roles.append(role)
        a = np.load(f, mmap_mode="r")
        n = (a.shape[1] - 1) // 5
        if n != 4:
            return {"skip": f"{n} legs"}
        a = np.asarray(a, dtype=np.float64)
        r = json.load(open(f + ".recipe.json")) if os.path.exists(f + ".recipe.json") else {}
        b = E._born_of_pool(f, len(a)).reshape(-1)
        legs, cc = E._cc_born_of_pool(f, len(a))
        p = a[:, :16].reshape(-1, 4, 4)
        pdg = [int(v) for v in a[0, 16:20]]
        def U_of(fwd):
            parts = {}
            loop_factor(p, np.broadcast_to(np.asarray(pdg), (len(a), 4)), soft_x0=0.7, forward=fwd, cc=cc, cc_legs=legs,
                        parts=parts)
            return parts, (sum(np.broadcast_to(np.asarray(v, np.float64), (len(a),)) for v in parts.values())
                           if parts else np.zeros(len(a)))
        parts, U = U_of(True)
        _, Uch = U_of("channel")
        _, Uamp = U_of("amplitude")
        Udl = np.broadcast_to(np.asarray(parts.get("dl", 0.0), np.float64), (len(a),))
        c0s.append(a[:, -1] / b); Us.append(U); Uchs.append(Uch); Udls.append(Udl); Uamps.append(Uamp); ps.append(p)
        mshift = r.get("mass_shift")
    if not c0s:
        return {"skip": "no pool"}
    c0, U, Uch, p = np.concatenate(c0s), np.concatenate(Us), np.concatenate(Uchs), np.concatenate(ps)
    Udl, Uamp = np.concatenate(Udls), np.concatenate(Uamps)
    P = p[:, 0] + p[:, 1]
    s = _dot(P, P)
    rs = np.sqrt(s)
    t = np.abs(_dot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2]))
    u = np.abs(_dot(p[:, 0] - p[:, 3], p[:, 0] - p[:, 3]))
    out = {"pdg": pdg, "n": int(len(c0)), "roles": roles, "mass_shift": mshift, "U_terms": sorted(parts),
           "U_const": bool(np.ptp(U) < 1e-9 * max(1.0, np.abs(U).max())), "sqrts": [float(rs.min()), float(rs.max())],
           # test (iii) on the pool's rows: |U_amp - U_run| and the spread of V/B under each U
           "dU_amp_run": [float(np.median(np.abs(Uamp - U))), float(np.abs(Uamp - U).max())],
           "iqr": {k: float(np.subtract(*np.percentile(y, [75, 25]))) for k, y in
                   (("c0", c0), ("r", c0 - U), ("ramp", c0 - Uamp))}}
    from loop_factor import exchange_casimir
    out["C_x"] = {"t": float(exchange_casimir(pdg, 2)), "u": float(exchange_casimir(pdg, 3))}
    for side, v, m0 in (("t", t, t < u), ("u", u, u <= t)):
        L = np.log(s / v)
        o = out[side] = {}
        ys = (("c0", c0), ("r", c0 - U), ("rch", c0 - Uch), ("rdl", c0 - Udl), ("ramp", c0 - Uamp))
        for tag, m in (("all", m0 & (L > np.log(1 / FWD_Y))), ("hi", m0 & (L > np.log(1 / FWD_Y)) & (rs > 500))):
            o["n_" + tag] = int(m.sum())
            if m.sum() > 50:
                for k, y in ys:
                    o[f"{k}_{tag}"], o[f"{k}_{tag}_err"] = _fit(L[m], y[m])
        # step 21: nested windows (each over all sqrt s and over sqrt s > 500) and, on the widest, the fit with
        # O(|t|/s) power corrections on every coefficient: y = (a + a'x) L^2 + (b + b'x) L + c + c'x, x = |t_side|/s
        for w in WINDOWS:
            for tag, m in (("", m0 & (v / s < w)), ("_hi", m0 & (v / s < w) & (rs > 500))):
                o[f"n_w{w}{tag}"] = int(m.sum())
                if m.sum() > 50:
                    for k, y in ys:
                        o[f"{k}_w{w}{tag}"], o[f"{k}_w{w}{tag}_err"] = _fit(L[m], y[m])
        m = m0 & (v / s < FWD_Y)
        if m.sum() > 50:
            x = (v / s)[m]
            X = np.stack([L[m] ** 2, x * L[m] ** 2, L[m], x * L[m], np.ones(m.sum()), x], 1)
            rng = np.random.default_rng(0)
            for k, y in ys:
                c = np.linalg.lstsq(X, y[m], rcond=None)[0]
                bs = [np.linalg.lstsq(X[i], y[m][i], rcond=None)[0] for i in (rng.integers(0, len(x), len(x)) for _ in range(200))]
                o[f"{k}_pc"], o[f"{k}_pc_err"] = [float(q) for q in c], [float(q) for q in np.std(bs, 0)]
    return out


# step 27 test (ii') (design rev 8): the massive q q~ -> V V' quark-exchange sides, whose window |t|/s < 0.01 at the
# pools' energies lies at |t| ~ M^2 (the transition): their rows there (sqrt s, |t_side|, c0 - U_amp) for a comparison
# with the paper's remainder at the same kinematics (dks/a4_dks.py pools)
KIN_SIDES = ["uubar_ZZ_nlo:t", "uubar_ZZ_nlo:u", "v4_bbx_zz_nlo:t", "v4_bbx_zz_nlo:u", "v4_udx_wpz_nlo:t",
             "v4_udx_wpz_nlo:u", "v4_uux_wpwm_nlo:t", "v4_ddx_wpwm_nlo:u"]


def kin_one(name, win, sides, w=0.01):
    sys.path.insert(0, ROOT)
    import datagen
    from analysis.common.readers import find_pool
    from analysis.loop_r.limits import _dot
    from experiment import AmplitudeExperiment as E
    from loop_factor import loop_factor
    out = {s: {"sqrts": [], "t": [], "ramp": []} for s in sides}
    for role, d in (("train", datagen.train_cache_dir()), ("val", datagen.frozen_dir()), ("test", datagen.frozen_dir())):
        f = find_pool(name, win, role=role, data_dir=d, any_window=True)
        if f is None:
            continue
        a = np.asarray(np.load(f, mmap_mode="r"), dtype=np.float64)
        b = E._born_of_pool(f, len(a)).reshape(-1)
        legs, cc = E._cc_born_of_pool(f, len(a))
        p = a[:, :16].reshape(-1, 4, 4)
        pdg = [int(v) for v in a[0, 16:20]]
        parts = {}
        loop_factor(p, np.broadcast_to(np.asarray(pdg), (len(a), 4)), soft_x0=0.7, forward="amplitude", cc=cc,
                    cc_legs=legs, parts=parts)
        U = sum(np.broadcast_to(np.asarray(v, np.float64), (len(a),)) for v in parts.values())
        ss = _dot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1])
        t = np.abs(_dot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2]))
        u = np.abs(_dot(p[:, 0] - p[:, 3], p[:, 0] - p[:, 3]))
        for sd, v, m0 in (("t", t, t < u), ("u", u, u <= t)):
            if sd in out:
                m = m0 & (v / ss < w)
                out[sd]["sqrts"] += np.sqrt(ss[m]).tolist()
                out[sd]["t"] += v[m].tolist()
                out[sd]["ramp"] += (a[m, -1] / b[m] - U[m]).tolist()
    return out


KIN_SITE = r'''
import json
from analysis.loop_r.forward_cat import KIN_SIDES, kin_one, pools
win = dict(pools())
out = {}
for n in sorted({k.split(":")[0] for k in KIN_SIDES}):
    for sd, v in kin_one(n, win[n], [k.split(":")[1] for k in KIN_SIDES if k.startswith(n + ":")]).items():
        out[f"{n}:{sd}"] = v
print("FWDKIN " + json.dumps(out))
'''


SITE = r'''
import json, sys, traceback
from analysis.loop_r.forward_cat import pools, read_one
out = {}
for name, win in pools():
    try:
        out[name] = read_one(name, win)
    except Exception:   # one pool's failure never ends the read of the others; its traceback is the record
        out[name] = {"error": traceback.format_exc()[-1500:]}
print("FWDCAT " + json.dumps(out))
'''


def summary(d):
    """per pool and side: a and b of c0 and of r = c0 - U (all window), sigma = hypot(boot, all - hi), the verdict"""
    out = {}
    for k, v in d.items():
        if "t" not in v:
            continue
        e = {"pdg": v["pdg"], "U_terms": v["U_terms"], "roles": v.get("roles"), "n": v["n"]}
        for side in "tu":
            o = v[side]
            if "r_all" not in o or "r_hi" not in o:
                e[side] = {"n": o.get("n_all", 0), "n_hi": o.get("n_hi", 0), "verdict": "too few events"}
                continue
            f = {"n": o["n_all"], "n_hi": o["n_hi"]}
            for y in ("c0", "r") + (("rch",) if "rch_all" in o and "rch_hi" in o else ()):
                for i, c in ((0, "a"), (1, "b")):
                    f[f"{c}_{y}"] = o[f"{y}_all"][i]
                    f[f"{c}_{y}_hi"] = o[f"{y}_hi"][i]
                    f[f"sig_{c}_{y}"] = float(np.hypot(o[f"{y}_all_err"][i], o[f"{y}_all"][i] - o[f"{y}_hi"][i]))
            three = 3 * f["sig_a_r"]
            f["verdict"] = ("no verdict" if three >= BAR else "double log left" if abs(f["a_r"]) > three else "none left")
            if "a_rch" in f:   # v3: the same rule on r under loop_factor forward="channel" (step 22)
                th = 3 * f["sig_a_rch"]
                f["verdict_channel"] = ("no verdict" if th >= BAR else "double log left" if abs(f["a_rch"]) > th
                                        else "none left")
            e[side] = f
        out[k] = e
    left = sorted(f"{k}:{s}" for k, e in out.items() for s in "tu" if e.get(s, {}).get("verdict") == "double log left")
    nov = sorted(f"{k}:{s}" for k, e in out.items() for s in "tu" if e.get(s, {}).get("verdict") == "no verdict")
    none = sorted(f"{k}:{s}" for k, e in out.items() for s in "tu" if e.get(s, {}).get("verdict") == "none left")
    channel = {v: sorted(f"{k}:{s}" for k, e in out.items() for s in "tu" if e.get(s, {}).get("verdict_channel") == v)
               for v in ("double log left", "none left", "no verdict")}
    aa = out.get("v4_bbx_aa_nlo", {})
    single = {s: (abs(aa[s]["b_r"]) <= 3 * aa[s]["sig_b_r"]) for s in "tu" if "b_r" in aa.get(s, {})}
    return {"pools": out, "left": left, "no_verdict": nov, "none_left": none, "n_left": len(left),
            "n_none": len(none), "n_no_verdict": len(nov),
            "channel": channel, "n_channel": {v: len(x) for v, x in channel.items()}, "aa_single_log_confirmed": single,
            "skipped": {k: v.get("skip") or "error" for k, v in d.items() if "t" not in v}}


def amp_test(d, w=0.01):
    """step 27 test (ii) (design rev 3/5/7) on the pools' own events: per side, a = L^2 coefficient at |t_side|/s < w of
    r (U_run, forward=True) and ramp (U_amp, forward="amplitude", A4 built), sigma = hypot(boot, all - hi) of that
    window. Judged only where U_amp != U_run on the side's events and the side has a verdict (3 sigma < 7/12): pass when
    |a_amp| is below |a_run| by more than 2 combined sigma, or within 2 sigma of 0. Plus test (iii)'s per pool
    |U_amp - U_run| (median, largest) and IQR(V/B), IQR(V/B - U_run), IQR(V/B - U_amp) on the read rows."""
    out = {}
    for k, v in d.items():
        if "t" not in v or "dU_amp_run" not in v:
            continue
        e = out[k] = {"dU_amp_run": v["dU_amp_run"], "iqr": v["iqr"]}
        for side in "tu":
            o = v[side]
            if f"ramp_w{w}" not in o or f"ramp_w{w}_hi" not in o:
                e[side] = {"verdict": "too few events", "n": o.get(f"n_w{w}", 0)}
                continue
            f = {"n": o[f"n_w{w}"]}
            for y in ("r", "ramp"):
                f["a_" + y] = o[f"{y}_w{w}"][0]
                f["sig_" + y] = float(np.hypot(o[f"{y}_w{w}_err"][0], o[f"{y}_w{w}"][0] - o[f"{y}_w{w}_hi"][0]))
            # per side (repo-review FIX at 338bebe63: the pool's |U_amp - U_run| counted a side whose own U is unchanged,
            # the top-quark exchange side of b b~ -> W+W-, as changed)
            changed = abs(f["a_ramp"] - f["a_r"]) > 1e-9
            comb = float(np.hypot(f["sig_r"], f["sig_ramp"]))
            if not changed:
                f["verdict"] = "unchanged"
            elif 3 * f["sig_ramp"] >= BAR:
                f["verdict"] = "no verdict"
            else:
                f["verdict"] = ("pass" if (abs(f["a_r"]) - abs(f["a_ramp"]) > 2 * comb or abs(f["a_ramp"]) <= 2 * f["sig_ramp"])
                                else "fail")
            e[side] = f
    cnt = {}
    for k, e in out.items():
        for side in "tu":
            cnt.setdefault(e[side]["verdict"], []).append(f"{k}:{side}")
    return {"pools": out, "by_verdict": {x: sorted(y) for x, y in cnt.items()}}


def closed_form(d):
    """step 21's read (design 2026-12-18, the reviewer's FIX applied): per side with C_x > 0 (a gluon or a quark the Born
    exchanges there), a = the L^2 coefficient of r_dl = c0 - U_dl, predicted C_x; dev(w) = a(w) - C_x. Holds:
    |dev(0.01)| <= |dev(0.2)|/2 + 3 sigma(0.01) (a = C_x against a = the 0.2 window's value, split halfway, or C_x within
    noise), sigma = hypot(bootstrap std, all - hi window) as step 19's; fails otherwise; no verdict when 3 sigma(0.01)
    >= 7/12 (step 19's bar) or a window with 50 events or fewer (the side is listed with its n). Beside: the
    power-corrected fit on the 0.2 window, a_pc against C_x within 3 sigma."""
    out = {}
    for k, v in d.items():
        if "t" not in v or "C_x" not in v:
            continue
        for side in "tu":
            C, o = v["C_x"][side], v[side]
            if C <= 0:
                continue
            # sigma = hypot(bootstrap std, all - hi window), as step 19's; a window without its hi fit has no verdict
            ok = [w for w in WINDOWS if f"rdl_w{w}" in o and f"rdl_w{w}_hi" in o]
            a = {w: o[f"rdl_w{w}"][0] for w in ok}
            sg = {w: float(np.hypot(o[f"rdl_w{w}_err"][0], o[f"rdl_w{w}"][0] - o[f"rdl_w{w}_hi"][0])) for w in ok}
            e = {"C_x": C, "a": a, "sigma": sg, "n": {w: o.get(f"n_w{w}") for w in WINDOWS}}
            if 0.01 in a and 0.2 in a:
                d01, d02 = a[0.01] - C, a[0.2] - C
                e["verdict"] = ("no verdict" if 3 * sg[0.01] >= BAR else
                                "holds" if abs(d01) <= abs(d02) / 2 + 3 * sg[0.01] else "fails")
            else:
                e["verdict"] = "no verdict"
            if "rdl_pc" in o:
                e["a_pc"], e["sig_pc"] = o["rdl_pc"][0], o["rdl_pc_err"][0]
                e["pc_holds"] = bool(abs(e["a_pc"] - C) <= 3 * e["sig_pc"])
            out[f"{k}:{side}"] = e
    return out


def facts(d):
    """per exchange class: verdict counts, a(0.01) range and largest sigma(0.01) per verdict, the power-corrected fit's
    agreement count; per U: the sides keeping a double log under forward=True and under forward='channel'"""
    cf, sm = closed_form(d), summary(d)
    out = {"n_pools": len(d), "n_catalog": sum(1 for k in d if k.startswith("v4_")), "n_sides": sum(1 for e in sm["pools"].values() for s in "tu" if s in e)}
    for cls, sel in (("gluon", lambda e: e["C_x"] > 2), ("quark", lambda e: e["C_x"] < 2)):
        es = [e for e in cf.values() if sel(e)]
        o = out[cls] = {"n": len(es), "pc_holds": sum(bool(e.get("pc_holds")) for e in es)}
        for v in ("holds", "fails", "no verdict"):
            ev = [e for e in es if e["verdict"] == v]
            o[v.replace(" ", "_")] = {"n": len(ev)}
            a = [e["a"][0.01] for e in ev if 0.01 in e["a"]]
            if a:
                o[v.replace(" ", "_")].update(a01_min=min(a), a01_max=max(a), sig01_max=max(e["sigma"][0.01] for e in ev if 0.01 in e["a"]))
            a2 = [e["a"][0.2] for e in ev if 0.2 in e["a"]]
            if a2:
                o[v.replace(" ", "_")].update(a02_min=min(a2), a02_max=max(a2))
        nv = [e for e in es if e["verdict"] == "no verdict"]
        # why a side has no verdict: its 0.01 window too thin for both fits, else 3 sigma(0.01) over the bar
        o["no_verdict"]["n_floor"] = sum(1 for e in nv if 0.01 not in e["a"])
        o["no_verdict"]["n_noise"] = sum(1 for e in nv if 0.01 in e["a"])
    out["hand"] = {k: {"a01": e["a"].get(0.01), "sig01": e["sigma"].get(0.01), "a02": e["a"].get(0.2), "a005": e["a"].get(0.05), "verdict": e["verdict"]}
                   for k, e in cf.items() if k.startswith("uubar_ZZ_nlo")}
    out["n_exchange_sides"] = len(cf)
    left = sm["channel"]["double log left"]
    cx = {f"{k}:{s}": d[k]["C_x"][s] for k in d if "C_x" in d[k] for s in "tu"}
    out["left_channel_by_cx"] = {"gluon": sum(cx.get(k, 0) > 2 for k in left),
                                 "quark": sum(0 < cx.get(k, 0) < 2 for k in left), "none": sum(cx.get(k, 0) == 0 for k in left)}
    out["fails"] = sorted(k for k, e in cf.items() if e["verdict"] == "fails")
    out["left_true"], out["left_channel"] = sm["n_left"], sm["n_channel"]["double log left"]
    for k, e in out["hand"].items():   # the pull (a - C_F)/sigma of the hand Z Z sides at w = 0.01
        if e["a01"] is not None:
            e["pull01"] = (e["a01"] - cf[k]["C_x"]) / e["sig01"]
        # the largest |t_side| the w = 0.01 window holds, over M_Z^2 (91.188 GeV, the pool's final mass): below 1 the
        # mass, not |t|, sets the forward log there
        e["t01max_over_mZ2"] = 0.01 * d[k.split(":")[0]]["sqrts"][1] ** 2 / 91.188 ** 2
    # the no-exchange sides that keep a double log under forward='channel' at w = 0.2, read in the narrower windows by
    # the same rule (summary's: left when |a| > 3 sigma, no verdict when 3 sigma >= 7/12 or <= 50 events), on r_ch
    nx, WK = {}, {0.2: "w02", 0.05: "w005", 0.01: "w001"}   # keys without dots or spaces (verify_claims)
    for k in left:
        p, s = k.split(":")
        if cx.get(k, 0) != 0:
            continue
        o, r = d[p][s], {}
        for w in WINDOWS:
            if f"rch_w{w}" in o and f"rch_w{w}_hi" in o:
                a = o[f"rch_w{w}"][0]
                sg = float(np.hypot(o[f"rch_w{w}_err"][0], a - o[f"rch_w{w}_hi"][0]))
                r[WK[w]] = {"a": a, "sigma": sg, "verdict": "no verdict" if 3 * sg >= BAR else
                             "double log left" if abs(a) > 3 * sg else "none left"}
            else:
                r[WK[w]] = {"verdict": "no verdict"}
        nx[k] = r
    out["none_sides"] = nx
    out["none_at_01"] = {v.replace(" ", "_"): sum(r["w001"]["verdict"] == v for r in nx.values())
                         for v in ("double log left", "none left", "no verdict")}
    # the 9 kept at w = 0.01 split: a power correction (a(w) = a0 + c w fitted, weighted, over the three windows has
    # |a0| <= 3 sigma(a0): the double log is the window's O(|t|/s) term, not an asymptote), a four-quark side (process
    # of quarks only: its t channel carries a quark pair, par:loopr_forward_amp's flavour-exchange term; pure-QCD Born
    # iff _qcdborn), or a q g side (q g -> gamma q: U's soft term with U_dl's +1/6; q g -> q V: U's soft term;
    # par:loopr_forward_synth)
    kept = {k: r for k, r in nx.items() if r["w001"]["verdict"] == "double log left"}
    proc = lambda k: k.split(":")[0].removeprefix("v4_").removesuffix("_nlo").removesuffix("_qcdborn").replace("_", "")
    quarks = lambda k: set(proc(k)) <= set("udscbtx")

    def a0(r):
        ws = np.array([float(w) for w in WINDOWS]); A = np.vstack([np.ones_like(ws), ws]).T
        y = np.array([r[WK[w]]["a"] for w in WINDOWS]); iw = 1 / np.array([r[WK[w]]["sigma"] for w in WINDOWS]) ** 2
        cov = np.linalg.inv(A.T @ (A * iw[:, None]))
        return (cov @ A.T @ (iw * y))[0], np.sqrt(cov[0, 0])
    pcs = [k for k, r in kept.items() if all("a" in r[WK[w]] for w in WINDOWS) and abs(a0(r)[0]) <= 3 * a0(r)[1]]
    fq = [k for k in kept if k not in pcs and quarks(k)]
    gq = [k for k in kept if k not in pcs and k not in fq and "g" in k.split("_")[1]]
    assert len(pcs) + len(fq) + len(gq) == len(kept), (pcs, fq, gq, list(kept))
    out["kept_01_split"] = {"power_correction": len(pcs), "four_quark": len(fq),
                            "four_quark_qcdborn": sum("_qcdborn" in k for k in fq),
                            "qg_gamma_q": sum("a" in k.split("_")[2] for k in gq),
                            "qg_q_V": sum("a" not in k.split("_")[2] for k in gq),
                            "a0": {k: list(map(float, a0(r))) for k, r in kept.items()}}
    return out


def plot(cf, placed=None):
    """step 21's figure through tools/plot.py: a(w), the L^2 coefficient of c0 - U_dl fitted where |t_side|/s < w,
    against w, one line per pool side coloured by its verdict; panels: the gluon-exchange sides (C_x = C_A = 3), the
    quark-exchange sides with a verdict, those without one (C_x = C_F = 4/3, apart so their noise does not hide the
    others' scale); the power-corrected fit at w = 0.2 beside (open, offset right), the closed form C_x dashed"""
    import subprocess
    col = {"holds": "blue", "no verdict": "grey", "fails": "red"}   # fails drawn last, on top
    arms = {f"v_{v}": {"label": f"side, {v}", "color": c, "marker": "o", "key": True} for v, c in col.items()}
    arms["pc"] = {"label": r"power-corrected fit, $w=0.2$", "color": "black", "marker": "s", "open": True, "line": "",
                  "key": True}
    arms["cx"] = {"label": r"closed form $C_x$", "color": "black", "marker": None, "line": "--"}
    if placed:   # step 27 (a): a_inf of c0 - U_dl on placed points at sqrt s = 1 TeV (forward_synth amp_read), massless sides
        arms["placed"] = {"label": r"$a_\infty$, placed points, $\sqrt{\hat s}=1\,$TeV", "color": "black", "marker": "D", "line": "",
                          "key": True}
    groups = [lambda e: e["C_x"] > 2, lambda e: e["C_x"] < 2 and e["verdict"] != "no verdict",
              lambda e: e["C_x"] < 2 and e["verdict"] == "no verdict"]
    recs = []
    for i, sel in enumerate(groups):
        es = sorted(((k, e) for k, e in cf.items() if sel(e)), key=lambda ke: list(col).index(ke[1]["verdict"]))
        nd = 0   # placed diamonds of this panel, dodged in x so each shows
        for k, e in es:
            arms[k] = {"label": None, "color": col[e["verdict"]], "marker": "o", "err_light": True}
            recs += [{"panel": i, "arm": k, "x": float(w), "y": a, "yerr": e["sigma"][w]} for w, a in e["a"].items()]
            if "a_pc" in e:   # its side's colour, open
                arms[k + ":pc"] = {"label": None, "color": col[e["verdict"]], "marker": "s", "open": True, "line": ""}
                recs.append({"panel": i, "arm": k + ":pc", "x": 0.2 * 1.25, "y": e["a_pc"], "yerr": e["sig_pc"]})
            q = (placed or {}).get(k, {}).get("1000", {}).get("c0-Udl")
            if q and k in placed and not placed[k].get("massive"):   # left of w = 0.01, in its side's colour
                arms[k + ":placed"] = {"label": None, "color": col[e["verdict"]], "marker": "D", "line": ""}
                recs.append({"panel": i, "arm": k + ":placed", "x": 0.0045 * 1.06 ** nd, "y": q["a_inf"], "yerr": q["d"]})
                nd += 1
        recs += [{"panel": i, "arm": "cx", "x": x, "y": es[0][1]["C_x"]} for x in (0.003, 0.26)]
    spec = {"kind": "panels", "out": "analysis/loop_r/figs/forward_cx", "records": recs, "arms": arms, "ncols": 2,
            "legend_spare": True, "sharey": False, "xscale": "log",
            "panels": [{"label": r"gluon, $C_A$"}, {"label": r"quark, $C_F$"}, {"label": r"quark, $C_F$, no verdict"}],
            "xlabel": r"$w$, fit window $|t_{\rm side}|/\hat s<w$",
            "ylabel": r"$a$: $L^2$ coefficient of $V/B-U_{\rm dl}$", "panel_loc": "lower left"}
    f = os.path.join(HERE, "data", "curve_specs", "forward_cx.json")
    os.makedirs(os.path.dirname(f), exist_ok=True)
    json.dump(spec, open(f, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), f], check=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "collect":
        sys.path.insert(0, ROOT)
        from analysis.common.readers import site_python
        # the read's version as an argument: site_python keys a CPU job's result by its command, so a changed read is a
        # new job, never the result of an earlier version's
        d = site_python(SITE, [f"v{READ_VERSION}"], "FWDCAT", job=True, timeout=600, job_timeout=7200)
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        json.dump(d, open(OUT, "w"), indent=1)
        print(json.dumps(summary(d)))
    elif cmd == "kin":   # step 27 test (ii'): a CPU job on CC -> data/forward_kin_step27.json
        sys.path.insert(0, ROOT)
        from analysis.common.readers import site_python
        d = site_python(KIN_SITE, [], "FWDKIN", job=True, timeout=600, job_timeout=3600)
        json.dump(d, open(os.path.join(HERE, "data", "forward_kin_step27.json"), "w"))
        print({k: len(v["t"]) for k, v in d.items()})
    elif cmd == "amp_test":   # step 27 tests (ii) / (iii) on data/forward_cat.json (v4)
        print(json.dumps(amp_test(json.load(open(OUT)))))
    elif cmd == "summary":
        print(json.dumps(summary(json.load(open(OUT)))))
    elif cmd == "closed_form":
        print(json.dumps(closed_form(json.load(open(OUT)))))
    elif cmd == "facts":
        print(json.dumps(facts(json.load(open(OUT)))))
    elif cmd == "plot":
        amp = json.load(open(os.path.join(HERE, "data", "forward_amp_read.json")))
        syn = json.load(open(os.path.join(HERE, "data", "forward_synth_all.json")))
        for k in amp:   # a side with a massive final: C_x holds only at |t| >> M^2 (A4), not on the last two decades
            amp[k]["massive"] = max(syn[k].get("masses", [0, 0])) > 0
        plot(closed_form(json.load(open(OUT))), amp)
    else:
        sys.exit(__doc__)
