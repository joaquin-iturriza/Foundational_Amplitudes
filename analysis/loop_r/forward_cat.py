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
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "data", "forward_cat.json")
BAR = 7.0 / 12.0
READ_VERSION = 2   # 1: the training share only (ad88a495a); 2: every 2 -> 2 one-loop virtual, roles recorded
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
    c0s, Us, ps, roles = [], [], [], []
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
        parts = {}
        loop_factor(p, np.broadcast_to(np.asarray(pdg), (len(a), 4)), soft_x0=0.7, forward=True, cc=cc, cc_legs=legs,
                    parts=parts)
        U = sum(np.broadcast_to(np.asarray(v, np.float64), (len(a),)) for v in parts.values()) if parts else np.zeros(len(a))
        c0s.append(a[:, -1] / b); Us.append(U); ps.append(p)
        mshift = r.get("mass_shift")
    if not c0s:
        return {"skip": "no pool"}
    c0, U, p = np.concatenate(c0s), np.concatenate(Us), np.concatenate(ps)
    P = p[:, 0] + p[:, 1]
    s = _dot(P, P)
    rs = np.sqrt(s)
    t = np.abs(_dot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2]))
    u = np.abs(_dot(p[:, 0] - p[:, 3], p[:, 0] - p[:, 3]))
    out = {"pdg": pdg, "n": int(len(c0)), "roles": roles, "mass_shift": mshift, "U_terms": sorted(parts),
           "U_const": bool(np.ptp(U) < 1e-9 * max(1.0, np.abs(U).max())), "sqrts": [float(rs.min()), float(rs.max())]}
    for side, v, m0 in (("t", t, t < u), ("u", u, u <= t)):
        L = np.log(s / v)
        o = out[side] = {}
        for tag, m in (("all", m0 & (L > np.log(1 / FWD_Y))), ("hi", m0 & (L > np.log(1 / FWD_Y)) & (rs > 500))):
            o["n_" + tag] = int(m.sum())
            if m.sum() > 50:
                for k, y in (("c0", c0), ("r", c0 - U)):
                    o[f"{k}_{tag}"], o[f"{k}_{tag}_err"] = _fit(L[m], y[m])
    return out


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
            for y in ("c0", "r"):
                for i, c in ((0, "a"), (1, "b")):
                    f[f"{c}_{y}"] = o[f"{y}_all"][i]
                    f[f"{c}_{y}_hi"] = o[f"{y}_hi"][i]
                    f[f"sig_{c}_{y}"] = float(np.hypot(o[f"{y}_all_err"][i], o[f"{y}_all"][i] - o[f"{y}_hi"][i]))
            three = 3 * f["sig_a_r"]
            f["verdict"] = ("no verdict" if three >= BAR else "double log left" if abs(f["a_r"]) > three else "none left")
            e[side] = f
        out[k] = e
    left = sorted(f"{k}:{s}" for k, e in out.items() for s in "tu" if e.get(s, {}).get("verdict") == "double log left")
    nov = sorted(f"{k}:{s}" for k, e in out.items() for s in "tu" if e.get(s, {}).get("verdict") == "no verdict")
    none = sorted(f"{k}:{s}" for k, e in out.items() for s in "tu" if e.get(s, {}).get("verdict") == "none left")
    aa = out.get("v4_bbx_aa_nlo", {})
    single = {s: (abs(aa[s]["b_r"]) <= 3 * aa[s]["sig_b_r"]) for s in "tu" if "b_r" in aa.get(s, {})}
    return {"pools": out, "left": left, "no_verdict": nov, "none_left": none, "n_left": len(left),
            "n_none": len(none), "n_no_verdict": len(nov), "aa_single_log_confirmed": single,
            "skipped": {k: v.get("skip") or "error" for k, v in d.items() if "t" not in v}}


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
    elif cmd == "summary":
        print(json.dumps(summary(json.load(open(OUT)))))
    else:
        sys.exit(__doc__)
