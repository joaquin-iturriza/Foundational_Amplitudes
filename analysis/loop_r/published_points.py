"""loop_r step 30: one-loop truth on points placed in the limits the pools hold few or no events of, against U of
forward='published'.

    SITE_PYTHON_ITEM=loop_r python3 analysis/loop_r/published_points.py label   # CC CPU job: MadLoop c0 and colour, PUBPT lines
    python3 analysis/loop_r/published_points.py collect <log>                   # -> data/published_points.json
    python3 analysis/loop_r/published_points.py read                            # the coefficients (data/published_points_read.json)

pair: legs a, b of a 2 -> 3 collinear at fixed momentum fraction z, |s_ab|/s_hat from 1e-2 to 1e-8, the rest fixed: k = the
slope of V/B - U_dl - (what U adds outside the pair's term) against the pair's term over the last decades; 1 = as published.
gaps: a, c, b ordered in rapidity, spacing Y between neighbours, transverse momenta fixed: change of V/B - U_dl and of V/B - U
from Y = 2 to Y = 9. tops: a top as a leg, fixed angles, sqrt(s_hat) from 0.5 to 300 TeV: the same change. mb of the entry's
model is irrelevant to these changes only where no gluon joins two quark lines; it is recorded."""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]
OUT = os.path.join(HERE, "data", "published_points.json")
MT = 172.5
PAIRS = [("v4_gg_bbxg_nlo", 2, 3), ("v4_gg_bbxg_nlo", 2, 4), ("v4_bg_bgg_nlo", 3, 4), ("v4_bg_bgg_nlo", 2, 3),
         ("v4_bg_abg_nlo", 2, 3), ("v4_bg_abg_nlo", 3, 4), ("v4_epem_ccxg_nlo", 3, 4), ("v4_dg_dgz_nlo", 2, 3), ("v4_bg_bccx_nlo", 3, 4)]
GAPS = ["v4_bg_bgg_nlo", "v4_gg_bbxg_nlo", "v4_bbx_aag_nlo", "v4_bg_abg_nlo"]
TOPS = ["v4_ddx_ttx_nlo", "v4_gg_ttx_nlo", "udbar_tbbar_nlo", "ee_ttbarg_nlo"]
# names whose series run with sqrt(s_hat) as TOPS's: the top's Yukawa coupling (a top exchanged between two W, t t~ H)
YUK = ["v4_bbx_gwpwm_nlo", "v4_bbx_wpwmz_nlo", "v4_bbx_hwpwm_nlo", "v4_bg_bwpwm_nlo", "ee_ttbarH_nlo", "uubar_ttbarH_nlo"]
SOFTQ = [("v4_epem_ccxg_nlo", 2), ("v4_bg_abz_nlo", 3), ("v4_bg_bgg_nlo", 2)]      # a soft quark at fixed angles
VCOLL = [("v4_dg_dgz_nlo", 2, 4), ("v4_epem_ddxz_nlo", 2, 4)]                      # a quark and a Z at s_qZ = 2 M_Z^2
LAMS = 10.0 ** -np.arange(2.0, 8.01, 0.75)


def boost(k, v):
    """k (4,) boosted by velocity v"""
    g, b = 1 / np.sqrt(1 - v @ v), k[1:] @ v
    return np.r_[g * (k[0] + b), k[1:] + ((g - 1) * b / (v @ v) + g * k[0]) * v]


def pair_point(lam, z, c, phi, m5, rs=1000.0):
    """p1 p2 -> (a b) + r, s_ab = lam s, a's light-cone fraction z, r of mass m5, the pair at polar cosine c"""
    m = np.sqrt(lam) * rs
    E = (rs ** 2 + m ** 2 - m5 ** 2) / (2 * rs)
    k = np.sqrt(E ** 2 - m ** 2)
    n = np.array([np.sqrt(1 - c * c), 0, c])
    e1, e2 = np.array([c, 0, -n[0]]), np.array([0, 1.0, 0])
    ct = 2 * z - 1
    st = np.sqrt(1 - ct * ct)
    d = ct * n + st * (np.cos(phi) * e1 + np.sin(phi) * e2)
    v = k / E * n
    a, b = boost(m / 2 * np.r_[1, d], v), boost(m / 2 * np.r_[1, -d], v)
    beams = rs / 2 * np.array([[1, 0, 0, 1.0], [1, 0, 0, -1.0]])
    return beams, a, b, np.r_[rs - E, -k * n]


def gap_point(Y, kt, order):
    """2 -> 3 massless, rapidities Y, 0, -Y, transverse momenta kt (3, 2) summing to 0; row k is final order[k]"""
    y = np.array([Y, 0, -Y])
    pt = np.linalg.norm(kt, axis=1)
    f = np.stack([pt * np.cosh(y), kt[:, 0], kt[:, 1], pt * np.sinh(y)], 1)
    P = f.sum(0)
    ep, em = (P[0] + P[3]) / 2, (P[0] - P[3]) / 2
    p = np.zeros((5, 4))
    p[0], p[1] = ep * np.array([1, 0, 0, 1.0]), em * np.array([1, 0, 0, -1.0])
    for k, o in enumerate(order):
        p[o] = f[k]
    bz = -P[3] / P[0]                          # to the centre of mass
    return np.stack([boost(q, np.array([0, 0, bz])) if abs(bz) > 1e-15 else q for q in p])


def two_more(rs, k, dirs, m):
    """beams, the given final momentum k and two finals of masses m along +-dirs in their own rest frame"""
    P = np.r_[rs, 0, 0, 0] - k
    M = np.sqrt(P[0] ** 2 - P[1:] @ P[1:])
    e = (M ** 2 + m[0] ** 2 - m[1] ** 2) / (2 * M)
    q = np.sqrt(max(e ** 2 - m[0] ** 2, 0.0)) * np.asarray(dirs) / np.linalg.norm(dirs)
    v = P[1:] / P[0]
    return np.array([[rs / 2, 0, 0, rs / 2], [rs / 2, 0, 0, -rs / 2]]), boost(np.r_[e, q], v), boost(np.r_[M - e, -q], v)


def plan2():
    """the points asked for by the second pass over the known results (2026-12-24): YUK, SOFTQ, VCOLL"""
    import mg5_pipeline_final as mg
    out, mass = [k for k in plan(YUK)], {23: 91.188, 24: 80.419, 25: 125.0}
    for name, a in SOFTQ:
        pdg = [int(x) for x in mg.PROCESSES[name]["pdg_ids"]]
        b, c = [k for k in (2, 3, 4) if k != a]
        for tag, d in (("wide", (0.5, 0.6, 0.3)), ("near", (0.9, 0.2, 0.7))):
            for x in 10.0 ** -np.arange(1.0, 4.51, 0.5):
                p = np.zeros((5, 4))
                k = x * 500.0 * np.array([0.3, -0.8, np.sqrt(1 - 0.73)])
                p[a] = np.r_[np.linalg.norm(k), k]
                p[:2], p[b], p[c] = two_more(1000.0, p[a], d, [mass.get(abs(pdg[j]), 0.0) for j in (b, c)])
                out.append(("softq", name, tag, float(x), p))
    for name, a, b in VCOLL:
        r = [k for k in (2, 3, 4) if k not in (a, b)][0]
        for ct in (-0.5, 0.0, 0.5):
            for rs in (1e3, 3e3, 1e4, 3e4, 1e5):
                m, M = np.sqrt(2) * mass[23], mass[23]
                E, n = (rs ** 2 + m ** 2) / (2 * rs), np.array([0.8, 0.0, 0.6])
                k = np.sqrt(E ** 2 - m ** 2)
                e = (m ** 2 - M ** 2) / (2 * m)
                d = np.array([0.6, 0.0, -0.8]) * np.sqrt(1 - ct * ct) + ct * n
                p = np.zeros((5, 4))
                p[:2] = [[rs / 2, 0, 0, rs / 2], [rs / 2, 0, 0, -rs / 2]]
                p[a], p[b], p[r] = boost(np.r_[e, e * d], k / E * n), boost(np.r_[m - e, -e * d], k / E * n), np.r_[k, -k * n]
                out.append(("vcoll", name, f"ct{ct}", rs, p))
    for kind, name, key, x, p in out:
        assert np.allclose(p[0] + p[1], p[2:].sum(0), atol=1e-7 * p[0, 0]), (kind, name, key, x)
    return out


def plan(tops=None):
    """[(kind, name, series key, x, momenta)]"""
    import mg5_pipeline_final as mg
    out, mass = [], {23: 91.188, 6: MT, 24: 80.419, 25: 125.0}
    for name, a, b in PAIRS if tops is None else ():
        pdg = [int(x) for x in mg.PROCESSES[name]["pdg_ids"]]
        r = [k for k in (2, 3, 4) if k not in (a, b)][0]
        for z in (0.15, 0.5, 0.8):
            for c in (0.3, -0.7):
                for lam in LAMS:
                    beams, ka, kb, kr = pair_point(lam, z, c, 0.7, mass.get(abs(pdg[r]), 0.0))
                    p = np.zeros((5, 4))
                    p[:2], p[a], p[b], p[r] = beams, ka, kb, kr
                    out.append(("pair", name, f"{a}{b}:z{z}:c{c}", float(lam), p))
    import itertools
    kts = {"even": np.array([[50.0, 0], [-20, 40], [-30, -40]]), "t1<t2": np.array([[5.0, 0], [40, 30], [-45, -30]])}
    for name in GAPS if tops is None else ():
        for order in itertools.permutations((2, 3, 4)):
            for tag, kt in kts.items():
                for Y in (2.0, 3.0, 4.0, 5.0, 6.0, 7.0):
                    out.append(("gaps", name, "".join(map(str, order)) + ":" + tag, Y, gap_point(Y, kt, order)))
    for name in tops or TOPS:
        pdg = [int(x) for x in mg.PROCESSES[name]["pdg_ids"]]
        # the hand-made entries' model gives the external b its mass (their pools hold p^2 = 4.7^2), the catalogue's does not
        m = np.array([4.7 if abs(x) == 5 and not name.startswith("v4_") else mass.get(abs(x), 0.0) for x in pdg[2:]])
        rng = np.random.default_rng(0)
        for rs in (500.0, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5):
            if len(pdg) == 4:
                for c in (0.0, 0.6, -0.6, 0.95, -0.95, 0.999, -0.999):
                    k = np.sqrt((rs ** 2 - (m[0] + m[1]) ** 2) * (rs ** 2 - (m[0] - m[1]) ** 2)) / (2 * rs)
                    d = k * np.array([np.sqrt(1 - c * c), 0, c])
                    p = np.array([[rs / 2, 0, 0, rs / 2], [rs / 2, 0, 0, -rs / 2], np.r_[np.hypot(k, m[0]), d], np.r_[np.hypot(k, m[1]), -d]])
                    out.append(("tops", name, f"c{c}", rs, p))
            else:
                rng = np.random.default_rng(0)
                for j in range(6):             # the same directions at every energy: massless shape scaled, energies solved
                    d = rng.normal(size=(3, 3))
                    d[2] *= (0.05 if j > 2 else 1.0)        # j > 2: a soft gluon
                    d[1] = -d[0] - d[2]
                    lo, hi = 0.0, rs
                    for _ in range(200):
                        t = (lo + hi) / 2
                        lo, hi = (t, hi) if np.sqrt((t * d) ** 2 @ np.ones(3) + m ** 2).sum() < rs else (lo, t)
                    q = t * d
                    p = np.concatenate([[[rs / 2, 0, 0, rs / 2], [rs / 2, 0, 0, -rs / 2]], np.c_[np.sqrt((q ** 2).sum(1) + m ** 2), q]])
                    out.append(("tops", name, f"r{j}", rs, p))
    for kind, name, key, x, p in out:
        assert np.allclose(p[0] + p[1], p[2:].sum(0), atol=1e-7 * p[0, 0]), (kind, name, key, x)
    return out


# the pair series whose last points leave the straight approach to the limit: MadLoop's precision or the amplitude?
DOUBT = [("v4_bg_bgg_nlo", "23:z0.15:c-0.7"), ("v4_gg_bbxg_nlo", "24:z0.15:c-0.7"), ("v4_bg_bgg_nlo", "34:z0.15:c-0.7"),
         ("v4_bg_bgg_nlo", "34:z0.5:c-0.7")]


def rotated():
    """the same series, every point also turned rigidly in space three times: V/B does not change, so the spread of its values
    is MadLoop's own error. [(kind 'rot', name|rot, series key#turn, x, momenta)]"""
    from scipy.spatial.transform import Rotation
    out = []
    for kind, name, key, x, p in plan():
        if (name, key) in DOUBT:
            for r in range(4):
                q = p.copy()
                if r:
                    q[:, 1:] = Rotation.random(random_state=r).apply(p[:, 1:])
                out.append(("rot", name + "|rot", f"{key}#{r}", x, q))
    return out


def label(only=None):
    """only: one process of plan(), 'rot' for rotated(), 'plan2' for plan2(); all of plan() without it"""
    import datagen
    import mg5_pipeline_final as mg
    import colour_born as CB
    by = {}
    for k in rotated() if only == "rot" else plan2() if only == "plan2" else plan():
        by.setdefault(k[1], []).append(k)
    for key, ks in by.items():
        name = key.split("|")[0]
        if only not in (None, "rot", "plan2", name):
            continue
        try:
            if not datagen.virt_backend_ready(name)[0]:
                assert not os.path.exists(datagen._virt_standalone_dir(name)), f"a standalone that is not ready: {datagen.virt_backend_ready(name)[1]}"
                datagen.ensure_virt_backend(name)            # built only where none exists
            P = np.stack([k[4] for k in ks])
            pdg = [int(x) for x in mg.PROCESSES[name]["pdg_ids"]]
            val, ok, born, _ = mg.lhe_label_virt(name, P)
            rec = {"pdg": pdg, "model": str(mg.PROCESSES[name].get("model")), "kind": [k[0] for k in ks], "key": [k[2] for k in ks],
                   "x": [k[3] for k in ks], "p": P.tolist(), "c0": [float(v / b) if o else None for v, b, o in zip(val, born, ok)]}
            if only != "rot" and sum(abs(x) in (1, 2, 3, 4, 5, 6, 21) for x in pdg) > 3:
                b, C0, CC, legs, _ = CB.setup(name)
                rec["cc"] = np.round([CB.colour_correlations(b, C0, CC, q)[0] for q in P], 11).tolist()
                rec["cc_legs"] = [int(x) for x in legs]
        except Exception as ex:   # one process that cannot be labelled is listed, the others go on
            rec = {"error": f"{type(ex).__name__}: {str(ex)[:300]}"}
        print("PUBPT " + json.dumps({key + ("|2" if only == "plan2" else ""): rec}), flush=True)
    print("PUBPT_DONE", flush=True)


def mass_power(name, P, h=1e-3):
    """d ln B/d ln m_t of the Born at momenta P (N, n, 4) in row order: the top's mass and Yukawa coupling moved together, W, Z, v and the momenta held;
    a top that is a leg keeps its mass (its momenta are given) and only the coupling moves"""
    import colour_born as CB
    import mg5_pipeline_final as mg
    cfg = CB.V.VIRT_PROCESSES[mg.PROCESSES[name]["virt_base"]]
    old, keys = cfg.get("param_card_patches", {}), ["ymt"] if 6 in np.abs(cfg["pdg_ids"]) else ["MT", "ymt"]
    v = []
    try:
        for e in (h, -h):
            cfg["param_card_patches"] = {**old, "MT": MT, "ymt": MT, **{k: MT * (1 + e) for k in keys}}
            b = CB.Born(name)
            v.append(np.log([b.jamps(p[b.swap])[0] for p in P]))
    finally:
        cfg["param_card_patches"] = old
    return (v[0] - v[1]) / (2 * h)


def mass_powers(rows="1500"):
    """CC CPU job: mass_power on the placed YUK points and on the first events of every saved pool with a top, or a b and a W: MPOW lines"""
    import glob
    for k in sorted(set(YUK)):
        p = [q for q in plan(YUK) if q[1] == k]
        print("MPOW " + json.dumps({k + "|2": np.round(mass_power(k, np.array([q[4] for q in p])), 6).tolist()}), flush=True)
    for f in sorted(glob.glob(os.path.join(HERE, "given", "step30_events", "*.npz"))):
        d, n = np.load(f), os.path.basename(f)[:-4]
        ids = np.abs(d["pdg"])
        if not (6 in ids or 5 in ids and 24 in ids):
            continue
        try:
            p = d["p"][:int(rows)].reshape(-1, len(ids), 4)
            v = mass_power(n, p[:5])
            v = np.zeros(len(p)) if np.abs(v).max() < 1e-6 else mass_power(n, p)
            print("MPOW " + json.dumps({n: np.round(v, 6).tolist()}), flush=True)
        except Exception as ex:   # one pool that fails is listed, the others go on
            print("MPOW_ERR " + json.dumps({n: f"{type(ex).__name__}: {str(ex)[:300]}"}), flush=True)
    print("MPOW_DONE", flush=True)


def collect(*logs):
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for f in logs:
        for l in open(f, errors="replace"):
            if "PUBPT {" in l:
                out.update(json.loads(l[l.index("{"):]))
    json.dump(out, open(OUT, "w"))
    print({k: v.get("error", f"{len(v.get('c0', []))} points, {sum(c is None for c in v.get('c0', []))} unstable") for k, v in out.items()})


def read():
    from loop_factor import loop_factor
    res = {}
    for name, r in json.load(open(OUT)).items():
        if "error" in r:
            continue
        p, c0 = np.array(r["p"]), np.array([np.nan if v is None else v for v in r["c0"]])
        if name.endswith("|rot"):
            for k in sorted({z.split("#")[0] for z in r["key"]}):
                x = sorted({v for v, z in zip(r["x"], r["key"]) if z.split("#")[0] == k}, reverse=True)
                v = [[c0[j] for j, z in enumerate(r["key"]) if z.split("#")[0] == k and r["x"][j] == u] for u in x]
                res[f"{name}:{k}"] = dict(x=x, spread=[float(np.ptp(q)) for q in v], median=[float(np.nanmedian(q)) for q in v])
            continue
        parts = {}
        loop_factor(p.reshape(len(p), -1), np.tile(r["pdg"], (len(p), 1)), soft_x0=0.7, forward="published", parts=parts,
                    cc=np.array(r["cc"]) if "cc" in r else None, cc_legs=r.get("cc_legs"), mb=0.0 if "no_b_mass" in r["model"] or name.startswith("v4_") else 4.7)
        parts = {k: np.broadcast_to(np.asarray(v, float), (len(p),)) for k, v in parts.items()}
        U, dl = sum(parts.values()), parts.get("dl", np.zeros(len(p)))
        for kk in sorted(set(zip(r["kind"], r["key"]))):
            i = np.array([j for j, z in enumerate(zip(r["kind"], r["key"])) if z == kk and np.isfinite(c0[j])])
            if len(i) < 3:
                continue
            x = np.array(r["x"])[i]
            o = dict(x=x.tolist(), left_dl=(c0 - dl)[i].tolist(), left=(c0 - U)[i].tolist())
            if kk[0] == "pair":
                l = np.log(1 / x)
                j = x < 1e-4
                o["slope_dl"], o["slope_U"] = (float(np.polyfit(l[j], (c0 - w)[i][j], 1)[0]) for w in (dl, U))
                o["k"] = (o["slope_dl"] - o["slope_U"]) and 1 + o["slope_U"] / (o["slope_dl"] - o["slope_U"])
            res[f"{name}:{kk[0]}:{kk[1]}"] = o
    json.dump(res, open(OUT.replace(".json", "_read.json"), "w"))
    for k, o in res.items():
        if "spread" in o:
            print(k, "V/B's spread over four orientations of the same point", dict(zip(np.round(o["x"], 9), np.round(o["spread"], 3))))
            continue
        print(k, *(f"{a} {o[a]:.3f}" for a in ("slope_dl", "slope_U", "k") if a in o), "| V/B-U_dl", np.round([o["left_dl"][0], o["left_dl"][-1]], 1),
              "V/B-U", np.round([o["left"][0], o["left"][-1]], 2))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
