"""loop_r step 28 (design analysis/loop_r/design_step28.txt rev 3, design reviewed 2026-12-20: PASS): is the list of
universal one-loop terms complete? Every limit of the 2 -> 3 one-loop pools, read on placed points.

Placement (design C3): Byckling-Kajantie variables at fixed sqrt s (s = 1 here, momenta scaled by sqrt s):
x = (s1, s2, |t1|, |t2|), s1 = s_34, s2 = s_45, t1 = (p1 - p3)^2, t2 = (p2 - p5)^2, and the sign of the Gram determinant
(the azimuth's sign: + on the first c set, - on the second). A direction gives 3 of the 4 variables c_k lambda^e_k
(e in {0,1,2}^3, not all 0); the fourth sits at the middle of its physical band, solved exactly at each lambda: every
boundary of the physical region (E_k >= m_k, |cos theta_3|, |cos theta_5| <= 1, Gram <= 0) is a polynomial of degree
<= 2 in each BK variable, so its roots are exact (mpmath, 40 digits); the band is the physical interval between them
(the widest in log when there are several), its middle the geometric one (the arithmetic one when it starts at 0).
All 4 choices of the solved variable are run; directions are deduplicated by the realized exponent vector
(s1, s2, |t1|, |t2|), the solved one read off the series, rounded to 0.5. Coefficients c log-uniform in [0.05, 0.9],
redrawn until the whole series is physical, 2 sets per direction. lambda = 10^-1, 10^-2, then 5 per decade
10^-3 ... 10^-6 (18 points). Massive pools: the same directions and c, the band re-solved with the masses, the series
cut at the first unphysical lambda, at sqrt s = 1, 10, 100 TeV.

Names (from what vanishes, on the massless series): soft (a final's energy fraction), final-final / initial-final
collinear, MRK / QMRK (every hard final collinear to a beam: Regge-type; two or one gaps |t_g|/s_g -> 0), their
overlaps (soft-collinear, MRK with a softer central emission), double unresolved, unnamed. A stratum is the name with
the particles of the pool's ordering (strata()); L4's Born singularity is checked on the job's points (s_ij B).

Reading (design "Per limit"): a and b, the L^2 and L coefficients of a L^2 + b L + c, L = ln(1/lambda), over the last
two decades (forward_synth.coeffs, full=True); d = max(the shift from the window one decade wider, the fit error,
|a(c set 1) - a(c set 2)|/2), the same for b (combine()). outcome() is the design's rule in its order; rule_q() the
per-stratum quadratic-form check; size_depth() the record sent with every (P), (iv) or (i). The predictions P and P_b
(data/step28_pred.json, frozen at one commit with this file before any job) come from the published factorized forms
(pred_soft, pred_regge, pred_collinear) evaluated on the stored points against each U.

    python3 analysis/loop_r/synth5.py count      # the enumerator: kept directions after dedup (design: 40 assumed)
    python3 analysis/loop_r/synth5.py step0      # step 0 tables -> data/step28_step0.json
    python3 analysis/loop_r/synth5.py selftest
    SITE_PYTHON_ITEM=loop_r python3 analysis/loop_r/synth5.py controls   # step 3, CC CPU job -> data/step28_controls.json
"""
import itertools
import json
import os
import sys

import numpy as np
import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from analysis.loop_r.forward_synth import coeffs, settle, SETTLE   # noqa: E402

mp.mp.dps = 40
DATA = os.path.join(HERE, "data")
PRED = os.path.join(DATA, "step28_pred.json")
DIRS = os.path.join(DATA, "step28_directions.json")
LAM = np.concatenate([[1e-1, 1e-2], 10.0 ** -np.arange(3, 6.0001, 0.2)])   # 18 points
SQRTS_MASSIVE = (1e3, 1e4, 1e5)
SQRTS_MASSLESS = (1e3,)
C_RANGE = (0.05, 0.9)
N_TRY = 60            # c draws per (solved variable, e) before the candidate is dropped
VAN = 0.25            # an exponent above this vanishes
# the full grid (design C3, the reviewer's option 12): one pool per colour/flavour class
FULL_GRID = ["v4_epem_ccxg_nlo", "v4_bbx_zzz_nlo", "v4_bbx_aag_nlo", "v4_bg_bwpwm_nlo", "v4_udx_ggwp_nlo",
             "v4_bg_abg_nlo", "v4_dd_ddz_nlo", "v4_ddx_bbxz_qcdborn_nlo", "v4_gg_ccxz_nlo", "v4_ddx_ggg_nlo",
             "v4_bg_bgg_nlo", "v4_us_cdg_nlo"]
K2_POOLS = ["v4_bbx_azz_nlo", "v4_ddx_aaa_nlo", "v4_bg_abz_nlo", "v4_db_abd_nlo"]
U_READ = (("Urun", dict(soft_x0=0.7, forward=True)), ("Uamp", dict(soft_x0=0.7, forward="amplitude")),
          ("Uamp_sl", dict(soft_x0=0.7, forward="amplitude", single_logs=True)))
VARS = ("s1", "s2", "t1", "t2")


# ------------------------------------------------------------------------------------------------ kinematics (s = 1)
def _parts(x, m):
    """the pieces every boundary is built from, at x = (s1, s2, |t1|, |t2|), m = (m3, m4, m5) in units of sqrt s"""
    s1, s2, a1, a2 = x
    m3, m4, m5 = m
    E3, E5 = (1 + m3 ** 2 - s2) / 2, (1 + m5 ** 2 - s1) / 2
    E4 = 1 - E3 - E5
    A3 = E3 - m3 ** 2 - a1            # P3 cos(theta_3), from t1 = m3^2 - 2 p1.p3
    A5 = m5 ** 2 + a2 - E5            # P5 cos(theta_5), from t2 = m5^2 - 2 p2.p5
    S3q = E3 ** 2 - m3 ** 2 - A3 ** 2   # (P3 sin theta_3)^2
    S5q = E5 ** 2 - m5 ** 2 - A5 ** 2
    p35 = (1 - s1 - s2 + m4 ** 2) / 2   # p3.p5 = (s35 - m3^2 - m5^2)/2, s35 = 1 - s1 - s2 + m3^2 + m4^2 + m5^2
    D = E3 * E5 - p35 - A3 * A5       # S3 S5 cos(phi)
    return E3, E4, E5, A3, A5, S3q, S5q, D


def boundaries(x, m):
    """the functions whose positivity is the physical region: E3 - m3, E4 - m4, E5 - m5, (P3 sin)^2, (P5 sin)^2, and
    -Gram/(...) = S3^2 S5^2 - D^2 (|cos phi| <= 1); each a polynomial of degree <= 2 in every BK variable"""
    E3, E4, E5, A3, A5, S3q, S5q, D = _parts(x, m)
    return [E3 - m[0], E4 - m[1], E5 - m[2], S3q, S5q, S3q * S5q - D ** 2]


def momenta(x, m, sign=1):
    """(5, 4) mp momenta p1 p2 -> p3 p4 p5 at s = 1, p1 along +z, or None when x is not strictly physical"""
    if min(boundaries(x, m)) <= 0:
        return None
    E3, E4, E5, A3, A5, S3q, S5q, D = _parts(x, m)
    S3, S5 = mp.sqrt(S3q), mp.sqrt(S5q)
    cphi = D / (S3 * S5)
    sphi = sign * mp.sqrt(1 - cphi ** 2)
    h = mp.mpf(1) / 2
    p1, p2 = [h, 0, 0, h], [h, 0, 0, -h]
    p3 = [E3, S3, 0, A3]
    p5 = [E5, S5 * cphi, S5 * sphi, A5]
    p4 = [(1 if k == 0 else 0) - p3[k] - p5[k] for k in range(4)]
    return [p1, p2, p3, p4, p5]


def mdot(a, b):
    return a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]


def _poly2(f, x0, i):
    """f along variable i of x0 as exact coefficients (c0, c1, c2) of a polynomial of degree <= 2, checked at a 4th
    point (the boundaries are quadratic in each BK variable: a check that the claim holds on every call)"""
    def at(v):
        x = list(x0)
        x[i] = mp.mpf(v)
        return f(x)
    y0, y1, y2 = at(0), at(mp.mpf(1) / 2), at(1)
    c2 = 2 * (y2 - 2 * y1 + y0)
    c1 = y2 - y0 - c2
    yq = at(mp.mpf(1) / 4)
    assert abs(yq - (y0 + c1 / 4 + c2 / 16)) <= mp.mpf(10) ** (-mp.mp.dps + 8) * (1 + abs(y0) + abs(c1) + abs(c2)), \
        "a boundary is not quadratic in a BK variable"
    return y0, c1, c2


def _roots(c):
    c0, c1, c2 = c
    if abs(c2) < mp.mpf(10) ** (-mp.mp.dps + 10) * (abs(c1) + abs(c0) + 1):
        return [] if c1 == 0 else [-c0 / c1]
    disc = c1 ** 2 - 4 * c2 * c0
    if disc < 0:
        return []
    q = -(c1 + mp.sign(c1 or 1) * mp.sqrt(disc)) / 2   # the stable pair of roots
    return [r for r in ([q / c2] + ([c0 / q] if q != 0 else [])) if mp.im(r) == 0]


def band(x0, i, m):
    """(lo, hi) of the physical interval of variable i at the other three of x0, the widest in log; None if empty"""
    br = {mp.mpf(0), mp.mpf(1)}
    for k in range(6):
        for r in _roots(_poly2(lambda x: boundaries(x, m)[k], x0, i)):
            if 0 < r < 1:
                br.add(mp.mpf(r))
    br = sorted(br)
    phys = []
    for lo, hi in zip(br, br[1:]):
        x = list(x0)
        x[i] = (lo + hi) / 2
        if min(boundaries(x, m)) > 0:
            if phys and phys[-1][1] == lo:
                phys[-1] = (phys[-1][0], hi)
            else:
                phys.append((lo, hi))
    if not phys:
        return None
    return max(phys, key=lambda b: mp.inf if b[0] == 0 else mp.log(b[1] / b[0]))


def mid(b):
    lo, hi = b
    return hi / 2 if lo == 0 else mp.sqrt(lo * hi)


def series(free, e3, c, m=(0, 0, 0), lam=LAM, stop=True):
    """the placed points of one direction: [(lambda, x)] with x the 4 BK variables (mp), the solved one mid-band;
    stop: cut at the first unphysical lambda (else skip it)"""
    out = []
    for l in lam:
        fixed = [mp.mpf(ci) * mp.mpf(l) ** ei for ci, ei in zip(c, e3)]
        x0 = fixed[:free] + [mp.mpf(1) / 2] + fixed[free:]
        b = band(x0, free, m)
        if b is None:
            if stop:
                break
            continue
        x0[free] = mid(b)
        if momenta(x0, m) is None:   # the middle of an open band is physical; a degenerate band is not
            if stop:
                break
            continue
        out.append((float(l), x0))
    return out


def slope(lam, y, k=6):
    """d ln y / d ln lambda over the last k points"""
    lam, y = np.log(np.asarray(lam[-k:], float)), np.log(np.abs(np.asarray([float(v) for v in y[-k:]])))
    return float(np.polyfit(lam, y, 1)[0])


def realized(ser):
    """the exponent vector (s1, s2, |t1|, |t2|) of a series, each read off the last decade; and its stability (the
    largest change of a component's slope from the decade before)"""
    lam = [l for l, _ in ser]
    e = [slope(lam, [x[k] for _, x in ser]) for k in range(4)]
    e_prev = [slope(lam[:-5], [x[k] for _, x in ser][:-5]) for k in range(4)]
    return e, max(abs(a - b) for a, b in zip(e, e_prev))


def key_of(e):
    return tuple(float(round(2 * v) / 2) for v in e)


PAIRS = [(a, b) for a, b in itertools.combinations(range(5), 2) if (a, b) != (0, 1)]   # s_12 = s is fixed


def inv_exponents(ser, sign=1, m=(0, 0, 0)):
    """the exponents of the 9 invariants 2 p_a.p_b (PAIRS order) along a series: the dedup key. The 4 BK variables
    alone do not fix the configuration (s35 = s - s1 - s2 can vanish while none of them does: the solved variable
    tends to the band's edge at 1 - s1), so two series with one BK vector can be different limits"""
    lam = [l for l, _ in ser]
    P = [momenta(x, m, sign) for _, x in ser]
    return [slope(lam, [2 * mdot(p[a], p[b]) for p in P]) for a, b in PAIRS]


# ------------------------------------------------------------------------------------------------ names
def exponents(ser, sign=1, m=(0, 0, 0)):
    """on a series: per final its energy-fraction exponent eps and kT^2/s exponent kap, per pair of the 5
    legs the exponent of (1 - cos) of their angle, the gaps' exponent of |t_g|/s_g"""
    lam = [l for l, _ in ser]
    P = [momenta(x, m, sign) for _, x in ser]
    eps = {k: slope(lam, [2 * p[k][0] for p in P]) for k in (2, 3, 4)}
    kap = {k: slope(lam, [p[k][1] ** 2 + p[k][2] ** 2 for p in P]) for k in (2, 3, 4)}

    def omc(a, b):   # 1 - cos of the angle between the 3-momenta of legs a and b
        return [1 - sum(p[a][j] * p[b][j] for j in (1, 2, 3)) / mp.sqrt(sum(p[a][j] ** 2 for j in (1, 2, 3)) *
                                                                     sum(p[b][j] ** 2 for j in (1, 2, 3))) for p in P]
    th = {(a, b): slope(lam, omc(a, b)) for a, b in itertools.combinations(range(5), 2) if (a, b) != (0, 1)}
    s = lambda k: slope(lam, [x[k] for _, x in ser])
    gaps = {1: s(2) - s(0), 2: s(3) - s(1)}
    return eps, kap, th, gaps


def name_of(ser, sign=1, m=(0, 0, 0)):
    """(name, tags) of a direction, legs 0-indexed (0, 1 the beams; 2, 3, 4 the BK slots p3, p4, p5)"""
    eps, kap, th, gaps = exponents(ser, sign, m)
    soft = sorted(k for k in eps if eps[k] > VAN)
    hard = [k for k in (2, 3, 4) if k not in soft]
    coll = sorted((a, b) for (a, b), v in th.items() if v > VAN and a not in soft and b not in soft)
    softcoll = sorted((a, b) for (a, b), v in th.items() if v > VAN and (a in soft) != (b in soft))
    tags = {"soft": soft, "coll": coll, "softcoll": softcoll, "gaps": [g for g, v in gaps.items() if v > VAN],
            "eps": {str(k): round(v, 2) for k, v in eps.items()}, "kap": {str(k): round(v, 2) for k, v in kap.items()}}
    forward = hard and all(kap[k] > VAN for k in hard)
    if forward:
        ng = len(tags["gaps"])
        nm = "MRK" if ng == 2 else "QMRK" if ng == 1 else "forward"   # forward: a 2 -> 2 forward limit and a soft one
        if soft and min(kap[k] for k in soft) > max(kap[k] for k in hard) + VAN:
            nm += "+soft"   # a central emission softer than the forward ones: the overlap L5
        return nm, tags
    # unresolved count: soft finals plus collinear pairs among the hard legs (a cluster of n legs counts n - 1)
    parent = list(range(5))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for a, b in coll:
        parent[root(a)] = root(b)
    ncoll = 5 - len({root(i) for i in range(5)})
    n = len(soft) + ncoll
    if n == 0:
        return "unnamed", tags
    if n == 1:
        if soft:
            return ("soft-collinear" if softcoll else "soft"), tags
        a, b = coll[0]
        return ("if collinear" if a < 2 else "ff collinear"), tags
    return "double unresolved", tags


# ------------------------------------------------------------------------------------------------ the enumerator
def enumerate_directions(seed=28, m=(0, 0, 0), n_sets=2):
    """the kept directions: one per realized exponent vector, each with n_sets c sets (solved variable, e3, c, sign),
    deduplicated over the 4 choices of the solved variable; plus the candidates that never gave a physical series"""
    rng = np.random.default_rng(seed)
    kept, dead = {}, []
    for free in range(4):
        for e3 in itertools.product((0, 1, 2), repeat=3):
            if not any(e3):
                continue
            got = 0
            for _ in range(N_TRY):
                c = np.exp(rng.uniform(np.log(C_RANGE[0]), np.log(C_RANGE[1]), 3))
                ser = series(free, e3, c, m)
                if len(ser) < len(LAM):
                    continue
                e, stab = realized(ser)
                k = key_of(inv_exponents(ser, m=m))
                if not any(k):
                    continue
                sets = kept.setdefault(k, {"key": list(k), "bk": list(key_of(e)), "sets": []})["sets"]
                if len(sets) < n_sets:
                    sign = 1 if len(sets) == 0 else -1
                    sets.append({"free": free, "e3": list(e3), "c": [float(v) for v in c], "sign": sign,
                                 "e": [round(v, 3) for v in e], "stability": round(stab, 3)})
                got += 1
                if got >= n_sets:
                    break
            if not got:
                dead.append({"free": VARS[free], "e3": list(e3)})
    for k, d in kept.items():
        s0 = d["sets"][0]
        d["name"], d["tags"] = name_of(series(s0["free"], s0["e3"], s0["c"], m), s0["sign"], m)
    return sorted(kept.values(), key=lambda d: d["key"]), dead




def load_directions():
    return json.load(open(DIRS))


def directions_for(m_slot, dd=None):
    """the directions read on a pool ordering whose BK slots carry masses m_slot (units of sqrt s): the massless ones
    (cut by the masses when placed) and the ones that exist only with the masses (the massless enumeration finds
    them dead: e.g. g W g with both gluons collinear to the beams, the W central, L6's reduction to u d~ -> W+), by
    their BK vector; cached in the directions file under the rounded masses"""
    dd = dd or load_directions()
    if not any(m_slot):
        return dd["directions"]
    mk = ",".join(f"{v:.4g}" for v in m_slot)
    extra = dd.setdefault("massive", {}).get(mk)
    if extra is None:
        bk = {tuple(d["bk"]) for d in dd["directions"]}
        found, _ = enumerate_directions(m=tuple(m_slot))
        extra = dd["massive"][mk] = [dict(d, mass_only=True) for d in found if tuple(d["bk"]) not in bk]
    return dd["directions"] + extra


def count():
    """the massless enumeration (written to data/step28_directions.json) and, per full-grid pool with a massive final,
    ordering and sqrt s, the mass-only directions"""
    dirs, dead = enumerate_directions()
    os.makedirs(DATA, exist_ok=True)
    dd = {"design": "design_step28.txt rev 3", "lam": LAM.tolist(), "directions": dirs, "dead_candidates": dead}
    by = {}
    for d in dirs:
        by[d["name"]] = by.get(d["name"], 0) + 1
    extra = {}
    P = pools()
    for name in FULL_GRID:
        e = P[name]
        if not any(e["m_finals"]):
            continue
        for perm in orderings(e["pdg_ids"]):
            for rs in SQRTS_MASSIVE:
                m_slot = [e["m_finals"][k - 2] / rs for k in perm]
                n = len(directions_for(m_slot, dd)) - len(dirs)
                extra[f"{name} {perm} {int(rs)}"] = n
    json.dump(dd, open(DIRS, "w"), indent=1)
    print(json.dumps({"n_directions": len(dirs), "n_bk_vectors": len({tuple(d["bk"]) for d in dirs}),
                      "with_2_sets": sum(len(d["sets"]) >= 2 for d in dirs), "by_name": by,
                      "n_dead_candidates": len(dead), "mass_only_per_ordering": extra}))


# ------------------------------------------------------------------------------------------------ pools and placement
@__import__("functools").lru_cache(None)
def pools():
    """the 2 -> 3 one-loop entries of recipes/catalog_v4_loops.yaml"""
    import yaml
    d = yaml.safe_load(open(os.path.join(ROOT, "recipes", "catalog_v4_loops.yaml")))["processes"]
    return {k: v for k, v in d.items() if v.get("nfinal") == 3}


def _ty(x):
    a = abs(int(x))
    return "q" if 1 <= a <= 5 else "g" if a == 21 else "a" if a == 22 else None


def pool_class(e):
    """the design's classes by massless coloured legs; loop-induced (no Born) apart"""
    if e.get("loopind"):
        return "loop-induced"
    n = sum(_ty(x) in ("q", "g") for x in e["pdg_ids"])
    beams = [_ty(x) in ("q", "g") for x in e["pdg_ids"][:2]]
    if not any(beams):
        return "colourless beams"
    return {2: "q q~' -> 3 colourless", 3: "3 coloured", 4: "4 coloured", 5: "5 coloured"}[n]


def orderings(pdg):
    """the assignments of the finals (legs 2, 3, 4 of the row) to the BK slots (p3, p4, p5), one per distinct
    assignment of particle kinds: identical finals give the same momenta up to a swap (case 5)"""
    out, seen = [], set()
    for perm in itertools.permutations((2, 3, 4)):
        k = tuple(int(pdg[i]) for i in perm)
        if k not in seen:
            seen.add(k)
            out.append(perm)
    return out


def place(sd, perm, m_finals, sqrts, lam=LAM):
    """(lambda kept, momenta (n, 5, 4) in GeV in the pool's row order, BK x (n, 4)) of one c set of a direction on one
    ordering at sqrt s; the masses re-solve the band and cut the series at its first unphysical lambda (case 4)"""
    m_slot = [m_finals[k - 2] / sqrts for k in perm]
    ser = series(sd["free"], sd["e3"], sd["c"], m_slot, lam)
    lk, P, X = [], [], []
    for l, x in ser:
        q = momenta(x, m_slot, sd["sign"])
        row = [None] * 5
        row[0], row[1] = q[0], q[1]
        for k, leg in enumerate(perm):
            row[leg] = q[2 + k]
        P.append([[float(v) * sqrts for v in r] for r in row])
        X.append([float(v) for v in x])
        lk.append(l)
    return np.array(lk), np.array(P).reshape(-1, 5, 4), np.array(X).reshape(-1, 4)


def _splits(a, b, initial):
    """a QCD/QED splitting exists between legs of kinds a, b (final-final, or initial a with final b)"""
    k = {a, b}
    if initial:
        return a in ("q", "g") and b in ("q", "g", "a") and not (a == "g" and b == "a")
    return k <= {"q", "g", "a"} and k != {"a"} and k != {"g", "a"}


def stratum(d, perm, pdg):
    """the design's stratum (L1-L7) of a named direction on one ordering of a pool, by the kinds of the legs that
    vanish; L4 is confirmed on the job's points by the Born's singularity (s_ij B -> constant)"""
    nm, t = d["name"], d["tags"]
    leg = lambda slot: slot if slot < 2 else perm[slot - 2]
    ty = lambda slot: _ty(pdg[leg(slot)])
    beams = [ty(0), ty(1)]
    if nm in ("MRK", "QMRK"):
        return "L1" if all(b in ("q", "g") for b in beams) else "L7"
    if nm.endswith("+soft") or nm == "soft-collinear" or nm == "soft":
        k = t["soft"][0]
        kind = ty(k)
        if kind == "a":
            return "L3"
        if kind != "g":
            return "L7"   # a soft quark (or a massive final, never soft): the Born is not singular there
        return "L2" if nm == "soft" else "L5"
    if nm in ("ff collinear", "if collinear"):
        a, b = t["coll"][0]
        return "L4" if _splits(ty(a), ty(b), a < 2) else "L7"
    if nm == "double unresolved":
        return "L6"
    return "L7"


def reduced_entry(name, drop):
    """the 2 -> 2 one-loop entry whose row is the pool's without leg `drop` (the soft photon or gluon's reduced
    process), the pure-QCD-Born one for a *_qcdborn pool; None if the catalogue has none"""
    import mg5_pipeline_final as mg
    pdg = [int(x) for i, x in enumerate(pools()[name]["pdg_ids"]) if i != drop]
    cand = sorted(k for k, v in mg.PROCESSES.items() if v.get("kind") == "virt" and k.startswith("v4_")
                  and [int(x) for x in v.get("pdg_ids", [])] == pdg)
    want = [k for k in cand if ("qcdborn" in k) == ("qcdborn" in name)]
    return (want or cand or [None])[0]


def reduce_soft(P, q):
    """momenta of the reduced 2 -> 2 (legs other than q, same sqrt s): the hard finals back to back along the first
    hard final's direction, on shell with their own masses (the soft limit's reduced kinematics, O(lambda) away)"""
    hard = [k for k in (2, 3, 4) if k != q]
    out = np.zeros((len(P), 4, 4))
    out[:, :2] = P[:, :2]
    for n, p in enumerate(P):
        rs = p[0, 0] + p[1, 0]
        ma, mb = (np.sqrt(max(p[k, 0] ** 2 - p[k, 1:] @ p[k, 1:], 0.0)) for k in hard)
        Ea = (rs ** 2 + ma ** 2 - mb ** 2) / (2 * rs)
        pa = np.sqrt(max(Ea ** 2 - ma ** 2, 0.0))
        n3 = p[hard[0], 1:] / np.linalg.norm(p[hard[0], 1:])
        out[n, 2] = [Ea, *(pa * n3)]
        out[n, 3] = [rs - Ea, *(-pa * n3)]
    return out


# ------------------------------------------------------------------------------------------------ predictions (step 1)
def _s(P, i, j):
    return 2 * np.abs(P[:, i, 0] * P[:, j, 0] - (P[:, i, 1:] * P[:, j, 1:]).sum(-1))


def pred_soft(P, q, cc_red, red_legs, CA=3.0):
    """c0's growing part as the gluon q goes soft (Catani-Grazzini hep-ph/0007142, the one-loop soft current's
    interference with the tree, at mu^2 = s_hat): sum over ordered pairs i != j of the reduced Born's coloured legs of
    w_ij (-C_A/2) l_ij^2 / sum w_ij, w_ij = <T_i.T_j>_red s_ij/(s_iq s_jq), l_ij = ln(s_hat s_ij/(s_iq s_jq)); the
    reduced process's own one-loop part is bounded along the direction. cc_red (n, k, k) on red_legs (rows of the
    reduced entry); the pool's leg of reduced row r is r + (r >= q)."""
    sh = _s(P, 0, 1)
    legs = [r + (r >= q) for r in red_legs]
    num = den = 0.0
    for a, i in enumerate(legs):
        for b, j in enumerate(legs):
            if a != b:
                S = _s(P, i, j) / (_s(P, i, q) * _s(P, j, q))
                w = np.asarray(cc_red)[:, a, b] * S
                num = num + w * (-CA / 2) * np.log(sh * S) ** 2
                den = den + w
    return num / den


CF_, CA_, NF_ = 4.0 / 3, 3.0, 5
B0_ = 11.0 / 6 * CA_ - 2.0 / 3 * 0.5 * NF_          # gamma_g = beta_0 (loop_factor.GAM)
CAS_ = {"q": CF_, "g": CA_, "a": 0.0, None: 0.0}
GAM_ = {"q": 1.5 * CF_, "g": B0_, "a": 0.0, None: 0.0}


def pred_regge(P, perm, kinds, Cx, gaps):
    """c0's growing part in MRK / QMRK at mu^2 = s_hat, the one-loop Regge-factorized amplitude (Del Duca-Schmidt
    hep-ph/9810215 eq. (oneloop), its dispersive part, which is all that interferes with the tree: c0 = Re of it in
    units g^2 c_Gamma; constants dropped). Legs: perm = (p3, p4, p5) row legs, kinds their parton kinds, Cx[g] the
    exchanged Casimir of gap g (C_a + C_f + 2 <T_a.T_f>/B from the point's cc, per point). MRK (two gaps):
      sum_g 2 C_x(g) ln(s_hat/|t_g|) y_g - C_1 ln^2(s_hat/|t1|) - C_2 ln^2(s_hat/|t2|) - (C_A/2) ln^2(s_hat/kappa)
      - (C_A/2) ln^2(t1/t2), y_g = ln(s_g/(sqrt|t_g| |k|)), kappa = |k_perp|^2 of the central gluon
    (the impact factors' and the Lipatov vertex's double poles at their own scales; C_x -> N_c reproduces eq.
    (oneloop); a quark beam's impact factor -2 C_F/eps^2 is hep-ph/9711309 eq. (lqver)). Valid for a central gluon;
    None otherwise. QMRK (one gap g): the 2 -> 2 form with the forward cluster as one leg, 2 C_x ln(s_hat/|t_g|)
    ln(s_g/|t_g|) minus each side's double poles at |t_g| (C of the gap-side beam and final on one side, of the beam
    and the cluster's legs on the other), the reading behind H0 (c0 - U_dl -> C_x L_g^2 on 2 -> 2, par:loopr_forward).
    Returns (G, single-log part known): the single logs of eq. (oneloop) (the impact factors' beta_0 and quark terms,
    the L0 term) are added only when both gaps exchange a gluon between gluon or quark legs, else P_b is not set."""
    sh = _s(P, 0, 1)
    a3, a4, a5 = perm
    t1, t2 = _s(P, 0, a3), _s(P, 1, a5)
    lg = lambda x: np.log(sh / x)
    C1, C2 = CAS_[kinds[0]], CAS_[kinds[1]]
    if len(gaps) == 2:   # eq. (oneloop) is for gluon exchange in both gaps and a central gluon
        if kinds[3] != "g" or not (np.allclose(Cx[1], CA_, atol=1e-6) and np.allclose(Cx[2], CA_, atol=1e-6)):
            return None, False
        s1, s2 = _s(P, a3, a4), _s(P, a4, a5)
        kap = P[:, a4, 1] ** 2 + P[:, a4, 2] ** 2
        y1, y2 = np.log(s1 / np.sqrt(t1 * kap)), np.log(s2 / np.sqrt(t2 * kap))
        G = (2 * Cx[1] * lg(t1) * y1 + 2 * Cx[2] * lg(t2) * y2 - C1 * lg(t1) ** 2 - C2 * lg(t2) ** 2
             - CA_ / 2 * lg(kap) ** 2 - CA_ / 2 * np.log(t1 / t2) ** 2)
        glu = np.allclose(Cx[1], CA_, atol=1e-6) and np.allclose(Cx[2], CA_, atol=1e-6) \
            and kinds[0] == kinds[2] and kinds[1] == kinds[4] and kinds[0] in ("q", "g") and kinds[1] in ("q", "g")
        if glu:   # eq. (oneloop)'s single logs: each impact factor's 1/eps pole at |t| (lqver for a quark), the L0 term
            # the 1/eps poles inside (mu^2/-t)^eps: the gluon's -beta_0/2 (vert), the quark's N_c/3 - n_f/3 + 3/(2 N_c)
            sl = {"g": -B0_ / 2, "q": CA_ / 3 - NF_ / 3 + 1.5 / CA_}
            T1, T2 = -t1, -t2                      # eq. (oneloop) in its own signed t (< 0)
            x = T1 / T2
            qq = -(T1 + T2 + kap) / 2              # Re(q_a q_b*)
            L0 = np.log(x) / (1 - x)
            L2 = (np.log(x) - x / 2 + 1 / (2 * x)) / (1 - x) ** 3
            G = (G + sl[kinds[0]] * lg(t1) + sl[kinds[1]] * lg(t2) - B0_ / 2 * (T1 + T2 + 2 * qq) * L0 / T2
                 + (CA_ - NF_) / 3 * kap * (-(2 * T1 * T2 + (T1 + T2 + 2 * kap) * qq) * L2 / T2 ** 3
                                           - qq / (2 * T1 * T2)))
        return G, bool(glu)
    g = gaps[0]
    t, sg = (t1 if g == 1 else t2), sh   # the gap's energy is s_hat: the cluster is one leg of a 2 -> 2
    side = (C1 + CAS_[kinds[2]]) if g == 1 else (C2 + CAS_[kinds[4]])
    other = (C2 + CAS_[kinds[3]] + CAS_[kinds[4]]) if g == 1 else (C1 + CAS_[kinds[2]] + CAS_[kinds[3]])
    G = 2 * Cx[g] * lg(t) * np.log(sg / t) - side / 2 * lg(t) ** 2 - other / 2 * lg(t) ** 2
    return G, False


def pred_forward22(Pr, pdg_red, cc_red, red_legs):
    """a reduced 2 -> 2 in its forward limit (the soft overlaps of L3 / L5): its c0's growth by H0, measured on every
    2 -> 2 side (par:loopr_forward): U_dl of the 2 -> 2 plus C_x ln^2(s/|t_side|) on the side with the smaller |t|,
    C_x = loop_factor.exchange_casimir (C_A, C_F or 0)"""
    import loop_factor as LF
    parts = {}
    LF.loop_factor(Pr, np.broadcast_to(np.asarray(pdg_red), (len(Pr), 4)), cc=cc_red if np.ndim(cc_red) == 3 else None,
                   cc_legs=red_legs, parts=parts)
    sh = _s(Pr, 0, 1)
    t, u = _s(Pr, 0, 2), _s(Pr, 0, 3)
    C = np.where(t < u, LF.exchange_casimir(pdg_red, 2), LF.exchange_casimir(pdg_red, 3))
    return np.broadcast_to(np.asarray(parts.get("dl", 0.0), float), (len(Pr),)) + C * np.log(sh / np.minimum(t, u)) ** 2


def _parent(a, b, initial):
    """the parton kind entering the hard process when legs of kinds a, b become collinear (initial a: a minus b)"""
    if not initial:
        return "g" if {a, b} == {"q"} or (a == b == "g") else "q"
    return {("q", "g"): "q", ("q", "a"): "q", ("q", "q"): "g", ("g", "g"): "g", ("g", "q"): "q"}[(a, b)]


def pred_collinear(P, i, j, ki, kj, initial):
    """c0's growing part as legs i, j become collinear, at mu^2 = s_hat: the one-loop splitting amplitude's
    interference with the tree (Catani-de Florian-Rodrigo 1112.4405 I_C, eqs. sp112gen / ictl; BDKS hep-ph/9903516,
    Kosower-Uwer hep-ph/9903515), renormalized, l = ln(s_hat/s_ij):
      (C_P - C_i - C_j) l^2/2 + l [(C_P + C_i - C_j) ln z_i + (C_P + C_j - C_i) ln z_j] + (gamma_P - gamma_i - gamma_j) l
    with C_P the parent's Casimir, z the energy fractions; the rational terms and the reduced process's one-loop part
    are bounded. Space-like (initial i): strictly factorized for one collinear pair at one loop (1112.4405: the
    violating terms are antihermitian and cancel); crossed z_i -> 1/x, z_j -> -(1-x)/x, x = 1 - E_j/E_i, ln of |z|
    (the crossing is ours)."""
    kP = _parent(ki, kj, initial)
    CP, Ci, Cj = CAS_[kP], CAS_[ki], CAS_[kj]
    l = np.log(_s(P, 0, 1) / _s(P, i, j))
    if initial:
        x = 1 - P[:, j, 0] / P[:, i, 0]
        zi, zj = 1 / x, (1 - x) / x
    else:
        zi = P[:, i, 0] / (P[:, i, 0] + P[:, j, 0])
        zj = 1 - zi
    return ((CP - Ci - Cj) * l ** 2 / 2 + l * ((CP + Ci - Cj) * np.log(np.abs(zi)) + (CP + Cj - Ci) * np.log(np.abs(zj)))
            + (GAM_[kP] - GAM_[ki] - GAM_[kj]) * l)


def pred_constant(P):
    """L3 (soft photon, massless emitters: no one-loop QCD correction to the abelian current): c0 -> c0_red, bounded
    along the direction (L7, no theorem, is guess()'s "zero": P = P_b = 0 for c0 - U itself)"""
    return np.zeros(len(P))


def predict(G, U, lam_sets):
    """(P, P_b) per U: the a and b of G - U over the c sets' series, combined as the measurement is (combine()).
    P_b can differ between c sets (the splitting's ln z, the soft angles), so b is judged on the per-set difference:
    outcome(combine(c0 - U) for b, P_b) with P_b = b(c0 - U) - b(c0 - G), i.e. Delta_b - P_b = combine(c0 - G)'s b"""
    if isinstance(G[0], str):   # "zero": L7
        return (0.0, 0.0), (0.0, 0.0)
    return combine([(l, g - u) for l, g, u in zip(lam_sets, G, U)])


# ------------------------------------------------------------------------------------------------ the read
def combine(sets):
    """sets: [(lambda, y)] per c set. ((a, d), (b, d_b)): the L^2 and L coefficients of the last window (the last
    two decades), averaged over the sets, d = max(the shift from the window one decade wider, the fit error,
    |a(set 1) - a(set 2)|/2), the same for b; None when fewer than 2 c sets settle two windows (case 8) or a set lost
    more than 1/3 of its points (cases 2, 3)"""
    A, B = [], []
    for lam, y in sets:
        lam, y = np.asarray(lam, float), np.asarray(y, float)
        if len(y) == 0 or np.mean(~np.isfinite(y)) > 1 / 3:
            continue
        dec = coeffs(lam, y, full=True)
        if len(dec) < 2:
            continue
        A.append(settle(dec, 0))
        B.append(settle(dec, 1))
    if len(A) < 2:
        return None

    def comb(X):
        v = [x[0] for x in X]
        return float(np.mean(v)), float(max(max(x[1] for x in X), (max(v) - min(v)) / 2))
    return comb(A), comb(B)


def outcome(D, P, Uo=None, controls_ok=True):
    """design rev 3, in its order, on Delta = (a, d) of c0 - U (or (b, d_b) with P = P_b); Uo = (a, d) of U itself:
    'iii' a control or the cc check failed; 'not settled' 3 d >= |P|/2 where P != 0 (step 27's bar) or d >= 0.01 where
    P = 0 (step 26's); 'ii' |Delta| <= 3 d with P = 0; 'iii contradicts P' |Delta| <= 3 d with |P| > 3 d; 'P' |Delta -
    P| <= 3 d with |P| > 3 d (the published term, which U lacks); 'iv' Delta beyond 3 d of the sign opposite to U's own
    present a_inf (U over-subtracts); 'i' otherwise (a term with no source). P None: 'listed' (no prediction)"""
    if not controls_ok:
        return "iii"
    if P is None:
        return "listed"
    a, d = D
    if (P != 0 and 3 * d >= abs(P) / 2) or (P == 0 and d >= SETTLE):
        return "not settled"
    if abs(a) <= 3 * d:
        return "ii" if P == 0 else "iii contradicts P"
    if abs(a - P) <= 3 * d and abs(P) > 3 * d:
        return "P"
    if Uo is not None and abs(Uo[0]) > 3 * Uo[1] and np.sign(a) != np.sign(Uo[0]):
        return "iv"
    return "i"


def rule_q(rows):
    """rule Q on one stratum: rows [(e (4 exponents), a, d)]. Fits a(e) = e^T Q e (Q symmetric, least squares); the
    stratum's claim covers every rate of approach only if no a(e) differs from the fit by more than 3 d and the fit has
    freedom left (dof > 0); else it covers the directions read, and the in-between vectors (components 1, 1.5, 2 on
    the read vectors' support) not yet read are listed to add"""
    E = np.array([r[0] for r in rows], float)
    a = np.array([r[1] for r in rows], float)
    d = np.array([r[2] for r in rows], float)
    ij = [(i, j) for i in range(4) for j in range(i, 4)]
    X = np.stack([E[:, i] * E[:, j] for i, j in ij], 1)
    coef, *_ = np.linalg.lstsq(X, a, rcond=None)
    res = a - X @ coef
    rank = int(np.linalg.matrix_rank(X))
    fail = bool(np.any(np.abs(res) > 3 * d))
    out = {"Q": {f"{i}{j}": float(c) for (i, j), c in zip(ij, coef)}, "dof": len(rows) - rank,
           "res_over_3d_max": float(np.max(np.abs(res) / (3 * d))), "fail": fail,
           "covers": "every rate" if (not fail and len(rows) > rank) else "the directions read"}
    if out["covers"] != "every rate":
        read = {tuple(r[0]) for r in rows}
        sup = {tuple(int(v > 0) for v in r[0]) for r in rows}
        add = set()
        for pat in sup:
            for comb in itertools.product((1.0, 1.5, 2.0), repeat=sum(pat)):
                it = iter(comb)
                v = tuple(float(next(it)) if p else 0.0 for p in pat)
                if v not in read:
                    add.add(v)
        out["add"] = sorted(add)
    return out


def size_depth(a, b, d, L_ev, inside, iqr):
    """the record sent with every (P), (iv) or (i): the term's size |a| L^2 + |b| L at L_deep (the deepest stored
    event inside the stratum's region) against the pool's IQR(V/B); the fraction of the stored events inside the region
    where |a L^2 + b L| exceeds the fit's 3 d"""
    L_ev, inside = np.asarray(L_ev, float), np.asarray(inside, bool)
    if not inside.any():
        return {"L_deep": None, "size": None, "size_over_iqr": None, "frac_events": 0.0}
    Ld = float(L_ev[inside].max())
    size = abs(a) * Ld ** 2 + abs(b) * Ld
    term = np.abs(a * L_ev ** 2 + b * L_ev)
    return {"L_deep": Ld, "size": size, "size_over_iqr": size / iqr,
            "frac_events": float(np.mean(inside & (term > 3 * d)))}


def bk_of_events(p, perm):
    """BK x = (s1, s2, |t1|, |t2|)/s of stored events (n, 5, 4) on one ordering"""
    dot = lambda a, b: a[:, 0] * b[:, 0] - (a[:, 1:] * b[:, 1:]).sum(-1)
    P = p[:, 0] + p[:, 1]
    s = dot(P, P)
    a, b, c = (p[:, k] for k in perm)
    q = lambda u: dot(u, u)
    return np.stack([q(a + b), q(b + c), np.abs(q(p[:, 0] - a)), np.abs(q(p[:, 1] - c))], 1) / s[:, None]


def depth(x, e):
    """(L = ln(1/lambda_event), inside) of events x (n, 4) along a direction of BK vector e: lambda_event = the
    largest of x_k^(1/e_k) over the vanishing components (the least advanced one bounds how far the event is along
    it); inside when the components that stay finite are >= 0.05 (the c range) and lambda_event <= 0.1"""
    e = np.asarray(e, float)
    v = e > 0
    lam = np.max(np.where(v, np.clip(x, 1e-300, None) ** (1 / np.where(v, e, 1)), 0), 1)
    inside = np.all(np.where(v, True, x >= C_RANGE[0]), 1) & (lam <= 0.1)
    return np.log(1 / lam), inside


# ------------------------------------------------------------------------------------------------ step 0 (local)
def step0():
    """step 0's tables: per pool its class, the proc card's coupling orders, whether its Born mixes QCD and EW
    exchanges (QED limit above the minimum the Born's alpha_s power leaves, no pure-QCD-Born generation), the reduced
    2 -> 2 entry of each final that can go soft (gluon: L2, photon: L3), the strata it is read on (the full grid or the
    named ones), and the region rule each term is sized by. The massive-internal-line list (K1's pools, L10) needs the
    loop-diagram sidecars, which are on the sites only (data/diagrams is gitignored and holds no loop sidecar here):
    the controls job reads it."""
    for d in (ROOT, os.path.join(ROOT, "tools")):
        if d not in sys.path:
            sys.path.insert(0, d)
    from nlo_virtual_pipeline import VIRT_PROCESSES as VP
    import re
    out = {}
    for name, e in pools().items():
        pdg = [int(x) for x in e["pdg_ids"]]
        card = (VP.get(e["virt_base"]) or {}).get("mg5")
        qed = re.search(r"QED<=(\d)", card or "")
        k_born = e["alphas_power"] - 1                 # g_s power of the Born amplitude: B ~ alpha_s^k, V one up
        qed_min = 3 - k_born
        mixed = bool(qed) and int(qed.group(1)) > qed_min and "qcdborn" not in name
        soft = {str(i): reduced_entry(name, i) for i in (2, 3, 4) if _ty(pdg[i]) in ("g", "a")}
        cls = pool_class(e)
        out[name] = {"class": cls, "role": e["role"], "pdg": pdg, "m_finals": e["m_finals"], "proc_card": card,
                     "alphas_power": e["alphas_power"], "born_gs_power": k_born, "qed_limit": int(qed.group(1)) if qed
                     else None, "born_mixes_qcd_ew": mixed, "soft_reduced": soft,
                     "read": "out of scope (no Born)" if cls == "loop-induced" else
                     "full grid" if name in FULL_GRID else "named strata L1-L6"}
    assert sum(o["class"] == "loop-induced" for o in out.values()) == 5 and len(out) == 99
    tab = {"pools": out,
           "full_grid": FULL_GRID, "k2_pools": {n: out[n]["soft_reduced"] for n in K2_POOLS},
           "mixed_order": sorted(n for n, o in out.items() if o["born_mixes_qcd_ew"]),
           "missing_reduced": sorted(f"{n}:{k}" for n, o in out.items() for k, r in o["soft_reduced"].items() if r is None),
           "classes": {c: sorted(n for n, o in out.items() if o["class"] == c) for c in sorted({o["class"] for o in out.values()})},
           "region_rule": "along a direction of BK vector e, an event's lambda = max over e_k > 0 of x_k^(1/e_k) (x = BK "
                          "variables over s, per ordering); inside the region when the components with e_k = 0 are "
                          ">= 0.05 and lambda <= 0.1; L = ln(1/lambda); a term is sized at L_deep (the deepest stored "
                          "event inside) and against its fit's 3 d (synth5.depth, size_depth)",
           "not_local": ["the massive-internal-line pool list (K1, L10): the loop sidecars are on the sites (controls job)",
                         "MadLoop's squared split orders per pool (tools/mixed_order_virt_check.py builds its own "
                         "standalones on a site; not run here)"]}
    json.dump(tab, open(os.path.join(DATA, "step28_step0.json"), "w"), indent=1)
    print(json.dumps({"classes": {c: len(v) for c, v in tab["classes"].items()}, "mixed_order": tab["mixed_order"],
                      "missing_reduced": tab["missing_reduced"], "k2": tab["k2_pools"]}))


def _cmat(pdg, cc=None, legs=None):
    """(coloured legs, <T_I.T_J>/B per point or one matrix) from the stored cc or loop_factor's closed form"""
    import loop_factor as LF
    if cc is not None:
        return list(legs), np.asarray(cc)
    col, M = LF.colour_matrix(pdg)
    return col, M[None]


def tt(col, M, i, j):
    """<T_i.T_j>/B (0 for a colourless leg), per point"""
    if i not in col or j not in col:
        return np.zeros(len(M))
    return M[:, col.index(i), col.index(j)]


def guess(d, perm, pdg, P, cc=None, legs=None, cc_red=None, red_legs=None):
    """(G, has_b, rule) of one placed series: c0's predicted growing part for its stratum (pred_*), None where step 1
    found no form evaluable here (L6, an MRK with a non-gluon central emission). cc: the points' own colour-correlated
    Borns (or loop_factor's closed form); cc_red: the reduced entry's, for a soft gluon on a multi-dipole Born"""
    st = stratum(d, perm, pdg)
    t = d["tags"]
    row = lambda slot: slot if slot < 2 else perm[slot - 2]
    fwd_red = d["name"].split("+")[0] in ("forward", "MRK", "QMRK")   # the reduced 2 -> 2 is in its own forward limit
    if st == "L7":
        return "zero", True, st   # no theorem: P = P_b = 0 for c0 - U itself, whatever U holds
    if st == "L3" and not fwd_red:
        return pred_constant(P), True, st
    if st in ("L2", "L3", "L5") and t["soft"]:
        q = row(t["soft"][0])
        red = [x for k, x in enumerate(pdg) if k != q]
        if cc_red is None:   # a reduced Born with one colour structure: its closed form
            try:
                rc, rM = _cmat(red)
            except (ValueError, AssertionError):
                return None, False, st
            cc_red, red_legs = np.broadcast_to(rM, (len(P),) + rM.shape[1:]), rc
        G = pred_soft(P, q, cc_red, red_legs) if st != "L3" else pred_constant(P)
        if fwd_red:   # plus the reduced process's own forward growth, H0 on 2 -> 2 (single logs not predicted)
            G = G + pred_forward22(reduce_soft(P, q), red, cc_red, red_legs)
        return G, not fwd_red, st
    if st == "L1":
        if d["name"] == "QMRK":   # H0 holds for a cluster of fixed shape: its invariants at the gap's |t| rate
            g = t["gaps"][0]
            tg = _s(P, 0, perm[0]) if g == 1 else _s(P, 1, perm[2])
            cl = _s(P, perm[1], perm[2]) if g == 1 else _s(P, perm[0], perm[1])
            r = np.log(cl / tg)
            if abs(r[-1] - r[0]) > 2:
                return None, False, st
        col, M = _cmat(pdg, cc, legs)
        kinds = [_ty(pdg[k]) for k in (0, 1, *perm)]
        C = lambda i: CAS_[_ty(pdg[i])]
        Cx = {1: C(0) + C(perm[0]) + 2 * tt(col, M, 0, perm[0]), 2: C(1) + C(perm[2]) + 2 * tt(col, M, 1, perm[2])}
        G, b = pred_regge(P, perm, kinds, Cx, t["gaps"])
        return G, b, st
    if st == "L4":
        a, b = t["coll"][0]
        i, j = row(a), row(b)
        return pred_collinear(P, i, j, _ty(pdg[i]), _ty(pdg[j]), a < 2), True, st
    return None, False, st


def u_parts(pdg, P, cc=None, legs=None):
    """each U of U_READ on the points, with its parts (local: loop_factor needs no evaluator)"""
    from loop_factor import loop_factor
    out = {}
    for tag, kw in U_READ:
        parts = {}
        loop_factor(P, np.broadcast_to(np.asarray(pdg), (len(P), len(pdg))), cc=cc, cc_legs=legs, parts=parts, **kw)
        out[tag] = sum(np.broadcast_to(np.asarray(x, float), (len(P),)) for x in parts.values()) if parts \
            else np.zeros(len(P))
    return out


def local_predictions(name, sqrts=1e3):
    """P and P_b per direction, ordering and U on a pool whose Born has one colour structure (loop_factor's closed
    form: no cc needed), from the placed momenta alone: the frozen numbers of step28_pred.json for those pools"""
    e = pools()[name]
    pdg = [int(x) for x in e["pdg_ids"]]
    dd = load_directions()
    out = []
    for perm in orderings(pdg):
        m_slot = [e["m_finals"][k - 2] / sqrts for k in perm]
        for di, d in enumerate(directions_for(m_slot, dd)):
            pl = [place(sd, perm, e["m_finals"], sqrts) for sd in d["sets"]]
            if any(len(x[0]) < 12 for x in pl):
                continue
            Gs = [guess(d, perm, pdg, x[1]) for x in pl]
            if Gs[0][0] is None:
                out.append({"dir": d["bk"], "perm": list(perm), "stratum": Gs[0][2], "P": None})
                continue
            Us = [u_parts(pdg, x[1]) for x in pl]
            rec = {"dir": d["bk"], "name": d["name"], "perm": list(perm), "stratum": Gs[0][2]}
            for tag, _ in U_READ:
                r = predict([g[0] for g in Gs], [u[tag] for u in Us], [x[0] for x in pl])
                if r:
                    rec[tag] = {"P": round(r[0][0], 4), "dP": round(r[0][1], 4),
                                **({"P_b": round(r[1][0], 3), "dP_b": round(r[1][1], 3)} if Gs[0][1] else {})}
            out.append(rec)
    return out


# ------------------------------------------------------------------------------------------------ step 3: the controls job
CLASS_TIMING = ["v4_epem_ccxg_nlo", "v4_bbx_zzz_nlo", "v4_bbx_aag_nlo", "v4_bg_abg_nlo", "v4_bg_bgg_nlo"]


def _pool_file(name, role):
    import datagen
    from analysis.common.readers import find_pool
    d = datagen.train_cache_dir() if role == "train" else datagen.frozen_dir()
    return find_pool(name, None, role=role, data_dir=d, any_window=True)


def _label(name, P, prep=None, legs=None):
    from analysis.loop_r.forward_synth import label_points
    pdg = [int(x) for x in pools()[name]["pdg_ids"]] if name in pools() else None
    if pdg is None:
        import mg5_pipeline_final as mg
        pdg = [int(x) for x in mg.PROCESSES[name]["pdg_ids"]]
    r, born = label_points(name, pdg, P, prep, legs, us=U_READ)
    r["born"] = np.asarray(born, float).tolist()
    r["p"] = np.asarray(P).round(12).tolist()
    return r


def controls():
    """step 3 (one CC CPU job): K1-K4, the reach depths, the Born minima, time per point on one pool per class, the
    backends' disk; every item in try/except, keyed by pool (case 9). Prints SYNTH5C <json>."""
    import subprocess
    import time
    import traceback
    for d in (ROOT, os.path.join(ROOT, "tools")):
        if d not in sys.path:
            sys.path.insert(0, d)
    import datagen
    import colour_born as CB
    from experiment import AmplitudeExperiment as E
    out = {"commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
           "pools": {}, "K1": {}, "K2": {}, "K3": {}, "K4": {}, "timing": {}}
    dd = load_directions()
    P0 = pools()
    for name, e in P0.items():
        o = out["pools"][name] = {}
        try:   # backend disk and presence (case 6)
            sa = datagen._virt_standalone_dir(name)
            o["backend"] = sa
            o["backend_present"] = os.path.isdir(sa)
            if o["backend_present"]:
                o["backend_du_kb"] = int(subprocess.run(["du", "-sk", sa], capture_output=True, text=True).stdout.split()[0])
        except Exception:
            o["backend_error"] = traceback.format_exc()[-400:]
        if e.get("loopind"):
            o["skip"] = "loop-induced: no Born"
            continue
        try:   # the loop sidecar: massive lines (K1's pools have none; L10's list)
            import glob
            g = glob.glob(os.path.join(ROOT, "data", "diagrams", f"{e['virt_base']}*.diagrams.json"))
            if g:
                from diagram_graphs import _phys_mass
                sub = json.load(open(g[0]))["subprocesses"][0]
                mass = {abs(int(ed["pdg"])) for dg in sub["diagrams"] for ed in dg["edges"]
                        if not ed.get("external") and abs(int(ed["pdg"])) != 5 and _phys_mass(abs(int(ed["pdg"]))) > 0}
                loopm = {abs(int(ed["pdg"])) for dg in sub["diagrams"] for ed in dg["edges"]
                         if ed.get("in_loop") and abs(int(ed["pdg"])) != 5 and _phys_mass(abs(int(ed["pdg"]))) > 0}
                o["sidecar"], o["massive_internal"], o["massive_in_loop"] = g[0], sorted(mass), sorted(loopm)
            else:
                o["sidecar"] = None
        except Exception:
            o["sidecar_error"] = traceback.format_exc()[-400:]
        pdg = [int(x) for x in e["pdg_ids"]]
        try:   # stored events: Born minimum over median, reach depth per direction and ordering
            reach, bmin = {}, []
            for role in ("train", "test"):
                f = _pool_file(name, role)
                if not f:
                    continue
                a = np.asarray(np.load(f, mmap_mode="r")[:20000], np.float64)
                p = a[:, :20].reshape(-1, 5, 4)
                bf = f[:-4] + ".born.npy"
                if os.path.exists(bf):
                    b = np.asarray(np.load(bf, mmap_mode="r")[:len(a)], np.float64)
                    bmin.append(float(np.min(np.abs(b)) / np.median(np.abs(b))))
                    o.setdefault("iqr_vb", {})[role] = float(np.subtract(*np.percentile(a[:, -1] / b, [75, 25])))
                for pi, perm in enumerate(orderings(pdg)):
                    x = bk_of_events(p, perm)
                    for di, dr in enumerate(dd["directions"]):
                        L, ins = depth(x, dr["bk"])
                        if ins.any():
                            k = f"{di}:{pi}"
                            r = reach.setdefault(k, [0, 0.0])
                            r[0] += int(ins.sum())
                            r[1] = max(r[1], float(L[ins].max()))
            o["reach"], o["born_min_over_median"] = reach, (min(bmin) if bmin else None)
        except Exception:
            o["reach_error"] = traceback.format_exc()[-400:]
        try:   # K3 (5 pool events against the sidecar) and the Born minimizer (Nelder-Mead over the BK logs, 1 TeV)
            f = _pool_file(name, "test") or _pool_file(name, "train")
            legs, ccp = E._cc_born_of_pool(f, 5)
            prep = CB.setup(name)
            if ccp is not None:
                pp = np.asarray(np.load(f, mmap_mode="r")[:5, :20], np.float64).reshape(-1, 5, 4)
                out["K3"][name] = max(float(np.abs(CB.colour_correlations(*prep[:3], pp[i])[0] - ccp[i]).max())
                                      for i in range(5))
            o["born_minimizer"] = born_minimum(prep, e["m_finals"])
        except Exception:
            o["k3_error"] = traceback.format_exc()[-400:]
    # K1: pools with no massive line at all (sidecar) and massless finals: one configuration, sqrt s 1 -> 100 TeV
    k1 = [n for n, o in out["pools"].items() if o.get("sidecar") and not o.get("massive_internal")
          and not any(P0[n]["m_finals"])]
    out["K1_pools"] = k1
    x = [mp.mpf(v) for v in (0.3, 0.25, 0.2, 0.0)]
    x[3] = mid(band(x, 3, (0, 0, 0)))
    q = np.array([[float(v) for v in r] for r in momenta(x, (0, 0, 0))])
    for n in k1:
        try:
            rs = np.array([1e3, 3e3, 1e4, 3e4, 1e5])
            r = _label(n, q[None] * rs[:, None, None])
            c0 = np.array(r["c0"], float)
            out["K1"][n] = {"c0": c0.tolist(), "spread_rel": float(np.ptp(c0) / abs(np.mean(c0))),
                            "pass": bool(np.ptp(c0) / abs(np.mean(c0)) <= 1e-6)}
        except Exception:
            out["K1"][n] = {"error": traceback.format_exc()[-600:]}
    # K2: a soft photon (L3): c0 -> the reduced entry's c0 on the reduced points
    soft = [d for d in dd["directions"] if d["name"] == "soft"][:2]
    for n in K2_POOLS:
        e = P0[n]
        pdg = [int(v) for v in e["pdg_ids"]]
        for perm in orderings(pdg):
            for d in soft:
                k = perm[d["tags"]["soft"][0] - 2]
                if pdg[k] != 22:
                    continue
                red = reduced_entry(n, k)
                try:
                    rec = []
                    for sd in d["sets"]:
                        lam, P, _ = place(sd, perm, e["m_finals"], 1e3)
                        r, rr = _label(n, P), _label(red, reduce_soft(P, k))
                        D = np.abs(np.array(r["c0"], float) - np.array(rr["c0"], float))
                        rec.append({"lam": lam.tolist(), "c0": r["c0"], "c0_red": rr["c0"], "d_last": float(D[-1]),
                                    "slope": slope(lam, D)})
                    ok = all(x["d_last"] < 1e-3 and abs(x["slope"] - 1) < 0.3 for x in rec)
                    out["K2"][f"{n}:{d['bk']}:{list(perm)}"] = {"reduced": red, "sets": rec, "pass": bool(ok)}
                except Exception:
                    out["K2"][f"{n}:{d['bk']}:{list(perm)}"] = {"error": traceback.format_exc()[-600:]}
    # K4: b b~ -> gamma g on step 26's forward points, a soft photon added (x = 1e-5): a_inf(c0 - U_dl) as step 26
    try:
        out["K4"] = k4()
    except Exception:
        out["K4"] = {"error": traceback.format_exc()[-600:]}
    # time per point, one pool per class (backend build timed apart)
    d0 = next(d for d in dd["directions"] if d["name"] == "soft")
    for n in CLASS_TIMING:
        try:
            e = P0[n]
            t0 = time.time()
            datagen.ensure_virt_backend(n)
            t1 = time.time()
            lam, P, _ = place(d0["sets"][0], orderings(e["pdg_ids"])[0], e["m_finals"], 1e3)
            r = _label(n, P)
            out["timing"][n] = {"build_s": t1 - t0, "label_s": time.time() - t1, "n": len(P),
                                "s_per_point": (time.time() - t1) / len(P), "n_bad": r["n_bad"]}
        except Exception:
            out["timing"][n] = {"error": traceback.format_exc()[-600:]}
    return out


def born_minimum(prep, m_finals, sqrts=1e3, n_start=5, seed=3):
    """L11: min of B/median(B) over the BK variables at fixed sqrt s (Nelder-Mead on log x and the azimuth sign, from
    n_start physical starts; median over 300 random physical points): (min ratio, its x)"""
    import colour_born as CB
    from scipy.optimize import minimize
    rng = np.random.default_rng(seed)
    m = [v / sqrts for v in m_finals]

    def born(lx, sign=1):
        x = [mp.mpf(float(np.exp(v))) for v in lx]
        q = momenta(x, m, sign)
        if q is None:
            return None
        P = np.array([[float(v) * sqrts for v in r] for r in q])
        return float(CB.colour_correlations(*prep[:3], P)[2])
    pts = []
    while len(pts) < 300:
        lx = np.log(np.exp(rng.uniform(np.log(1e-3), 0, 4)))
        b = born(lx)
        if b is not None and b > 0:
            pts.append((lx, b))
    med = float(np.median([b for _, b in pts]))
    best = (np.inf, None)
    for lx, _ in pts[:n_start]:
        f = lambda v: (np.log(born(v) / med) if (born(v) or 0) > 0 else 50.0)
        r = minimize(f, lx, method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-4})
        if r.fun < best[0]:
            best = (float(r.fun), np.exp(r.x).tolist())
    return {"min_over_median": float(np.exp(best[0])), "x": best[1]}


def k4():
    """K4: b b~ -> gamma g -> (gamma g) + a soft photon (x_gamma = 1e-5, along y): the 2 -> 3 c0 - U_dl's a_inf on
    step 26's forward grid against step 26's own read of v4_bbx_ag_nlo (data/forward_synth_all.json), within 3 d"""
    from analysis.loop_r.forward_synth import events, V, a_inf
    ref = json.load(open(os.path.join(DATA, "forward_synth_all.json")))
    out = {}
    rs = 1e3
    for side in "tu":
        p22, v = events(rs, side, 0.0, 0.0, V)
        k = 1e-5 * rs / 2 * np.array([1.0, 0.0, 1.0, 0.0])
        Q = p22[0, 0] + p22[0, 1] - k
        M = np.sqrt(Q[0] ** 2 - Q[1:] @ Q[1:])
        pr, _ = events(M, side, 0.0, 0.0, V)          # the hard pair in Q's rest frame, then boosted along Q
        bvec = Q[1:] / Q[0]
        g = 1 / np.sqrt(1 - bvec @ bvec)

        def boost(p):
            bp = p[..., 1:] @ bvec
            E = g * (p[..., 0] + bp)
            sp = p[..., 1:] + ((g - 1) * bp / (bvec @ bvec) + g * p[..., 0])[..., None] * bvec
            return np.concatenate([E[..., None], sp], -1)
        P = np.zeros((len(v), 5, 4))
        P[:, :2] = p22[:, :2]
        P[:, 2], P[:, 4] = boost(pr[:, 2]), boost(pr[:, 3])   # hard photon leg 2, gluon leg 4, soft photon leg 3
        P[:, 3] = k
        r = _label("v4_bbx_aag_nlo", P)
        y = np.array(r["c0"], float) - np.array(r["Urun.dl"], float)
        q = a_inf(v, y)
        R = ref[f"v4_bbx_ag_nlo:{side}"]["1000"]
        q0 = a_inf(np.array(R["v"]), np.array(R["c0"], float) - np.array(R["Urun.dl"], float))
        out[side] = {"a_inf": q[0], "d": q[1], "ref_a_inf": q0[0], "ref_d": q0[1],
                     "pass": bool(abs(q[0] - q0[0]) <= 3 * max(q[1], q0[1]))}
    return out


SITE = r'''
import json
from analysis.loop_r.synth5 import controls
print("SYNTH5C " + json.dumps(controls()))
'''


def selftest():
    # kinematics: conservation, on shell, invariants on target (massless and massive)
    for m in ((0, 0, 0), (0.0912, 0.0912, 0.0912), (0, 0.0804, 0)):
        x = [mp.mpf(v) for v in (0.3, 0.25, 0.2, 0.0)]
        b = band(x, 3, m)
        x[3] = mid(b)
        q = momenta(x, m)
        assert q is not None
        tot = [q[0][k] + q[1][k] - q[2][k] - q[3][k] - q[4][k] for k in range(4)]
        assert max(abs(v) for v in tot) < 1e-30
        for k, mk in zip((2, 3, 4), m):
            assert abs(mdot(q[k], q[k]) - mp.mpf(mk) ** 2) < 1e-15
        s1 = mdot([q[2][k] + q[3][k] for k in range(4)], [q[2][k] + q[3][k] for k in range(4)])
        t1 = mdot([q[0][k] - q[2][k] for k in range(4)], [q[0][k] - q[2][k] for k in range(4)])
        assert abs(s1 - x[0]) < 1e-15 and abs(-t1 - x[2]) < 1e-15
        assert b[1] == 1 or momenta(x[:3] + [b[1] * (1 + mp.mpf(1e-6))], m) is None   # outside the band: unphysical
    # a placed series: invariants on target in float, momentum conserved
    sd = {"free": 3, "e3": [1, 1, 2], "c": [0.3, 0.4, 0.2], "sign": 1}
    lam, P, X = place(sd, (2, 3, 4), [0, 0, 0], 1e3)
    assert len(lam) == len(LAM) and np.allclose(P[:, 0] + P[:, 1], P[:, 2:].sum(1), atol=1e-9)
    assert np.allclose(_s(P, 2, 3) / 1e6, X[:, 0], rtol=1e-3)
    # names on hand-built directions
    nm = lambda free, e3, c=(0.3, 0.3, 0.3): name_of(series(free, e3, c))[0]
    assert nm(0, (1, 0, 0)) == "soft" and nm(3, (1, 1, 2)) == "MRK" and nm(0, (0, 0, 1)) == "if collinear"
    assert nm(0, (1, 1, 1)) == "forward+soft"
    for d in load_directions()["directions"]:   # the stored names come back from their own c sets
        if d["name"] in ("ff collinear", "QMRK"):
            sd = d["sets"][0]
            assert name_of(series(sd["free"], sd["e3"], sd["c"]), sd["sign"])[0] == d["name"]
    # the read and the outcome rule, one case each
    Lr = np.log(1 / LAM)
    r = combine([(LAM, 0.5 * Lr ** 2 - 2 * Lr + 1), (LAM, 0.5 * Lr ** 2 - 2 * Lr + 3)])
    assert abs(r[0][0] - 0.5) < 1e-9 and r[0][1] < 1e-8 and abs(r[1][0] + 2) < 1e-8
    assert combine([(LAM, Lr ** 2)]) is None   # one c set: not read (case 8)
    assert outcome((0.1, 0.01), 0, controls_ok=False) == "iii"
    assert outcome((0.1, 0.05), 0.0) == "not settled" and outcome((0.5, 0.2), 1.0) == "not settled"
    assert outcome((0.005, 0.003), 0.0) == "ii" and outcome((0.01, 0.05), 3.0) == "iii contradicts P"
    assert outcome((1.33, 0.005), 4 / 3) == "P"
    assert outcome((0.5, 0.005), 0.0, (-0.7, 0.01)) == "iv" and outcome((0.5, 0.005), 0.0, (0.7, 0.01)) == "i"
    assert outcome((0.5, 0.005), None) == "listed"
    # rule Q: an exact quadratic form passes with freedom left, a broken one asks for in-between vectors
    Q = np.diag([1.0, 2.0, 0.5, 0.25])
    rows = [(e, float(np.array(e) @ Q @ np.array(e)), 0.01) for e in
            ([1, 0, 0, 0], [2, 0, 0, 0], [0, 1, 0, 0], [0, 2, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 2, 2],
             [0, 0, 1, 2], [0, 0, 2, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 2, 2], [2, 1, 0, 0])]
    assert rule_q(rows)["covers"] == "every rate"
    rows[0] = (rows[0][0], rows[0][1] + 1.0, 0.01)
    rq = rule_q(rows)
    assert rq["fail"] and rq["add"]
    sz = size_depth(0.5, 1.0, 0.01, [1, 5, 10], [False, True, True], 2.0)
    assert sz["L_deep"] == 10 and abs(sz["size"] - 60) < 1e-9 and abs(sz["frac_events"] - 2 / 3) < 1e-9
    # predictions: the soft current on q q~ g equals U_amp's soft term plus U_dl's difference (P = 0, step 4's form);
    # a time-like q || g carries the I-operator's colour (P = 0); an initial-collinear q -> q g likewise
    D = {tuple(d["bk"]): d for d in load_directions()["directions"]}
    for bk, pdg, want in (((0, 1, 0, 1), [5, -5, 22, 22, 21], "L2"), ((0, 1, 0, 1), [5, -5, 21, 22, 22], "L3"),
                          ((1, 0, 0, 0), [5, -5, 21, 5, 22], "L4"), ((1, 0, 0, 0), [5, -5, 22, 23, 21], "L7"),
                          ((1, 1, 2, 2), [5, -5, 5, 21, -5], "L1")):
        d = D[tuple(float(v) for v in bk)]
        assert stratum(d, (2, 3, 4), pdg) == want, (bk, stratum(d, (2, 3, 4), pdg), want)
    d = D[(0.0, 1.0, 0.0, 1.0)]   # soft gluon on q q~ -> gamma gamma g: P = 0 under U with its soft term
    pdg = [5, -5, 22, 22, 21]
    pl = [place(sd, (2, 3, 4), [0, 0, 0], 1e3) for sd in d["sets"]]
    G = [guess(d, (2, 3, 4), pdg, x[1])[0] for x in pl]
    U = [u_parts(pdg, x[1])["Urun"] for x in pl]
    r = predict(G, U, [x[0] for x in pl])
    assert abs(r[0][0]) < 1e-3, r
    print("SELFTEST DONE")


# ------------------------------------------------------------------------------------------------ step 1's record
LIT = {
    "completeness": {
        "poles": "Catani hep-ph/9802439 eq. (ff1loop)/(iee): the one-loop poles of any amplitude are I^(1)'s ('The "
                 "coefficients of these poles are universal', stated with KST hep-ph/9305239, Giele-Glover, "
                 "Catani-Seymour; KST computed every 2 -> 2 and assumed process independence). Becher-Neubert arXiv:0901.0722 "
                 "and Gardi-Magnea arXiv:0901.1091: the dipole formula for the poles at any order, a conjecture; corrections "
                 "allowed from three loops as functions of conformal cross ratios; Almelid-Duhr-Gardi arXiv:1507.00047 found "
                 "them at three loops (a constant for three partons, weight-5 functions of cross ratios for four or more).",
        "finite_remainder": "no paper claims a complete list of the kinematic limits of the one-loop finite remainder "
                            "(searched: Agarwal et al. arXiv:2112.07099 for 'complete list', 'all kinematic limits', "
                            "'classification', 'finite remainder'; every abstract and introduction fetched; "
                            "Czakon-Sapeta arXiv:2204.11801 lists only which soft and collinear limits are known). Each "
                            "factorization theorem covers its own limit at leading power. The completeness argument is "
                            "ours (design C2): poles exact, remainder of weight <= 2, so at most L^2 along power-like "
                            "directions, and a growing term needs a degenerating ratio, a Born zero or a Landau singularity."},
    "per_limit": {
        "L1": {"one_loop": "Del Duca-Schmidt hep-ph/9810215 eq. (oneloop) (2 -> 3 MRK, gluon exchange, dispersive part; "
                           "impact factors eq. (vert), quark hep-ph/9711309 eq. (lqver), Lipatov vertex eq. (looplip)); "
                           "only the [8a,8a] part interferes with the tree at one loop (arXiv:2412.20578; our reading); "
                           "reggeized quark: Fadin-Sherman 1976-77, Bogdan-Fadin hep-ph/0601117, one-loop quark "
                           "trajectory hep-ph/0201240 eq. (delt) = the gluon's with C_A -> C_F",
               "P": "pred_regge: MRK from eq. (oneloop) with C_x per gap from the point's cc (gluon exchange in both gaps "
                    "and a central gluon only; else not set); QMRK by H0 (c0 - U_dl -> C_x L_g^2) where the forward "
                    "cluster keeps its shape (its invariants at the gap's |t| rate), else not set",
               "P_b": "eq. (oneloop)'s single logs where both gaps exchange gluons between gluon or quark legs; else listed",
               "two_loop": "two-loop trajectories: gluon Fadin-Fiore-Kotsky hep-ph/9605357 (also arXiv:2412.20578 eq. (alg)), "
                           "quark hep-ph/0201240; Regge factorization breaks at NNLL from two loops: Del Duca-Glover "
                           "hep-ph/0109028 eq. (2loopviol) (3 pi^2/eps^2 (N^2+1)/N^2, 'the exchange of three or more "
                           "reggeized gluons'), Del Duca-Falcioni-Magnea-Vernazza arXiv:1311.0304 eq. (rest): pi^2/(4 eps^2) "
                           "(1 - 3/N^2) qq, -3 pi^2/(2 eps^2) gg, -pi^2/(4 eps^2) qg, no single poles; Caron-Huot-Gardi-"
                           "Vernazza arXiv:1701.05241 (three-loop Regge cut); two-loop Lipatov vertex arXiv:2412.20578, the one-loop "
                           "vertex to O(eps^2) Fadin-Fucilla-Papa arXiv:2302.09868"},
        "L2": {"one_loop": "Catani-Grazzini hep-ph/0007142 eq. (1loopcolcor), any number of massless hard partons; the "
                           "f_abc three-parton term vanishes in the helicity-summed interference with pure-QCD trees "
                           "(Catani-Cieri arXiv:2108.13309 eq. (ft3ex)); it survives with colourless legs (an EW Born): a "
                           "pi x single log, not an L^2; massive emitters Bierenbaum-Czakon-Mitov arXiv:1107.4384",
               "P": "pred_soft (U_dl's own pairs subtracted through U): expected 0 on the 3-coloured pools under the U "
                    "that carries the soft term, the multi-dipole C-G form on the 9 others",
               "P_b": "the same form's single logs (the soft current has no single pole of its own); the three-parton "
                      "term not included (pure-QCD trees: 0; EW Borns: listed)",
               "two_loop": "two-loop soft current: Badger-Glover hep-ph/0405236, Li-Zhu arXiv:1309.4391, Duhr-Gehrmann "
                           "arXiv:1309.4393 (two hard partons); Dixon-Herrmann-Yan-Zhu arXiv:1912.09370 for n partons with tripole "
                           "terms; soft and collinear to an incoming parton: the factorization-violating terms 'cancel "
                           "after summing over colors'"},
        "L3": {"one_loop": "the abelian soft current has no one-loop QCD correction for massless emitters (control K2)",
               "P": "0; on a soft photon whose reduced 2 -> 2 is itself forward, H0 of the reduced process "
                    "(pred_forward22)", "P_b": "0 (not set on the forward overlaps)",
               "two_loop": "the same (abelian, massless emitters)"},
        "L4": {"one_loop": "time-like: Kosower-Uwer hep-ph/9903515, Bern-Del Duca-Kilgore-Schmidt hep-ph/9903516; colour "
                           "dressed: Catani-de Florian-Rodrigo arXiv:1112.4405 (I_C, eqs. sp112gen / ictl), all orders "
                           "Kosower hep-ph/9901201; space-like, one collinear pair: strictly factorized at one loop "
                           "(arXiv:1112.4405: the violating terms are antihermitian and cancel)",
               "P": "pred_collinear: (C_P - C_i - C_j)/2 = <T_i.T_j>, U_dl's own coefficient, so 0",
               "P_b": "pred_collinear's l [(C_P + C_i - C_j) ln z_i + (C_P + C_j - C_i) ln z_j] + (gamma_P - gamma_i - "
                      "gamma_j) l against U's; space-like by our crossing z -> 1/x, -(1-x)/x",
               "two_loop": "two-loop splitting: Bern-Dixon-Kosower hep-ph/0404293 (g -> gg), Badger-Glover "
                           "hep-ph/0405236 (all); space-like: strict factorization fails in the amplitude at two loops "
                           "and in the squared amplitude from two loops with >= 5 partons (arXiv:1112.4405, Delta_P^(2) ~ "
                           "f_abc T_i T_j T_k); Forshaw-Seymour-Siodmok arXiv:1206.6363 (pure QCD three loops, beyond QCD two)"},
        "L5": {"one_loop": "C-G holds at every angle; the soft-collinear and soft-central-in-MRK overlaps",
               "P": "pred_soft, plus H0 of the reduced 2 -> 2 where it is forward; the Regge form checked against it "
                    "on MRK+soft", "P_b": "pred_soft's where the reduced is not forward; else listed",
               "two_loop": "as L2 and L1"},
        "L6": {"one_loop": "double soft gg and q q~ at one loop: Zhu arXiv:2009.08919, Catani-Cieri arXiv:2108.13309, "
                           "Czakon-Eschment-Schellenberger arXiv:2211.06465; triple collinear: Czakon-Sapeta arXiv:2204.11801 (all "
                           "five), Catani-de Florian-Rodrigo hep-ph/0312067, Badger-Buciuni-Peraro arXiv:1507.05070",
               "P": "not set: the forms exist but are not coded here; only (ii) or not, said so. Double soft is not "
                    "reachable at fixed sqrt s >> M_V with three finals; the double initial-collinear limit of "
                    "u d~ -> g g W+ exists only with the W mass (mass-only directions)",
               "P_b": "not set",
               "two_loop": "two-loop triple collinear: partial (Czakon-Sapeta arXiv:2204.11801 lists what is known)"},
        "L7": {"one_loop": "no theorem", "P": "0 (a nonzero read is (i) by construction)", "P_b": "0",
               "two_loop": "none"},
        "L8": {"one_loop": "massless: scale invariance (K1); colourless massive finals: no collinear singularity",
               "P": "0", "P_b": "listed (a closed top loop gives at most ln(s/m_t^2))", "two_loop": "-"},
        "L9": {"one_loop": "threshold: Catani-Dittmaier-Trocsanyi hep-ph/0011222 eq. (iee) (the Coulomb pi^2/(2 v) "
                           "T_j.T_k inside I_m, 'the imaginary part ... is the corresponding Coulomb phase'); Beneke-"
                           "Falgari-Schwinn arXiv:0907.1443 speak of cross sections only: no paper read states that the "
                           "Coulomb term is the only beta -> 0 singularity of 2 Re <M0|M1> (our reading: the soft "
                           "term is regular, the i pi/(eps v) phase drops out of 2 Re). Sudakov: Mitov-Moch "
                           "hep-ph/0612149 eq. (Mm-M0), M_m = prod_legs (Z^(m|0))^(1/2) M_0, Z^(1)_[q] = C_F {2/eps^2 + "
                           "(2 L + 1)/eps + L^2 + L + 4 + zeta_2} in alpha_s/4pi: 2 Re <M0|M1> gains C_F (L^2 + L) "
                           "(alpha_s/2pi) for a heavy pair, L = ln(mu^2/m^2)",
               "P": "Coulomb: A' = 0 (U's 1/beta complete); Sudakov: 0 against U_S = C_F ln^2(s/m_t^2)",
               "P_b": "Sudakov: C_F from Z^(1), plus closed top loops (Z_[g]^(1) = n_h(-2/(3 eps) - (2/3) L) on a gluon "
                      "leg, and the s-channel gluon's top loop, outside massification): not set, b listed",
               "two_loop": "threshold: Beneke-Czakon-Falgari-Mitov-Schwinn arXiv:0911.5166 (NNLO cross section, 1/beta^2 "
                           "Coulomb); massification at two loops: Mitov-Moch eq. (Zfactor-2loop) without closed heavy "
                           "loops, Becher-Melnikov arXiv:0704.3582 the heavy-loop soft function; massive IR poles: Becher-"
                           "Neubert arXiv:0904.1021, Ferroglia-Neubert-Pecjak-Yang arXiv:0907.4791 (three-parton terms from two loops)"},
        "L10": {"one_loop": "Landau equations of the loop's triangles and boxes (desk step)", "P": "listed per crossing",
                "P_b": "-", "two_loop": "-"},
        "L11": {"one_loop": "none: V vanishing with B is the expectation", "P": "p = 0", "P_b": "-",
                "two_loop": "-"}},
    "two_loop_poles": "Catani hep-ph/9802439 eq. (iop2loop): I^(2) with H^(2) = O(1/eps), 'we cannot give an explicit "
                      "expression for H^(2) that is valid for any QCD amplitude'; Aybat-Dixon-Sterman hep-ph/0607309: "
                      "the two-loop soft anomalous dimension is proportional to the one-loop one; the dipole formula is "
                      "exact at two loops for massless partons (first correction three loops)",
    "notes": "texts read from arXiv TeX sources (scratchpad p/src_*); equation names are the TeX \\label names; "
             "readings marked 'ours' are inferences, not quotes"}


def write_pred():
    """data/step28_pred.json: per stratum the published term, its completeness claim, P and P_b (the rule and the
    function of this file that evaluates it on the stored points against each U), the two-loop record; and the numbers
    on the pools whose Born has one colour structure (loop_factor's closed form), placed at sqrt s = 1 TeV"""
    import subprocess
    pred = {"design": "analysis/loop_r/design_step28.txt rev 3 (design reviewed 2026-12-20: PASS)",
            "frozen_with": "analysis/loop_r/synth5.py at the same commit (guess, pred_soft, pred_regge, pred_collinear, "
                           "pred_forward22, predict, outcome); P is never edited after step 3",
            "U": [t for t, _ in U_READ], **LIT,
            "local": {n: local_predictions(n) for n in ("v4_bbx_aag_nlo", "v4_epem_ccxg_nlo")},
            "directions_file": os.path.relpath(DIRS, ROOT),
            "parent_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                            cwd=ROOT).stdout.strip()}
    json.dump(pred, open(PRED, "w"), indent=1)
    print(json.dumps({n: len(v) for n, v in pred["local"].items()}))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "count":
        count()
    elif cmd == "step0":
        step0()
    elif cmd == "selftest":
        selftest()
    elif cmd == "pred":
        write_pred()
    elif cmd == "controls":   # step 3: SITE_PYTHON_ITEM=loop_r ... controls (submits, then reads on the next call)
        from analysis.common.readers import site_python
        d = site_python(SITE, [], "SYNTH5C", job=True, timeout=600, job_timeout=21600)
        json.dump(d, open(os.path.join(DATA, "step28_controls.json"), "w"), indent=1)
        print(json.dumps({k: d[k] for k in ("commit", "K1", "K3", "K4", "timing")}))
    else:
        sys.exit(__doc__)
