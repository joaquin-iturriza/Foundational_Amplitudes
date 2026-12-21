"""loop_r step 28 (design analysis/loop_r/design_step28.txt rev 5, both FIXes of 2026-12-21 on rev 4): is the list of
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
10^-3 ... 10^-6 (18 points), on to 10^-9 on massive pools at 100 TeV (LAM_DEEP, rev 4). Massive pools: the same
directions and c, the band re-solved with the masses, the series cut at the first unphysical lambda, at sqrt s = 1,
10, 100 TeV, plus the mass-only directions (count() enumerates them for every massive pool before the freeze);
a direction is kept only if both c sets settle (stability <= 0.05).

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
    SITE_PYTHON_ITEM=loop_r python3 analysis/loop_r/synth5.py controls <pool|K4> ...   # the keys a first call skipped,
                                                                                    # merged into the same file
    python3 analysis/loop_r/synth5.py pred       # P -> data/step28_pred.json with its hashes (refused once frozen)
    python3 analysis/loop_r/synth5.py pred --refreeze "<rev>"   # the explicit, recorded re-freeze (rev 5)
    python3 analysis/loop_r/synth5.py mov_points  # the split-order job's placed points -> data/step28_mov_points/
    SITE_PYTHON_ITEM=loop_r python3 analysis/loop_r/synth5.py mov_read   # its output, read per squared split order
"""
import contextlib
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
# massive pools at 100 TeV (rev 4, gap 1a): M_W^2/s = 6.4e-7 is below 1e-6, so the series goes on to 1e-9 (33 points),
# the 2 -> 2 precedent being forward_synth's V_MASSIVE down to 1e-10
LAM_DEEP = np.concatenate([LAM, 10.0 ** -np.arange(6.2, 9.0001, 0.2)])
STAB_MAX = 0.05       # a direction is kept only if every c set's stability is <= this (rev 4, gap 1b)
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
# the freeze of P (design step 2): the functions P is evaluated by, hashed into step28_pred.json at its commit
FROZEN_FUNCS = ("guess", "pred_soft", "pred_regge", "pred_forward22", "pred_collinear", "pred_constant", "predict",
                "stratum", "name_of", "combine", "outcome", "top_vp", "top_case", "top_rules", "_coll_props", "l6_kind",
                "b_verdicts", "renamed_with_masses", "born_gs_power")
# the files P is evaluated from; FROZEN_SOURCES are hashed whole into step28_pred.json (rev 5, the design-reviewer's
# item 3: top_vp.py's P, P_T, m_t and a_bound; loop_factor.py's U)
FROZEN_SOURCES = ("analysis/loop_r/top_vp.py", "loop_factor.py")
FROZEN_FILES = ("analysis/loop_r/synth5.py", "analysis/loop_r/data/step28_pred.json",
                "analysis/loop_r/data/step28_directions.json", "analysis/loop_r/data/step28_step0.json",
                *FROZEN_SOURCES)
# results read on a freeze: once one is on disk P is never re-frozen (write_pred)
READ_FILES = ("analysis/loop_r/data/step28_controls.json",)
# rev 5b: the split-order read is a calibration input of the next freeze (its release rule pre-registered in rev 5b):
# a re-freeze after it requires it committed and records its sha256 in pred.json's calibration_inputs
CALIBRATION_FILES = ("analysis/loop_r/data/step28_split_order.json",)
JOB_LIMIT = 21600     # the controls job's wall limit (s); no item starts within WALL_MARGIN of it
WALL_MARGIN = 3600    # no new item after 5 h (the design-reviewer's rev 4 ruling)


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


def slope_fit(lam, y, k=6):
    """(slope, its error) of slope()'s fit: the error from the fit's residuals, as forward_synth.coeffs"""
    L, Y = np.log(np.asarray(lam[-k:], float)), np.log(np.abs(np.asarray([float(v) for v in y[-k:]])))
    c, cov = np.polyfit(L, Y, 1, cov="unscaled")
    res = Y - np.polyval(c, L)
    return float(c[0]), float(np.sqrt(max(cov[0, 0] * float(res @ res) / max(len(L) - 2, 1), 0.0)))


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
def lam_for(massive, sqrts):
    """the lambda grid of a series: LAM_DEEP on a massive pool at 100 TeV, LAM elsewhere"""
    return LAM_DEEP if massive and sqrts >= 1e5 else LAM


def enumerate_directions(seed=28, m=(0, 0, 0), n_sets=2, lam=LAM):
    """(kept, dead, unsettled): one direction per realized exponent vector of the 9 invariants, each with n_sets c sets
    (solved variable, e3, c, sign), deduplicated over the 4 choices of the solved variable; the candidates that never
    gave a physical series; and the directions dropped because a c set's stability exceeds STAB_MAX (no verdict,
    listed: case 4)"""
    rng = np.random.default_rng(seed)
    kept, dead = {}, []
    for free in range(4):
        for e3 in itertools.product((0, 1, 2), repeat=3):
            if not any(e3):
                continue
            got = 0
            for _ in range(N_TRY):
                c = np.exp(rng.uniform(np.log(C_RANGE[0]), np.log(C_RANGE[1]), 3))
                ser = series(free, e3, c, m, lam)
                if len(ser) < len(lam):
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
    unsettled = [d for d in kept.values() if max(x["stability"] for x in d["sets"]) > STAB_MAX]
    kept = {k: d for k, d in kept.items() if max(x["stability"] for x in d["sets"]) <= STAB_MAX}
    for k, d in kept.items():
        s0 = d["sets"][0]
        d["name"], d["tags"] = name_of(series(s0["free"], s0["e3"], s0["c"], m, lam), s0["sign"], m)
        if d["name"] == "double unresolved":
            d["l6"] = l6_kind(d)
    return sorted(kept.values(), key=lambda d: d["key"]), dead, sorted(unsettled, key=lambda d: d["key"])




def load_directions():
    return json.load(open(DIRS))


def directions_for(m_slot, dd=None, sqrts=1e3, enumerate_missing=False):
    """the directions read on a pool ordering whose BK slots carry masses m_slot (units of sqrt s) at sqrt s: the
    massless ones (cut by the masses when placed) and the ones that exist only with the masses (the massless
    enumeration finds them dead: e.g. g W g with both gluons collinear to the beams, the W central, L6's reduction to
    u d~ -> W+). A mass-only direction is new when its key (the 9 invariants' exponents, gap 2) is neither a massless
    direction's key nor the key that direction realizes when placed with these masses. Read from the directions file
    (count() enumerates every massive pool, ordering and energy before the freeze); enumerate_missing only in count()"""
    dd = dd or load_directions()
    if not any(m_slot):
        return dd["directions"]
    mk = mass_key(m_slot, sqrts)
    if mk not in dd.setdefault("massive", {}):
        assert enumerate_missing, f"directions_for: masses {mk} not enumerated in {DIRS} (run count before the freeze)"
        dd["massive"][mk], dd.setdefault("massive_unsettled", {})[mk] = mass_only(m_slot, sqrts, dd["directions"])
    if mk not in dd.setdefault("massive_renamed", {}):
        assert enumerate_missing, f"directions_for: masses {mk} not renamed in {DIRS} (run count before the freeze)"
        dd["massive_renamed"][mk] = renamed_with_masses(m_slot, sqrts, dd["directions"])
    ren = dd["massive_renamed"][mk]
    base = [dict(d, name=ren[str(i)]["name"], tags=ren[str(i)]["tags"], massless_name=d["name"]) if str(i) in ren else d
            for i, d in enumerate(dd["directions"])]
    return base + dd["massive"][mk]


def renamed_with_masses(m_slot, sqrts, massless):
    """{index: name and tags} of the massless directions whose name changes when placed with masses m_slot (rev 4:
    e.g. a QMRK with the W central is an MRK of g W g with the W mass), from their full series with the masses"""
    lam = lam_for(True, sqrts)
    out = {}
    for i, d in enumerate(massless):
        s0 = d["sets"][0]
        ser = series(s0["free"], s0["e3"], s0["c"], m_slot, lam)
        if len(ser) == len(lam):
            nm, tags = name_of(ser, s0["sign"], m_slot)
            if nm != d["name"] or tags["coll"] != d["tags"]["coll"] or tags["soft"] != d["tags"]["soft"] \
                    or tags["gaps"] != d["tags"]["gaps"]:
                out[str(i)] = {"name": nm, "tags": tags, **({"l6": l6_kind({"tags": tags})}
                                                             if nm == "double unresolved" else {})}
    return out


def _renamed_job(a):
    m_slot, rs, massless = a
    return mass_key(m_slot, rs), renamed_with_masses(m_slot, rs, massless)


def mass_key(m_slot, sqrts):
    return ",".join(f"{v:.4g}" for v in m_slot) + ("|deep" if len(lam_for(True, sqrts)) > len(LAM) else "")


def mass_only(m_slot, sqrts, massless):
    """(mass-only directions, unsettled ones) at masses m_slot: directions_for's enumeration of one mass key"""
    lam = lam_for(True, sqrts)
    known = set()
    for d in massless:
        known.add(tuple(d["key"]))
        s0 = d["sets"][0]
        ser = series(s0["free"], s0["e3"], s0["c"], m_slot, lam)
        if len(ser) == len(lam):
            known.add(key_of(inv_exponents(ser, m=m_slot)))
    found, _, unsettled = enumerate_directions(m=tuple(m_slot), lam=lam)
    return ([dict(d, mass_only=True) for d in found if tuple(d["key"]) not in known],
            [{"key": d["key"], "bk": d["bk"], "stability": [x["stability"] for x in d["sets"]]}
             for d in unsettled if tuple(d["key"]) not in known])


def _mass_only_job(a):
    m_slot, rs, massless = a
    return mass_key(m_slot, rs), mass_only(m_slot, rs, massless)


def rename():
    """the massless directions' names with the masses, per mass key, into the directions file (count() does it too)"""
    import multiprocessing as mpr
    dd = load_directions()
    todo = {}
    for name, e in sorted(pools().items()):
        if e.get("loopind") or not any(e["m_finals"]):
            continue
        for perm in orderings(e["pdg_ids"]):
            for rs in SQRTS_MASSIVE:
                m_slot = [e["m_finals"][k - 2] / rs for k in perm]
                todo.setdefault(mass_key(m_slot, rs), (m_slot, rs, dd["directions"]))
    with mpr.Pool(int(os.environ.get("SYNTH5_PROCS", os.cpu_count() or 1))) as pool:
        dd["massive_renamed"] = dict(pool.imap_unordered(_renamed_job, list(todo.values())))
    json.dump(dd, open(DIRS, "w"), indent=1)
    from collections import Counter
    print(json.dumps({"keys": len(dd["massive_renamed"]),
                      "renamed": dict(Counter(f"{dd['directions'][int(i)]['name']} -> {r['name']}"
                                              for v in dd["massive_renamed"].values() for i, r in v.items()))}))


def count():
    """the massless enumeration (written to data/step28_directions.json) and, per massive pool (loop-induced ones
    out of scope), ordering and sqrt s, the mass-only directions (rev 4, gap 1d: all of them before the freeze)"""
    import time
    t0 = time.time()
    dirs, dead, unsettled = enumerate_directions()
    os.makedirs(DATA, exist_ok=True)
    dd = {"design": "design_step28.txt rev 4", "lam": LAM.tolist(), "lam_deep": LAM_DEEP.tolist(),
          "directions": dirs, "dead_candidates": dead, "unsettled": unsettled}
    by = {}
    for d in dirs:
        by[d["name"]] = by.get(d["name"], 0) + 1
    todo = {}
    for name, e in sorted(pools().items()):
        if e.get("loopind") or not any(e["m_finals"]):
            continue
        for perm in orderings(e["pdg_ids"]):
            for rs in SQRTS_MASSIVE:
                m_slot = [e["m_finals"][k - 2] / rs for k in perm]
                todo.setdefault(mass_key(m_slot, rs), (m_slot, rs, dirs))
    import multiprocessing as mpr
    with mpr.Pool(int(os.environ.get("SYNTH5_PROCS", os.cpu_count() or 1))) as pool:
        for mk, (ex, un) in pool.imap_unordered(_mass_only_job, list(todo.values())):
            dd.setdefault("massive", {})[mk], dd.setdefault("massive_unsettled", {})[mk] = ex, un
            print(f"COUNT {mk}: {len(ex)} mass-only, {len(un)} unsettled ({round(time.time() - t0)} s)", flush=True)
        dd["massive_renamed"] = dict(pool.imap_unordered(_renamed_job, list(todo.values())))
    extra, l6 = {}, {}
    for name, e in sorted(pools().items()):
        if e.get("loopind") or not any(e["m_finals"]):
            continue
        for perm in orderings(e["pdg_ids"]):
            for rs in SQRTS_MASSIVE:
                m_slot = [e["m_finals"][k - 2] / rs for k in perm]
                ds = directions_for(m_slot, dd, rs, enumerate_missing=True)
                extra[f"{name} {perm} {int(rs)}"] = len(ds) - len(dirs)
                for d in ds[len(dirs):]:
                    if d["name"] == "double unresolved":
                        l6[f"{name} {perm} {int(rs)} {d['bk']}"] = d["l6"]
    json.dump(dd, open(DIRS, "w"), indent=1)
    print(json.dumps({"n_directions": len(dirs), "n_bk_vectors": len({tuple(d["bk"]) for d in dirs}),
                      "with_2_sets": sum(len(d["sets"]) >= 2 for d in dirs), "by_name": by,
                      "n_dead_candidates": len(dead), "n_unsettled_massless": len(unsettled),
                      "n_mass_keys": len(dd.get("massive", {})),
                      "mass_only_max_per_ordering": max(extra.values(), default=0),
                      "mass_only_total": sum(extra.values()),
                      "unsettled_mass_only": sum(len(v) for v in dd.get("massive_unsettled", {}).values()),
                      "l6_kinds": l6, "wall_s": round(time.time() - t0)}))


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


def place(sd, perm, m_finals, sqrts, lam=None):
    """(lambda kept, momenta (n, 5, 4) in GeV in the pool's row order, BK x (n, 4)) of one c set of a direction on one
    ordering at sqrt s; the masses re-solve the band and cut the series at its first unphysical lambda (case 4);
    lam default lam_for (LAM_DEEP on a massive pool at 100 TeV)"""
    lam = lam_for(any(m_finals), sqrts) if lam is None else lam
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


def l6_kind(d):
    """which L6 a double-unresolved direction is (rev 4, gap 4): "two beams" (one final collinear to each beam: two
    independent space-like single splittings), "one beam" (two finals collinear to the same beam, or a final-final
    pair collinear to a beam: triple collinear, space-like), "other" (a soft final, or no beam in the clusters)"""
    t = d["tags"]
    coll = [tuple(p) for p in t["coll"]]
    if t["soft"] or not any(a < 2 for a, _ in coll):
        return "other"
    if len(coll) == 2 and all(a < 2 for a, _ in coll) and len({a for a, _ in coll}) == 2 \
            and len({b for _, b in coll}) == 2:
        return "two beams"
    return "one beam"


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
    sets = [(l, g - u) for l, g, u in zip(lam_sets, G, U)]
    return combine(sets, b_spread=not b_sets_differ(sets))


def b_sets_differ(sets):
    """P_b differs between the c sets (rev 4, gap 7): the sets' b of G - U apart by more than 3 of their fit errors"""
    B = [settle(dec, 1) for lam, y in sets if len(dec := coeffs(np.asarray(lam, float), np.asarray(y, float),
                                                                  full=True)) >= 2]
    return len(B) >= 2 and abs(B[0][0] - B[1][0]) > 3 * max(B[0][1], B[1][1])


def b_verdicts(sets, controls_ok=True):
    """rev 4, gap 7: b judged per c set on c0 - G (outcome with P_b = 0 on each set's own (b, d_b)); the stratum's
    b verdict is the sets' common one, else 'sets disagree'. Returns (per-set verdicts, the stratum's)"""
    v = []
    for lam, y in sets:
        dec = coeffs(np.asarray(lam, float), np.asarray(y, float), full=True)
        v.append(outcome(settle(dec, 1), 0.0, controls_ok=controls_ok) if len(dec) >= 2 else "not read")
    return v, (v[0] if len(set(v)) == 1 else "sets disagree")


# ------------------------------------------------------------------------------------------------ the read
def combine(sets, b_spread=True):
    """sets: [(lambda, y)] per c set. ((a, d), (b, d_b)): the L^2 and L coefficients of the last window (the last
    two decades), averaged over the sets, d = max(the shift from the window one decade wider, the fit error,
    |a(set 1) - a(set 2)|/2), the same for b (without the |b1 - b2|/2 term when not b_spread: P_b differs between
    the sets, rev 4 gap 7); None when fewer than 2 c sets settle two windows (case 8) or a set lost more than 1/3 of
    its points (cases 2, 3)"""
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

    def comb(X, spread=True):
        v = [x[0] for x in X]
        return float(np.mean(v)), float(max(max(x[1] for x in X), (max(v) - min(v)) / 2 if spread else 0.0))
    return comb(A), comb(B, b_spread)


def outcome(D, P, Uo=None, controls_ok=True, aG=None, aU=None):
    """design rev 4, in its order, on Delta = (a, d) of c0 - U (or (b, d_b) with P = P_b); Uo = (a, d) of U itself:
    'iii' a control or the cc check failed; 'not settled' 3 d >= |P|/2 where P != 0 (step 27's bar) or d >= 0.01 where
    P = 0 (step 26's); 'ii' |Delta| <= 3 d with P = 0; 'iii contradicts P' |Delta| <= 3 d with |P| > 3 d; where
    |Delta - P| <= 3 d with |P| > 3 d, and P = a(G - U_dl) - a(U - U_dl) (aG = (a, d) of G - U_dl, the published
    term beyond U_dl's double poles; aU = {U part other than dl: (a, d)}): 'P' when |aG| > 3 d and no such U part is
    beyond 3 d (the published term, which U lacks); 'iv: <parts>' when aG is within 3 d of 0 and U parts are beyond
    it (U over-subtracts, those parts named); 'P+iv: <parts>' when both; without aG,
    'P' as rev 3; 'iv' Delta beyond 3 d of the sign opposite to U's own present a_inf (U over-subtracts); 'i'
    otherwise (a term with no source). P None: 'listed' (no prediction)"""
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
        if aG is None:
            return "P"
        big = sorted(n for n, (x, dx) in (aU or {}).items() if abs(x) > 3 * max(d, dx))
        g = abs(aG[0]) > 3 * max(d, aG[1])
        return "P" if g and not big else f"iv: {', '.join(big)}" if big and not g else \
            f"P+iv: {', '.join(big)}" if big else "P"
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
                         "MadLoop's squared split orders per pool: the split-order job (split_order_job), beside the "
                         "controls job; until it reads, L1 on these pools is listed"]}
    tab["missing_reduced_rule"] = {k: missing_reduced_rule(k, out) for k in tab["missing_reduced"]}
    four_q = ["v4_ds_ds", "v4_dd_dd", "v4_bb_bb", "v4_db_bd"]   # the q q' 2 -> 2 sides whose c0(100) - c0(1 TeV) runs
    tab["split_order_job"] = {
        "entries": sorted({pools()[n]["virt_base"] for n in tab["mixed_order"]}) + four_q,
        "how": "site submit of scripts/job_mixed_order_virt.sh --item loop_r with MOV_ARGS='--catalog <entries> --out "
               "zz_mixed_order_virt_step28 --no-amcnlo' (tools/mixed_order_virt_check.py, v4 variant: MadLoop's "
               "answer per squared split order)"}
    json.dump(tab, open(os.path.join(DATA, "step28_step0.json"), "w"), indent=1)
    print(json.dumps({"classes": {c: len(v) for c, v in tab["classes"].items()}, "mixed_order": tab["mixed_order"],
                      "missing_reduced": tab["missing_reduced"], "k2": tab["k2_pools"]}))


def missing_reduced_rule(key, out):
    """rev 4 (design-reviewer, gap 5): why a soft leg with no reduced 2 -> 2 entry needs none"""
    name, k = key.split(":")
    o, k = out[name], int(k)
    red = [x for i, x in enumerate(o["pdg"]) if i != k]
    if o["class"] == "loop-induced":
        return "loop-induced pool: out of scope"
    if o["pdg"][k] == 22:
        fwd = json.load(open(os.path.join(DATA, "forward_synth_all.json")))
        side = sorted(n for n, v in fwd.items() if [int(x) for x in v.get("pdg") or []] == red)
        return ("soft photon: P = 0 (no one-loop QCD correction to the abelian current), c0_red constant at fixed "
                "reduced kinematics; on a forward overlap P from step 26's read of the reduced side: "
                + (", ".join(side) if side else "not in forward_synth_all.json, so listed"))
    ncol = sum(_ty(x) in ("q", "g") for x in red)
    assert ncol == 2, f"{key}: a soft gluon on a reduced Born of {ncol} coloured legs needs its entry"
    return "soft gluon, reduced Born of 2 coloured legs: <T_1.T_2> = -C_F by colour conservation, no entry needed"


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


VP_LISTED_ABOVE = 1.5e4   # sqrt s (GeV) above which a top VP not fixed by a measured case makes P "listed" (100 TeV)
VP_BOUNDED_ABOVE = 1.5e3  # above this (10 TeV) it adds top_vp.a_bound(1e4) per propagator to d; at 1 TeV left out
# the top effect in c0(100 TeV) - c0(1 TeV) measured on the 2 -> 2 sides (data/top_vp.json @22048cc60), per gluon
# propagator: (time-like or space-like, the kinds at its two ends: "q" a quark line, "g" a three-gluon vertex) ->
# its coefficient of P (space-like) or Re P_T (time-like). Not the published VP alone (one sign both sides of q^2 = 0)
TOP_CASE = {("time", "q", "q"): 4.0,     # q q~ -> q' q~' (pure-QCD Born), s channel: +4 dRe P_T to 4e-9
            ("time", "g", "q"): 0.0,     # g g -> b b~:t, d d~ -> g g:t, spread 1.8e-7, 1.2e-7
            ("space", "g", "q"): 0.0,    # d g -> d g:t, b g -> b g:t, spread 1.6e-4, 1.7e-4
            ("space", "g", "g"): -4.0}   # g g -> g g:t, coef -3.994, residual 0.013
_A_BOUND = {}


def top_case(timelike, ends):
    """the measured coefficient of a propagator's case (TOP_CASE), None if unmeasured (quark-quark space-like,
    gluon-gluon time-like) or an end is not known ('?')"""
    return TOP_CASE.get(("time" if timelike else "space", *sorted(ends)))


def top_rules(timelike, ends, b, n_g):
    """the two empirical rules that fit every measured 2 -> 2 case (rev 5): (a) +4 per propagator minus 4 per
    three-gluon vertex at its ends; (b) 2 (b - n_g), b the g_s power of the Born amplitude (pure-QCD Borns only, None
    otherwise) and n_g the external gluons, the coefficient of MadLoop's zero-momentum heavy-flavour UV counterterms
    (Hirschi et al. arXiv:1103.0621 eqs. (B.5), (B.7)); rule (b) as first written, 4 - 2 n_g, is (b) at b = 2"""
    ra = None if "?" in ends else 4.0 - 4.0 * ends.count("g")
    return ra, (None if b is None else 2.0 * (b - n_g))


def top_vp(P, props, b=None, n_g=0):
    """(term, d_top, recs, by_rule) of the top quark loops in the internal gluon propagators whose virtuality runs
    along the direction, per point; term None (P listed) where a propagator is not fixed by a measured case at
    sqrt s > VP_LISTED_ABOVE. props [(|q^2| per point, time-like, (kind at one end, kind at the other))]. A
    propagator is fixed when its case is measured (TOP_CASE) and rule (b) is defined and agrees with it (rule (a)
    equals every measured case by construction): its term is coef x P(|q^2|/m_t^2) space-like, coef x Re P_T(q^2/m_t^2)
    time-like, the shape measured on 2 -> 2. Else at 10 TeV it adds top_vp.a_bound(1e4) to d (d_top), at 1 TeV it
    is left out (|q^2| <= 1e-4 s = 100 GeV^2 << m_t^2 in the window read). recs: per propagator its case, both
    rules' coefficients, whether used; by_rule: the term under each rule where it is defined (recorded, never used)"""
    from analysis.loop_r.top_vp import P as Psp, P_T, MT, a_bound
    rs = np.sqrt(_s(P, 0, 1).max())
    tot, d_top, recs = np.zeros(len(P)), 0.0, []
    by = {"a": np.zeros(len(P)), "b": np.zeros(len(P))}
    listed = False
    for q2, timelike, ends in props:
        F = np.array([(P_T if timelike else Psp)(x / MT ** 2) for x in q2])
        c = top_case(timelike, ends)
        ra, rb = top_rules(timelike, ends, b, n_g)
        use = c is not None and rb is not None and rb == c
        recs.append({"timelike": bool(timelike), "ends": list(ends), "measured": c, "rule_a": ra, "rule_b": rb,
                     "used": use})
        for k, r in (("a", ra), ("b", rb)):
            by[k] = None if r is None or by[k] is None else by[k] + r * F
        if use:
            tot = tot + c * F
        elif rs > VP_LISTED_ABOVE:
            listed = True
        elif rs > VP_BOUNDED_ABOVE:
            d_top += _A_BOUND.setdefault(1e4, a_bound(1e4))
    return (None if listed else tot), d_top, recs, by


def _u_dl(P, pdg, cc=None, legs=None):

    """U_dl on the points (loop_factor's dl part: the I operator's pole-induced double logs)"""
    import loop_factor as LF
    parts = {}
    LF.loop_factor(P, np.broadcast_to(np.asarray(pdg), (len(P), len(pdg))), cc=cc, cc_legs=legs, parts=parts)
    return np.broadcast_to(np.asarray(parts.get("dl", 0.0), float), (len(P),))


def guess(d, perm, pdg, P, cc=None, legs=None, cc_red=None, red_legs=None, b_born=None):
    """(G, has_b, rule, top) of one placed series: c0's predicted growing part for its stratum (pred_*), None where step 1
    found no form evaluable here (L6 on one beam, a QMRK whose cluster changes shape, a gap that is neither a single
    gluon nor a single quark exchange, a top VP of unmeasured sign above 1.5 TeV). cc: the points' own
    colour-correlated Borns (or loop_factor's closed form); cc_red: the reduced entry's, for a soft gluon on a
    multi-dipole Born. Every internal gluon whose virtuality runs carries its top term (top_vp, rev 5): b_born the
    g_s power of a pure-QCD Born amplitude (None for a Born that mixes QCD and EW); top = {d: what the top adds to d,
    props: per propagator its case and both rules, by_rule: the term under each rule}, None with no propagator"""
    st = stratum(d, perm, pdg)
    t = d["tags"]
    row = lambda slot: slot if slot < 2 else perm[slot - 2]
    fwd_red = d["name"].split("+")[0] in ("forward", "MRK", "QMRK")   # the reduced 2 -> 2 is in its own forward limit
    ty = lambda k: _ty(pdg[k])

    n_g = sum(int(x) == 21 for x in pdg)

    def with_vp(G, props, b):
        if not props:
            return (None, False, st, None) if G is None else (G, b, st, None)
        vp, d_top, recs, by = top_vp(P, props, b_born, n_g)
        top = {"d": d_top, "props": recs, "by_rule": by}
        return (None, False, st, top) if vp is None or G is None else (G + vp, b, st, top)
    if st == "L7":
        return "zero", True, st, None   # no theorem: P = P_b = 0 for c0 - U itself, whatever U holds
    if st == "L3" and not fwd_red:
        return pred_constant(P), True, st, None
    if st in ("L2", "L3", "L5") and t["soft"]:
        q = row(t["soft"][0])
        red = [x for k, x in enumerate(pdg) if k != q]
        if cc_red is None:   # a reduced Born with one colour structure: its closed form
            try:
                rc, rM = _cmat(red)
            except (ValueError, AssertionError):
                return None, False, st, None
            cc_red, red_legs = np.broadcast_to(rM, (len(P),) + rM.shape[1:]), rc
        G = pred_soft(P, q, cc_red, red_legs) if st != "L3" else pred_constant(P)
        props = []
        if fwd_red:   # plus the reduced process's own forward growth, H0 on 2 -> 2 (single logs not predicted)
            import loop_factor as LF
            Pr = reduce_soft(P, q)
            G = G + pred_forward22(Pr, red, cc_red, red_legs)
            tr, ur = _s(Pr, 0, 2), _s(Pr, 0, 3)
            X = 2 if tr[-1] < ur[-1] else 3   # the forward side at the deepest point
            if LF.exchange_casimir(red, X) == CA_:   # a gluon exchanged on the reduced forward side, between the beams' lines
                props.append((np.minimum(tr, ur), False, (_ty(red[0]), _ty(red[1]))))
        return with_vp(G, props, not fwd_red)
    if st == "L1":
        g0 = t["gaps"]
        tg = {1: _s(P, 0, perm[0]), 2: _s(P, 1, perm[2])}
        if d["name"] == "QMRK":   # H0 holds for a cluster of fixed shape: its invariants at the gap's |t| rate
            g = g0[0]
            cl = _s(P, perm[1], perm[2]) if g == 1 else _s(P, perm[0], perm[1])
            r = np.log(cl / tg[g])
            if abs(r[-1] - r[0]) > 2:
                return None, False, st, None
        col, M = _cmat(pdg, cc, legs)
        kinds = [_ty(pdg[k]) for k in (0, 1, *perm)]
        C = lambda i: CAS_[_ty(pdg[i])]
        Cx = {1: C(0) + C(perm[0]) + 2 * tt(col, M, 0, perm[0]), 2: C(1) + C(perm[2]) + 2 * tt(col, M, 1, perm[2])}
        G, b = pred_regge(P, perm, kinds, Cx, g0)
        if G is None and len(g0) == 2:   # rev 4 gap 6: H0 per gap whatever the exchange, c0 - U_dl -> sum C_x L_g^2
            single = lambda x: np.allclose(x, CA_, atol=1e-6) or np.allclose(x, CF_, atol=1e-6)
            if not all(single(Cx[g]) for g in g0):
                return None, False, st, None
            sg = {1: _s(P, perm[0], perm[1]), 2: _s(P, perm[1], perm[2])}
            G = _u_dl(P, pdg, cc, legs) + sum(Cx[g] * np.log(sg[g] / tg[g]) ** 2 for g in g0)
            b = False
        # a gluon gap's ends: its beam's line, and the central final's (MRK: "g" a gluon, "q" a quark) or, with one
        # gap (QMRK), a cluster whose attachment is not known ("?": listed above 10 TeV)
        inner = lambda: {"g": "g", "q": "q"}.get(ty(perm[1]), "?") if len(g0) == 2 else "?"
        props = [(tg[g], False, (ty(g - 1), inner())) for g in g0 if np.allclose(Cx[g], CA_, atol=1e-6)]
        return with_vp(G, props, b)
    if st == "L4":
        a, b = t["coll"][0]
        i, j = row(a), row(b)
        G = pred_collinear(P, i, j, ty(i), ty(j), a < 2)
        return with_vp(G, _coll_props(P, i, j, pdg, a < 2), True)
    if st == "L6":   # rev 4 gap 4: one final collinear to each beam is two independent space-like splittings
        if l6_kind(d) != "two beams":
            return None, False, st, None
        G, props = 0.0, []
        for a, b in t["coll"]:
            i, j = row(a), row(b)
            if not _splits(ty(i), ty(j), True):
                return None, False, st, None
            G = G + pred_collinear(P, i, j, ty(i), ty(j), True)
            props += _coll_props(P, i, j, pdg, True)
        return with_vp(G, props, True)
    return None, False, st, None


def _coll_props(P, i, j, pdg, initial):
    """the gluon propagator of a collinear splitting whose virtuality is s_ij, with its ends: time-like when
    final-final with a gluon parent, space-like when initial and a gluon enters the hard process. The splitting end
    is "g" for g -> g g, "q" for a quark line; the hard end is "q" when the reduced Born (the parent gluon in place of
    the pair) has no other gluon, else "?" (not known: listed above 10 TeV)"""
    ki, kj = _ty(pdg[i]), _ty(pdg[j])
    if _parent(ki, kj, initial) != "g":
        return []
    split = "g" if (ki == kj == "g" if not initial else ki == "g") else "q"
    others = [k for k, x in enumerate(pdg) if k not in (i, j) and _ty(x) == "g"]
    return [(_s(P, i, j), not initial, (split, "?" if others else "q"))]


def u_parts(pdg, P, cc=None, legs=None, split=False):
    """each U of U_READ on the points (local: loop_factor needs no evaluator); split: also {U: {part: values}}"""
    from loop_factor import loop_factor
    out, by = {}, {}
    for tag, kw in U_READ:
        parts = {}
        loop_factor(P, np.broadcast_to(np.asarray(pdg), (len(P), len(pdg))), cc=cc, cc_legs=legs, parts=parts, **kw)
        by[tag] = {k: np.broadcast_to(np.asarray(x, float), (len(P),)) for k, x in parts.items()}
        out[tag] = sum(by[tag].values()) if parts else np.zeros(len(P))
    return (out, by) if split else out


def born_gs_power(name):
    """b, the g_s power of the pool's Born amplitude (B ~ alpha_s^b), None when the Born mixes QCD and EW exchanges
    (step0.json born_mixes_qcd_ew): rule (b) of the top term is defined on pure-QCD-order Borns only"""
    o = json.load(open(os.path.join(DATA, "step28_step0.json")))["pools"][name]
    return None if o["born_mixes_qcd_ew"] else int(o["born_gs_power"])


def _top_record(Gs, lams):
    """the top term of a direction as pred.json records it (rev 5): per propagator its case and both rules (first c
    set), the d it adds, and a (L^2 coefficient, combine()) of the term under rule (a) and rule (b) where defined"""
    tops = [g[3] for g in Gs]
    if not tops[0]:
        return None
    rec = {"props": tops[0]["props"], "d_top": tops[0]["d"]}
    for k in ("a", "b"):
        ys = [t["by_rule"][k] for t in tops]
        r = None if any(y is None for y in ys) else combine(list(zip(lams, ys)))
        rec[f"a_rule_{k}"] = [round(v, 5) for v in r[0]] if r else None
    return rec


def local_predictions(name, sqrts=1e3, check=True):
    """P and P_b per direction, ordering and U on a pool whose Born has one colour structure (loop_factor's closed
    form: no cc needed), from the placed momenta alone: the frozen numbers of step28_pred.json for those pools.
    check: the functions and directions file are the frozen ones (check_frozen); off only while write_pred makes them"""
    if check:
        check_frozen()
    e = pools()[name]
    pdg = [int(x) for x in e["pdg_ids"]]
    dd = load_directions()
    b_born = born_gs_power(name)
    out = []
    for perm in orderings(pdg):
        m_slot = [e["m_finals"][k - 2] / sqrts for k in perm]
        for di, d in enumerate(directions_for(m_slot, dd, sqrts)):
            pl = [place(sd, perm, e["m_finals"], sqrts) for sd in d["sets"]]
            if any(len(x[0]) < 12 for x in pl):
                continue
            Gs = [guess(d, perm, pdg, x[1], b_born=b_born) for x in pl]
            top = _top_record(Gs, [x[0] for x in pl])
            if Gs[0][0] is None:
                out.append({"dir": d["bk"], "perm": list(perm), "stratum": Gs[0][2], "P": None,
                            **({"top": top} if top else {})})
                continue
            Us = [u_parts(pdg, x[1], split=True) for x in pl]
            rec = {"dir": d["bk"], "name": d["name"], "perm": list(perm), "stratum": Gs[0][2]}
            lams = [x[0] for x in pl]
            if d["name"] == "double unresolved":
                rec["l6"] = l6_kind(d)
            if top:
                rec["top"] = top
            for tag, _ in U_READ:
                r = predict([g[0] for g in Gs], [u[0][tag] for u in Us], lams)
                if r:   # a(G - U_dl) and each other U part's a, for outcome()'s (P) / (iv) split (rev 4)
                    dl = lambda u: u[1][tag].get("dl", 0.0)
                    aG = None if isinstance(Gs[0][0], str) else \
                        combine([(l, g[0] - dl(u)) for l, g, u in zip(lams, Gs, Us)])
                    aU = {k: combine([(l, u[1][tag][k]) for l, u in zip(lams, Us)]) for k in Us[0][1][tag] if k != "dl"}
                    rec[tag] = {"P": round(r[0][0], 4), "dP": round(r[0][1] + (top["d_top"] if top else 0.0), 4),
                                **({"P_b": round(r[1][0], 3), "dP_b": round(r[1][1], 3)} if Gs[0][1] else {}),
                                "aG": [round(v, 4) for v in aG[0]] if aG else None,
                                "aU": {k: [round(v, 4) for v in x[0]] for k, x in aU.items() if x}}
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
    """label_points on P, only on a MadLoop standalone that datagen.virt_backend_ready certifies (read-only), so the
    evaluator's own ensure_virt_backend reuses it as is: a shared standalone on the site is never rebuilt, re-certified
    or rmtree'd by this job (the repo-reviewer's blocking item at 58a899f6a; the timing block builds a standalone
    only where none exists, _build_if_absent). Refusal: LookupError, recorded as the item's "skipped" """
    import datagen
    from analysis.loop_r.forward_synth import label_points
    ok, why = datagen.virt_backend_ready(name)
    if not ok:
        raise LookupError(f"backend not ready, not labelled (never rebuilt here): {name}: {why}")
    pdg = [int(x) for x in pools()[name]["pdg_ids"]] if name in pools() else None
    if pdg is None:
        import mg5_pipeline_final as mg
        pdg = [int(x) for x in mg.PROCESSES[name]["pdg_ids"]]
    r, born = label_points(name, pdg, P, prep, legs, us=U_READ)
    r["born"] = np.asarray(born, float).tolist()
    r["p"] = np.asarray(P).round(12).tolist()
    return r


def _build_if_absent(name):
    """the timing pools' backends (rev 4 item 2): built and certified only where no standalone exists at all, so the
    build (and ensure_virt_backend's one clean --force-build retry) touches only what this call made; a present one,
    ready or not, is left as it is (_label then refuses one that is not ready). Returns the build's seconds, 0 if none"""
    import time
    import datagen
    if os.path.exists(datagen._virt_standalone_dir(name)):
        return 0.0
    t0 = time.time()
    datagen.ensure_virt_backend(name)
    return time.time() - t0


@contextlib.contextmanager
def _term_exits(out):
    """SIGTERM (Slurm at the wall limit or scancel; SIGKILL follows after its KillWait) raises SystemExit in the main
    thread, so the caller's finally (SYNTH5C) runs; a second SIGTERM is ignored so it cannot cut that finally short.
    Without it Python dies on SIGTERM with no finally (the repo-reviewer at 58a899f6a, item 2)"""
    import signal
    import time
    t0 = time.time()

    def h(sig, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        out["terminated"] = f"SIGTERM after {time.time() - t0:.0f} s"
        raise SystemExit(143)
    old = signal.signal(signal.SIGTERM, h)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, old)


def _git_state():
    """(HEAD, git status --porcelain) of the checkout"""
    import subprocess
    g = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return g("rev-parse", "HEAD"), g("status", "--porcelain")


def _provenance(t0, head0, st0):
    import subprocess
    import time
    head1, st1 = _git_state()
    fc = freeze_commit()
    same = subprocess.run(["git", "diff", "--quiet", fc, "HEAD", "--", *FROZEN_FILES], cwd=ROOT).returncode if fc else 1
    return {"commit": head0, "commit_end": head1, "status": st0, "status_end": st1,
            "commit_changed": (head0, st0) != (head1, st1), "freeze_commit": fc,
            "frozen_files_unchanged_since_freeze": same == 0, "wall_s": time.time() - t0}


def loop_sidecar(name, ddir=None):
    """the one-loop diagram sidecar of a pool: data/diagrams/<name>.diagrams.json, its diagrams_of entry first (as
    experiment._resolve_diagram_path); (path, payload) or (path tried, None); a found file must hold in_loop edges"""
    import mg5_pipeline_final as mg
    cand = (mg.PROCESSES.get(name) or {}).get("diagrams_of") or name
    path = os.path.join(ddir or os.path.join(ROOT, "data", "diagrams"), f"{cand}.diagrams.json")
    if not os.path.exists(path):
        return path, None
    js = json.load(open(path))
    assert any(ed.get("in_loop") for sub in js["subprocesses"] for dg in sub["diagrams"] for ed in dg["edges"]), \
        f"{path} has no in_loop edge: not a loop sidecar"
    return path, js


def reach_depth(f, perm_dirs, chunk=200000):
    """{bk:ordering: [events inside, deepest L]} over every row of a stored pool file, in chunks"""
    a = np.load(f, mmap_mode="r")
    reach = {}
    for i in range(0, len(a), chunk):
        p = np.asarray(a[i:i + chunk, :20], np.float64).reshape(-1, 5, 4)
        for pi, (perm, dirs) in enumerate(perm_dirs):
            x = bk_of_events(p, perm)
            for dr in dirs:
                L, ins = depth(x, dr["bk"])
                if ins.any():
                    r = reach.setdefault(f"{','.join(f'{v:g}' for v in dr['bk'])}:{pi}", [0, 0.0])
                    r[0] += int(ins.sum())
                    r[1] = max(r[1], float(L[ins].max()))
    return reach


def controls(only=()):
    """step 3 (one CC CPU job): K1-K4, the reach depths, the Born minima, time per point on one pool per class, the
    backends' disk; every item in try/except, keyed by pool (case 9). only: pool names (and "K4") to restrict every
    item to, for a second call on what a first one skipped. Each item checks the wall budget (JOB_LIMIT - WALL_MARGIN
    from the start) and is recorded "skipped": "time budget" past it, named in "skipped". Prints SYNTH5P <json> after
    each item (kept in the job's log if it dies) and SYNTH5C <json> at the end, whatever happened, a SIGTERM at the
    wall limit included (_term_exits). Order (rev 5): the frozen check, the timing block (the only backends the job
    builds, then the deep-lambda series), the pools, K1, K2, K4."""
    import subprocess
    import time
    import traceback
    t0 = time.time()
    deadline = t0 + JOB_LIMIT - WALL_MARGIN
    head0, st0 = _git_state()
    assert head0, "controls: no git HEAD in the checkout"
    for d in (ROOT, os.path.join(ROOT, "tools")):
        if d not in sys.path:
            sys.path.insert(0, d)
    out = {"commit": head0, "only": list(only), "pools": {}, "K1": {}, "K2": {}, "K3": {}, "K4": {}, "timing": {},
           "skipped": []}
    want = lambda n: not only or n in only
    late = lambda: time.time() > deadline

    def done(key, rec):
        print("SYNTH5P " + json.dumps({key: rec}), flush=True)

    def skip(rec, pool):
        rec["skipped"] = "time budget"
        if pool not in out["skipped"]:
            out["skipped"].append(pool)

    with _term_exits(out):
      try:
        try:
            out["frozen_check"] = check_frozen()
        except Exception:
            out["frozen_error"] = traceback.format_exc()[-400:]
        done("frozen", {k: out[k] for k in ("frozen_check", "frozen_error") if k in out})
        import datagen
        import colour_born as CB
        from experiment import AmplitudeExperiment as E
        dd = load_directions()
        P0 = pools()
        # time per point, one pool per class (rev 5: first, before the pool loop); the only backends the job builds,
        # where none exists (_build_if_absent), K4's v4_bbx_aag_nlo among them
        d0 = next(d for d in dd["directions"] if d["name"] == "soft")
        for n in CLASS_TIMING:
            if not want(n):
                continue
            if late():
                skip(out["timing"].setdefault(n, {}), n)
                continue
            try:
                e = P0[n]
                b_s = _build_if_absent(n)
                t1 = time.time()
                lam, P, _ = place(d0["sets"][0], orderings(e["pdg_ids"])[0], e["m_finals"], 1e3)
                r = _label(n, P)
                out["timing"][n] = {"build_s": b_s, "label_s": time.time() - t1, "n": len(P),
                                    "s_per_point": (time.time() - t1) / len(P), "n_bad": r["n_bad"]}
            except LookupError as x:
                out["timing"][n] = {"skipped": str(x)}
            except Exception:
                out["timing"][n] = {"error": traceback.format_exc()[-600:]}
            done(f"timing:{n}", out["timing"][n])
        if want(DEEP_POOL):
            if late():
                skip(out.setdefault("timing_deep", {}), DEEP_POOL)
            else:
                try:
                    out["timing_deep"] = timing_deep(dd, P0)
                except LookupError as x:
                    out["timing_deep"] = {"skipped": str(x)}
                except Exception:
                    out["timing_deep"] = {"error": traceback.format_exc()[-600:]}
                done("timing_deep", out["timing_deep"])
        for name, e in P0.items():
            if not want(name):
                continue
            o = out["pools"][name] = {}
            if late():
                skip(o, name)
                continue
            try:   # backend disk and presence (case 6)
                sa = datagen._virt_standalone_dir(name)
                o["backend"] = sa
                o["backend_present"] = os.path.isdir(sa)
                if o["backend_present"]:
                    o["backend_du_kb"] = int(subprocess.run(["du", "-sk", sa], capture_output=True,
                                                            text=True).stdout.split()[0])
            except Exception:
                o["backend_error"] = traceback.format_exc()[-400:]
            if e.get("loopind"):
                o["skip"] = "loop-induced: no Born"
                done(name, o)
                continue
            try:   # the loop sidecar: massive lines (K1's pools have none; L10's list)
                path, js = loop_sidecar(name)
                o["sidecar"] = path if js else None
                if js is None:
                    o["sidecar_error"] = f"no sidecar: {path}"
                else:
                    from diagram_graphs import _phys_mass
                    edges = [ed for sub in js["subprocesses"] for dg in sub["diagrams"] for ed in dg["edges"]
                             if not ed.get("external") and abs(int(ed["pdg"])) != 5 and _phys_mass(abs(int(ed["pdg"]))) > 0]
                    o["massive_internal"] = sorted({abs(int(ed["pdg"])) for ed in edges})
                    o["massive_in_loop"] = sorted({abs(int(ed["pdg"])) for ed in edges if ed.get("in_loop")})
            except Exception:
                o["sidecar_error"] = traceback.format_exc()[-400:]
            pdg = [int(x) for x in e["pdg_ids"]]
            try:   # stored events, every row: Born minimum over median, reach depth per direction and ordering
                if late():
                    raise TimeoutError
                perm_dirs = []
                for perm in orderings(pdg):   # massless directions plus the mass-only ones at each sqrt s, by BK vector
                    rss = SQRTS_MASSIVE if any(e["m_finals"]) else SQRTS_MASSLESS
                    ds = {}
                    for rs in rss:
                        for dr in directions_for([e["m_finals"][k - 2] / rs for k in perm], dd, rs):
                            ds.setdefault(tuple(dr["bk"]), dr)
                    perm_dirs.append((perm, list(ds.values())))
                reach, bmin = {}, []
                for role in ("train", "test"):
                    f = _pool_file(name, role)
                    if not f:
                        continue
                    bf = f[:-4] + ".born.npy"
                    if os.path.exists(bf):
                        b = np.asarray(np.load(bf, mmap_mode="r"), np.float64)
                        vcol = np.asarray(np.load(f, mmap_mode="r")[:len(b), -1], np.float64)
                        bmin.append(float(np.min(np.abs(b)) / np.median(np.abs(b))))
                        o.setdefault("iqr_vb", {})[role] = float(np.subtract(*np.percentile(vcol / b, [75, 25])))
                    for k, (n_in, L) in reach_depth(f, perm_dirs).items():
                        r = reach.setdefault(k, [0, 0.0])
                        r[0], r[1] = r[0] + n_in, max(r[1], L)
                o["reach"], o["born_min_over_median"] = reach, (min(bmin) if bmin else None)
            except TimeoutError:
                skip(o, name)
            except Exception:
                o["reach_error"] = traceback.format_exc()[-400:]
            try:   # K3 (5 pool events against the sidecar) and the Born minimizer (Nelder-Mead over the BK logs, 1 TeV)
                if late():
                    raise TimeoutError
                f = _pool_file(name, "test") or _pool_file(name, "train")
                legs, ccp = E._cc_born_of_pool(f, 5)
                prep = CB.setup(name)
                if ccp is not None:
                    pp = np.asarray(np.load(f, mmap_mode="r")[:5, :20], np.float64).reshape(-1, 5, 4)
                    out["K3"][name] = max(float(np.abs(CB.colour_correlations(*prep[:3], pp[i])[0] - ccp[i]).max())
                                          for i in range(5))
                o["born_minimizer"] = born_minimum(prep, e["m_finals"])
            except TimeoutError:
                skip(o, name)
            except Exception:
                o["k3_error"] = traceback.format_exc()[-400:]
            done(name, o)
        # K1: pools with no massive line at all (sidecar) and massless finals: one configuration, sqrt s 1 -> 100 TeV
        k1 = [n for n, o in out["pools"].items() if o.get("sidecar") and "massive_internal" in o
              and not o["massive_internal"] and not any(P0[n]["m_finals"])]
        out["K1_pools"] = k1
        if not k1:
            out["K1_error"] = "empty K1 pool list: no pool of this call has a loop sidecar with no massive line"
        x = [mp.mpf(v) for v in (0.3, 0.25, 0.2, 0.0)]
        x[3] = mid(band(x, 3, (0, 0, 0)))
        q = np.array([[float(v) for v in r] for r in momenta(x, (0, 0, 0))])
        for n in k1:
            if late():
                skip(out["K1"].setdefault(n, {}), n)
                continue
            try:
                rs = np.array([1e3, 3e3, 1e4, 3e4, 1e5])
                r = _label(n, q[None] * rs[:, None, None])
                c0 = np.array(r["c0"], float)
                out["K1"][n] = {"c0": c0.tolist(), "spread_rel": float(np.ptp(c0) / abs(np.mean(c0))),
                                "pass": bool(np.ptp(c0) / abs(np.mean(c0)) <= 1e-6)}
            except LookupError as x:
                out["K1"][n] = {"skipped": str(x)}
            except Exception:
                out["K1"][n] = {"error": traceback.format_exc()[-600:]}
            done(f"K1:{n}", out["K1"][n])
        # K2: a soft photon (L3): c0 -> the reduced entry's c0 on the reduced points
        soft = [d for d in dd["directions"] if d["name"] == "soft"][:2]
        for n in K2_POOLS:
            if not want(n):
                continue
            e = P0[n]
            pdg = [int(v) for v in e["pdg_ids"]]
            for perm in orderings(pdg):
                for d in soft:
                    k = perm[d["tags"]["soft"][0] - 2]
                    if pdg[k] != 22:
                        continue
                    key = f"{n}:{d['bk']}:{list(perm)}"
                    if late():
                        skip(out["K2"].setdefault(key, {}), n)
                        continue
                    red = reduced_entry(n, k)
                    try:
                        rec = []
                        for sd in d["sets"]:
                            lam, P, _ = place(sd, perm, e["m_finals"], 1e3)
                            r, rr = _label(n, P), _label(red, reduce_soft(P, k))
                            D = np.abs(np.array(r["c0"], float) - np.array(rr["c0"], float))
                            sl, dsl = slope_fit(lam, D)
                            rec.append({"lam": lam.tolist(), "c0": r["c0"], "c0_red": rr["c0"], "d_last": float(D[-1]),
                                        "slope": sl, "slope_err": dsl})
                        # slope 1 within 3 of its own fit errors (no tolerance of ours; design rev 4 to state it)
                        ok = all(x["d_last"] < 1e-3 and abs(x["slope"] - 1) <= 3 * x["slope_err"] for x in rec)
                        out["K2"][key] = {"reduced": red, "sets": rec, "pass": bool(ok)}
                    except LookupError as x:
                        out["K2"][key] = {"reduced": red, "skipped": str(x)}
                    except Exception:
                        out["K2"][key] = {"error": traceback.format_exc()[-600:]}
                    done(f"K2:{key}", out["K2"][key])
        # K4: b b~ -> gamma g on step 26's forward points, a soft photon added: a_inf(c0 - U_dl) as step 26
        if want("K4"):
            if late():
                skip(out["K4"], "K4")
            else:
                try:
                    out["K4"] = k4()
                except LookupError as x:
                    out["K4"] = {"skipped": str(x)}
                except Exception:
                    out["K4"] = {"error": traceback.format_exc()[-600:]}
                done("K4", out["K4"])
      except Exception:
        out["error"] = traceback.format_exc()[-1000:]
      finally:
        try:
            out["provenance"] = [_provenance(t0, head0, st0)]
        except Exception:
            out["provenance_error"] = traceback.format_exc()[-400:]
        print("SYNTH5C " + json.dumps(out), flush=True)
    return out


DEEP_POOL = "v4_bbx_zzz_nlo"
N_DEEP = 1.2e5   # the deeper points of the 100 TeV massive series (design rev 4's cost), sized from timing_deep


def timing_deep(dd, P0):
    """rev 5 (the design-reviewer's item 6): the deep-lambda series on v4_bbx_zzz_nlo at 100 TeV (LAM_DEEP to 1e-9),
    a soft and an MRK direction, both c sets: n_bad and time per point per lambda band (> 1e-6, (1e-7, 1e-6],
    <= 1e-7), each band labelled apart. MadLoop rescues an unstable point in quadruple precision by default, so the
    rescue at lambda <= 1e-7 shows as that band's n_bad (rescue failed) and its time per point against the shallow
    band's (the evaluator stores no return codes). sizing: N_DEEP points at the deep bands' mean time, CPU-h"""
    import time
    e = P0[DEEP_POOL]
    perm = orderings(e["pdg_ids"])[0]
    ds = directions_for([e["m_finals"][k - 2] / 1e5 for k in perm], dd, 1e5)
    pick = [next(d for d in ds if d["name"] == nm) for nm in ("soft", "MRK")]
    bands = {"gt1e-6": lambda l: l > 1e-6 * 1.0001, "1e-7_1e-6": lambda l: 1e-7 * 1.0001 < l <= 1e-6 * 1.0001,
             "le1e-7": lambda l: l <= 1e-7 * 1.0001}
    rec = {"pool": DEEP_POOL, "sqrts": 1e5, "directions": [d["bk"] for d in pick],
           "bands": {b: {"n": 0, "n_bad": 0, "s": 0.0} for b in bands}, "n_bad_by_lambda": {}}
    for d in pick:
        for sd in d["sets"]:
            lam, P, _ = place(sd, perm, e["m_finals"], 1e5)
            for b, f in bands.items():
                m = np.array([f(x) for x in lam], bool)
                if not m.any():
                    continue
                t1 = time.time()
                r = _label(DEEP_POOL, P[m])
                o = rec["bands"][b]
                o["n"], o["n_bad"], o["s"] = o["n"] + int(m.sum()), o["n_bad"] + r["n_bad"], o["s"] + time.time() - t1
                for x, c in zip(lam[m], r["c0"]):
                    k = f"{np.log10(x):.1f}"
                    rec["n_bad_by_lambda"][k] = rec["n_bad_by_lambda"].get(k, 0) + int(not np.isfinite(c))
    for o in rec["bands"].values():
        o["s_per_point"] = o["s"] / o["n"] if o["n"] else None
    deep = [rec["bands"][b] for b in ("1e-7_1e-6", "le1e-7") if rec["bands"][b]["n"]]
    if deep:
        spp = sum(o["s"] for o in deep) / sum(o["n"] for o in deep)
        rec["sizing"] = {"n_deep": N_DEEP, "s_per_point": spp, "cpu_h": N_DEEP * spp / 3600}
    return rec


RECORD_ITEMS = ("K4", "timing_deep")   # items whose dict is one record: a second call's replaces it whole


def merge_controls(old, new):
    """a second controls call's output (on the keys the first skipped, new["only"]) into the first's: keyed items
    (pools, K1, K2, K3, timing) per key; one-record items (K4, timing_deep) replaced whole, so no stale "skipped"
    stays beside the new record (the repo-reviewer at 58a899f6a, item 4); "skipped" keeps the first call's keys the
    second did not name, plus what the second skipped"""
    named = set(new.get("only") or [])
    for k, v in new.items():
        if k in RECORD_ITEMS:
            old[k] = v
        elif k == "skipped":
            keep = [x for x in old.get(k, []) if named and x not in named]
            old[k] = keep + [x for x in v if x not in keep]
        elif isinstance(v, dict) and isinstance(old.get(k), dict):
            old[k].update(v)
        elif k == "K1_pools":
            old[k] = sorted(set(old.get(k, [])) | set(v))
        elif k == "provenance":
            old[k] = old.get(k, []) + v
        else:
            old[k] = v
    if old.get("K1_pools"):
        old.pop("K1_error", None)
    return old


def from_partial(lines):
    """the output of a controls job killed before SYNTH5C (SIGKILL after Slurm's KillWait, a node lost), assembled
    from its SYNTH5P lines ({key: record}, key a pool, "frozen", "timing:<pool>", "timing_deep", "K1:<pool>",
    "K2:<key>", "K4"); marked "partial", with what it lacks (provenance) absent"""
    out = {"partial": "no SYNTH5C line: assembled from the SYNTH5P lines", "pools": {}, "K1": {}, "K2": {}, "K3": {},
           "K4": {}, "timing": {}, "skipped": []}
    for rec in lines:
        for key, v in rec.items():
            item, _, sub = key.partition(":")
            if key == "frozen":
                out.update(v)
            elif key in RECORD_ITEMS:
                out[key] = v
            elif sub and item in ("timing", "K1", "K2"):
                out[item][sub] = v
            else:
                out["pools"][key] = v
            if isinstance(v, dict) and v.get("skipped") == "time budget":
                out["skipped"].append(sub or key)
    return out


def accept_controls(d):
    """refuse (ValueError) a controls output that was not computed with the frozen P: a frozen_error, no frozen
    check at all (a partial output killed before it), or a freeze other than this checkout's (the repo-reviewer at
    58a899f6a, item 3)"""
    if d.get("frozen_error"):
        raise ValueError("controls output refused: P was not the frozen one on the site:\n" + d["frozen_error"])
    if not d.get("frozen_check"):
        raise ValueError("controls output refused: it carries no frozen check")
    if d["frozen_check"] != freeze_commit():
        raise ValueError(f"controls output refused: computed on the freeze {d['frozen_check']}, this checkout's is "
                         f"{freeze_commit()}")
    return d


def read_controls(d, only, f):
    """the local reader: d the job's SYNTH5C record, or {"partial_lines": [...]} from its SYNTH5P lines; refused
    unless accept_controls; merged into f's earlier output when only names the keys a first call skipped"""
    if "partial_lines" in d:
        d = from_partial(d["partial_lines"])
    accept_controls(d)
    if only and os.path.exists(f):
        d = merge_controls(json.load(open(f)), d)
    return d


def born_minimum(prep, m_finals, sqrts=1e3, n_start=5, seed=3, n_try=20000):
    """L11: min of B/median(B) over the BK variables at fixed sqrt s (Nelder-Mead on log x, from n_start physical
    starts; median over up to 300 physical points, three BK variables drawn and the fourth mid-band, n_try draws at
    most): (min ratio, its x, the number of points)"""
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
    for _ in range(n_try):   # 3 BK variables drawn, the 4th mid-band as everywhere else; capped (rev 4)
        x = [mp.mpf(float(v)) for v in np.exp(rng.uniform(np.log(1e-3), 0, 3))] + [mp.mpf(0)]
        bd = band(x, 3, m)
        if bd is None:
            continue
        x[3] = mid(bd)
        lx = np.log([float(v) for v in x])
        b = born(lx)
        if b is not None and b > 0:
            pts.append((lx, b))
        if len(pts) >= 300:
            break
    if len(pts) < n_start:
        return {"error": f"{len(pts)} physical points in {n_try} draws"}
    med = float(np.median([b for _, b in pts]))
    best = (np.inf, None)
    for lx, _ in pts[:n_start]:
        f = lambda v: np.log(b / med) if ((b := born(v)) or 0) > 0 else 50.0
        r = minimize(f, lx, method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-4})
        if r.fun < best[0]:
            best = (float(r.fun), np.exp(r.x).tolist())
    return {"min_over_median": float(np.exp(best[0])), "x": best[1], "n_points": len(pts)}


def k4(soft=1e-3):
    """K4: b b~ -> gamma g -> (gamma g) + a soft photon along y: the 2 -> 3 c0 - U_dl's a_inf on step 26's forward
    grid against step 26's own read of v4_bbx_ag_nlo (data/forward_synth_all.json), within 3 d. The photon scales with
    each point, E_k = soft v sqrt(s)/2 (|t| = v s): s_ik = 2 p_i.k <= 2 sqrt(s) E_k, so s_ik/|t| <= soft (1e-3) on
    every point of the grid (the beams' exactly soft/2), the photon always softer than the forward exchange"""
    from analysis.loop_r.forward_synth import events, V, a_inf
    ref = json.load(open(os.path.join(DATA, "forward_synth_all.json")))
    out = {}
    rs = 1e3
    for side in "tu":
        p22, v = events(rs, side, 0.0, 0.0, V)
        P = np.zeros((len(v), 5, 4))
        P[:, :2] = p22[:, :2]
        for i, vi in enumerate(v):
            k = soft * vi * rs / 2 * np.array([1.0, 0.0, 1.0, 0.0])
            Q = p22[i, 0] + p22[i, 1] - k
            M = np.sqrt(Q[0] ** 2 - Q[1:] @ Q[1:])
            pr, vk = events(M, side, 0.0, 0.0, np.array([vi]))   # the hard pair in Q's rest frame, boosted along Q
            assert len(vk) == 1
            bvec = Q[1:] / Q[0]
            g = 1 / np.sqrt(1 - bvec @ bvec)

            def boost(p):
                bp = p[1:] @ bvec
                return np.concatenate([[g * (p[0] + bp)], p[1:] + ((g - 1) * bp / (bvec @ bvec) + g * p[0]) * bvec])
            P[i, 2], P[i, 4], P[i, 3] = boost(pr[0, 2]), boost(pr[0, 3]), k   # hard photon 2, gluon 4, soft photon 3
        assert np.allclose(P[:, 0] + P[:, 1], P[:, 2:].sum(1), atol=1e-8 * rs)
        sik = np.array([[2 * (P[n, j, 0] * P[n, 3, 0] - P[n, j, 1:] @ P[n, 3, 1:]) for j in (0, 1, 2, 4)]
                        for n in range(len(v))])
        assert np.all(np.abs(sik) <= soft * v[:, None] * rs ** 2 * (1 + 1e-9)), "K4: soft photon not below |t|"
        r = _label("v4_bbx_aag_nlo", P)
        y = np.array(r["c0"], float) - np.array(r["Urun.dl"], float)
        q = a_inf(v, y)
        R = ref[f"v4_bbx_ag_nlo:{side}"]["1000"]
        q0 = a_inf(np.array(R["v"]), np.array(R["c0"], float) - np.array(R["Urun.dl"], float))
        out[side] = {"a_inf": q[0], "d": q[1], "ref_a_inf": q0[0], "ref_d": q0[1], "soft": soft,
                     "max_sik_over_t": float(np.max(np.abs(sik) / (v[:, None] * rs ** 2))),
                     "pass": bool(abs(q[0] - q0[0]) <= 3 * max(q[1], q0[1]))}
    return out


# ------------------------------------------------------------------------------------------------ the split-order job
MOV_DIR = os.path.join(DATA, "step28_mov_points")
MOV_OUT = "zz_mixed_order_virt_step28"
FOUR_Q = ["v4_ds_ds", "v4_dd_dd", "v4_bb_bb", "v4_db_bd"]   # the q q' 2 -> 2 sides whose c0(100) - c0(1 TeV) runs
MOV_SQRTS = (1e3, 1e5)
MOV_TOL = 0.05   # ours: a fit "follows" c* when |coef - c*| and its largest residual are within it (gg -> gg: 0.006, 0.013)


def mov_points():
    """the split-order job's placed points (design rev 5, item 5), data/step28_mov_points/<entry>.npz, p in the
    entry's row order and a key per point: the four q q' 2 -> 2 entries on forward_synth's v grid, both sides, at 1 and
    100 TeV (key side:sqrt s:log10 v); the 22 mixed-order 2 -> 3 pools' L1 series (every L1 direction, ordering and c
    set; LAM at both energies, so the two pair at equal lambda; key bk:ordering:set:sqrt s:log10 lambda)"""
    import yaml
    from analysis.loop_r.forward_synth import events, V
    virt = yaml.safe_load(open(os.path.join(ROOT, "recipes", "catalog_v4_loops.yaml")))["virt"]
    st0 = json.load(open(os.path.join(DATA, "step28_step0.json")))
    os.makedirs(MOV_DIR, exist_ok=True)
    dd = load_directions()
    n_all = {}
    for nm in FOUR_Q:
        p, k = [], []
        for rs in MOV_SQRTS:
            for side in "tu":
                q, v = events(rs, side, 0.0, 0.0, V)
                p.append(q)
                k += [f"{side}:{rs:g}:{np.log10(x):.1f}" for x in v]
        np.savez_compressed(os.path.join(MOV_DIR, f"{nm}.npz"), p=np.concatenate(p), key=np.array(k))
        n_all[nm] = len(k)
    for name in st0["mixed_order"]:
        e = pools()[name]
        nm = e["virt_base"]
        pdg = [int(x) for x in e["pdg_ids"]]
        assert pdg == [int(x) for x in virt[nm]["pdg_ids"]], f"{name}: the pool's row is not {nm}'s"
        p, k = [], []
        for rs in MOV_SQRTS:
            for perm in orderings(pdg):
                for d in directions_for([e["m_finals"][j - 2] / rs for j in perm], dd, rs):
                    if stratum(d, perm, pdg) != "L1":
                        continue
                    bk = ",".join(f"{x:g}" for x in d["bk"])
                    for si, sd in enumerate(d["sets"]):
                        lam, P, _ = place(sd, perm, e["m_finals"], rs, lam=LAM)
                        p.append(P)
                        k += [f"{bk}:{''.join(map(str, perm))}:{si}:{rs:g}:{np.log10(x):.1f}" for x in lam]
        np.savez_compressed(os.path.join(MOV_DIR, f"{nm}.npz"), p=np.concatenate(p), key=np.array(k))
        n_all[nm] = len(k)
    assert sorted(n_all) == sorted(st0["split_order_job"]["entries"])
    json.dump(n_all, open(os.path.join(MOV_DIR, "counts.json"), "w"), indent=1)
    print(json.dumps({"points": sum(n_all.values()), "max_per_entry": max(n_all.values())}))


MOV_SITE = r'''
import json, os, sys
import numpy as np
r = json.load(open(os.path.join(os.environ["SCRATCH"], sys.argv[1], "results.json")))
a = 0.118 / (2 * np.pi)
out = {}
for nm, e in r["evals"].items():
    A = np.array([x["ans"] for x in e.get("rows", [])], float)   # (points, columns, born/fin/e1/e2)
    if not len(A):
        out[nm] = {"errors": e.get("errors"), "points": 0}
        continue
    with np.errstate(all="ignore"):
        c0 = np.where(A[:, :, 0] != 0, A[:, :, 1] / A[:, :, 0] / a, np.nan)
        share = A[:, :, 0] / A[:, :1, 0]
    out[nm] = {"keys": e["keys"], "split_orders": e.get("split_orders"), "errors": e.get("errors"),
               "rc": [x["rc"] for x in e["rows"]], "c0": np.round(c0, 9).tolist(), "share": np.round(share, 9).tolist()}
print("SYNTH5M " + json.dumps({"builds": {k: {x: v.get(x) for x in ("built", "why", "du_kb", "build_s")}
                                          for k, v in r["builds"].items()}, "entries": out}).replace("NaN", "null"))
'''


def _fit_vp(lv, D):
    """top_vp.py's fit, D = c [P(v s_100/m_t^2) - P(v s_1/m_t^2)] + k on log10 v: (coef, const, max_resid, spread)"""
    from analysis.loop_r.top_vp import P as Psp, MT
    F = np.array([Psp(10 ** x * 1e10 / MT ** 2) - Psp(10 ** x * 1e6 / MT ** 2) for x in lv])
    A = np.vstack([F, np.ones_like(F)]).T
    c, k = np.linalg.lstsq(A, D, rcond=None)[0]
    return {"coef": float(c), "const": float(k), "max_resid": float(np.abs(A @ [c, k] - D).max()),
            "spread": float(np.ptp(D)), "n": len(lv)}


ML_STAB = 1e-3   # MadLoop's default MLStabThres: the relative precision it accepts a point at (MadLoopParams.dat)


def _order_b(o):
    """b_k of a squared split order of the [virt=QCD] interference: (its QCD power - 2)/2, the g_s power the order's
    squared Born carries per amplitude (interference powers on 2 -> 2: QCD^6 -> 2, QCD^4 -> 1, QCD^2 -> 0)"""
    return (o.get("QCD", 0) - 2) / 2


def _pure_qcd(so):
    """1-based column of the pure-QCD squared order: the highest QCD power among orders with no QED (MadLoop lists
    split orders as {"QCD": k} alone when the total coupling order is fixed, so QED absent is not QED 0 alone)"""
    c = [(o.get("QCD", 0), k + 1) for k, o in enumerate(so) if o.get("QED", 0) == 0]
    return max(c)[1] if c else None


def mov_release(raw, ref=None):
    """the split-order read and its release rule (design rev 5b, pre-registered before the job). Per 2 -> 2 side and
    squared split order k: c0_k over the order's own Born, D_k(v) = c0_k(100 TeV) - c0_k(1 TeV), fitted as top_vp.py.
     1. Consistency: the sum column per point against the production labels at the same v (forward_synth_all.json):
        |c0_job - c0_prod| <= ML_STAB |c0_prod| (identical builds at identical points agree to ~1e-9: the s-channel
        check, const - 4 dRe P_T <= 4e-9 on six sides); else "inconsistent: not read", the per-point differences by
        key recorded, next attempt named.
     2. On a quark-quark gluon-exchange side the pure-QCD order is predicted +4 (rule (a): two quark ends; rule (b):
        2 (b - n_g) = 4): following +4 (|coef - 4| and its residual <= MOV_TOL) confirms it; following 0 or -4
        contradicts both rules and arXiv:1103.0621 (B.5, B.7): G then lists every case at the next freeze and the
        cause is a next attempt; following none is unexplained (listed).
     3. Each mixed order k is predicted 2 (b_k - n_g) (our derivation from B.5, B.7 and 1405.0301): followed or
        listed with the order named.
    Release: the quark-quark space-like case set to +4 when every such side confirms it"""
    ref = ref or json.load(open(os.path.join(DATA, "forward_synth_all.json")))
    sides, conf = {}, []
    for nm in FOUR_Q:
        e = raw["entries"].get(nm)
        if not e or not e.get("keys"):
            sides[nm] = {"verdict": "not run", "errors": (e or {}).get("errors")}
            conf.append("not run")
            continue
        so = e["split_orders"] or []
        qcd = _pure_qcd(so)
        c0 = np.array(e["c0"], float)
        idx = {tuple(k.split(":")): i for i, k in enumerate(e["keys"])}
        pdg = {"v4_ds_ds": [1, 3, 1, 3], "v4_dd_dd": [1, 1, 1, 1], "v4_bb_bb": [5, 5, 5, 5], "v4_db_bd": [1, 5, 5, 1]}[nm]
        n_g = sum(x == 21 for x in pdg)
        for side, X in (("t", 2), ("u", 3)):
            key = f"{nm}:{side}"
            lv = sorted({float(k[2]) for k in idx if k[0] == side})
            ok = [(x, idx[(side, "1000", f"{x:.1f}")], idx[(side, "100000", f"{x:.1f}")]) for x in lv
                  if (side, "1000", f"{x:.1f}") in idx and (side, "100000", f"{x:.1f}") in idx]
            rec = {"orders": so}
            # 1. the sum column against the production labels, per point
            R = ref.get(f"{nm}_nlo:{side}", {})
            bad = []
            for rs in ("1000", "100000"):
                prod = dict(zip(np.round(np.log10(R.get(rs, {}).get("v", [])), 1), R.get(rs, {}).get("c0", [])))
                for x in lv:
                    i = idx.get((side, rs, f"{x:.1f}"))
                    p = prod.get(round(x, 1))
                    if i is None or p is None or not np.isfinite(p):
                        continue
                    if not abs(c0[i, 0] - p) <= ML_STAB * abs(p):
                        bad.append({"key": f"{side}:{rs}:{x:.1f}", "job": float(c0[i, 0]), "production": float(p)})
            if bad or not R:
                rec.update(verdict="inconsistent with the production labels: not read", differences=bad,
                           next_attempt="diff the job's Cards/param_card.dat and MadLoopParams.dat against the "
                                        "production standalone's of this entry, and the mu_R^2 and alpha_s each "
                                        "side passes (eval_one: 0.118 at mu_R^2 = s), then rerun the chunks")
                sides[key] = rec
                conf.append("inconsistent")
                continue
            lvv = np.array([x for x, _, _ in ok])
            rec["per_order"] = {}
            for col in range(c0.shape[1]):
                D = np.array([c0[j, col] - c0[i, col] for _, i, j in ok])
                if not np.all(np.isfinite(D)):
                    continue
                o = so[col - 1] if 0 < col <= len(so) else None
                lab = "sum" if col == 0 else " ".join(f"{a}^{v}" for a, v in o.items()) if o else f"col {col}"
                f = _fit_vp(lvv, D)
                if o is not None:
                    c = 2 * (_order_b(o) - n_g)
                    f["predicted"] = c
                    f["follows"] = abs(f["coef"] - c) <= MOV_TOL and f["max_resid"] <= MOV_TOL
                rec["per_order"][lab] = f
            fq = rec["per_order"].get(" ".join(f"{a}^{v}" for a, v in so[qcd - 1].items())) if qcd else None
            follows = next((c for c in (4.0, 0.0, -4.0) if fq and abs(fq["coef"] - c) <= MOV_TOL
                            and fq["max_resid"] <= MOV_TOL), None)
            qlab = " ".join(f"{a}^{v}" for a, v in so[qcd - 1].items()) if qcd else None
            mixed = [lab for lab in rec["per_order"] if lab not in ("sum", qlab)]
            rec["qcd_follows"] = follows
            rec["gluon_exchange"] = pdg[0] == pdg[X]
            v = [f"not a gluon-exchange side (rule 2 does not apply): pure-QCD order follows "
                 f"{follows:+g}" if follows is not None else "not a gluon-exchange side: pure-QCD order listed"]
            if rec["gluon_exchange"]:
                v = ["pure-QCD order follows +4: confirmed" if follows == 4.0 else
                 f"pure-QCD order follows {follows:+g}: contradicts both rules and arXiv:1103.0621 (B.5, B.7)"
                 if follows is not None else "pure-QCD order unexplained: listed"]
            v += [f"{lab} follows 2 (b_k - n_g) = {rec['per_order'][lab]['predicted']:+g}" if
                  rec["per_order"][lab].get("follows") else f"{lab} listed (not 2 (b_k - n_g))" for lab in mixed]
            rec["verdict"] = "; ".join(v)
            if rec["gluon_exchange"]:
                conf.append("+4" if follows == 4.0 else "contradicts" if follows is not None else "unexplained")
            sides[key] = rec
    every = "contradicts" in conf
    released = bool(conf) and all(c == "+4" for c in conf)
    l1 = {nm: {"points": len(e.get("keys") or []), "errors": e.get("errors"),
               "qcd_order": (lambda so, q: so[q - 1] if q else None)(e.get("split_orders") or [],
                                                                      _pure_qcd(e.get("split_orders") or []))}
          for nm, e in raw["entries"].items() if nm not in FOUR_Q}
    return {"sides": sides, "quark_quark_spacelike": 4.0 if released else None, "list_every_case": every,
            "release": "the quark-quark space-like case is set to +4 at the rev 6 freeze; L1 on the 22 pools is read "
                       "on the pure-QCD order's c0 of this job" if released else
                       "a side contradicts both rules: at the rev 6 freeze G lists every top case; the cause is a "
                       "next attempt" if every else
                       "not read: rerun the split-order chunks per next_attempt; the controls job waits"
                       if any(c in ("inconsistent", "not run") for c in conf) else
                       "nothing released: the quark-quark space-like case stays listed; the controls job goes on rev 5",
            "l1_entries": l1}


SITE = r'''
import sys
from analysis.loop_r.synth5 import controls
controls(sys.argv[1:])   # prints SYNTH5C itself, whatever happens
'''


def _selftest_controls_fixes():
    """the repo-reviewer's FIX at 58a899f6a, items 1-4, each replayed on what it found"""
    import subprocess
    import sysconfig
    import tempfile
    for d in (ROOT, os.path.join(ROOT, "tools")):
        if d not in sys.path:
            sys.path.insert(0, d)
    import datagen
    import mg5_pipeline_final as mg
    from nlo_virtual_pipeline import VIRT_PROCESSES
    # (1) a shared standalone is never rebuilt: _label refuses one not ready, and nothing calls a build on it
    name = "v4_bbx_aag_nlo"
    want = VIRT_PROCESSES[mg.PROCESSES[name]["virt_base"]]["mg5"].strip()
    builds, wd0, ens0 = [], mg.WORK_DIR, datagen.ensure_virt_backend
    with tempfile.TemporaryDirectory() as tmp:
        mg.WORK_DIR = tmp
        datagen.ensure_virt_backend = lambda n: builds.append(n) or os.makedirs(datagen._virt_standalone_dir(n))
        try:
            sa = datagen._virt_standalone_dir(name)
            refused = lambda: _raises(LookupError, _label, name, np.zeros((1, 5, 4)))
            assert refused() and not os.path.exists(sa) and not builds                # absent: refused, not built
            os.makedirs(os.path.join(sa, "SubProcesses", "P0_x"))
            open(os.path.join(sa, "SubProcesses", "P0_x", "matrix2py" + sysconfig.get_config_var("EXT_SUFFIX")),
                 "w").close()
            assert refused() and not builds                                           # uncertified: refused
            open(os.path.join(sa, ".certified"), "w").write("generate x > y [virt=QCD]\n")
            assert refused() and "certified for" in datagen.virt_backend_ready(name)[1]    # certified for another
            open(os.path.join(sa, ".certified"), "w").write(want + "\n")
            open(os.path.join(sa, ".mg5_string"), "w").write("generate x > y\n")
            assert refused() and "built from" in datagen.virt_backend_ready(name)[1]   # built from another string
            open(os.path.join(sa, ".mg5_string"), "w").write(want + "\n")
            assert datagen.virt_backend_ready(name) == (True, "")
            assert _build_if_absent(name) == 0.0 and not builds                       # present: never rebuilt
            import shutil
            shutil.rmtree(sa)
            _build_if_absent(name)
            assert builds == [name]                                                   # absent: built once
        finally:
            mg.WORK_DIR, datagen.ensure_virt_backend = wd0, ens0
    # (2) SIGTERM at the wall limit still prints SYNTH5C (the finally runs), and a second one cannot stop it
    code = ("import json, sys, time\nsys.path.insert(0, %r)\nfrom analysis.loop_r import synth5 as S\nout = {}\n"
            "with S._term_exits(out):\n    try:\n        print('READY', flush=True)\n        time.sleep(60)\n"
            "    finally:\n        import os, signal\n        os.kill(os.getpid(), signal.SIGTERM)\n"
            "        print('SYNTH5C ' + json.dumps(out), flush=True)\n" % ROOT)
    pr = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert pr.stdout.readline().strip() == "READY"
    pr.terminate()
    o = pr.communicate(timeout=30)[0]
    assert pr.returncode == 143 and json.loads(o.split("SYNTH5C ", 1)[1])["terminated"].startswith("SIGTERM"), o
    # the reader falls back to the SYNTH5P lines of a killed job
    fc = freeze_commit()
    part = from_partial([{"frozen": {"frozen_check": fc}}, {"timing:v4_bbx_aag_nlo": {"n": 3}},
                         {"v4_bg_abg_nlo": {"skipped": "time budget"}}, {"K4": {"t": {"pass": True}}}])
    assert part["timing"]["v4_bbx_aag_nlo"] == {"n": 3} and part["skipped"] == ["v4_bg_abg_nlo"] and part["partial"]
    assert accept_controls(part) is part
    # (3) an output carrying frozen_error, no frozen check, or another freeze is refused
    for bad in ({"frozen_error": "AssertionError"}, {"frozen_check": fc, "frozen_error": "x"}, {}, {"frozen_check": "0"}):
        assert _raises(ValueError, accept_controls, bad), bad
    assert _raises(ValueError, read_controls, {"partial_lines": [{"K4": {}}]}, [], "/nonexistent")
    # (4) K4 replaced whole (no stale "skipped"); "skipped" keeps the first call's keys the second did not name
    m = merge_controls({"K4": {"skipped": "time budget"}, "skipped": ["a", "b", "K4"], "pools": {"a": {"x": 1}}},
                       {"K4": {"t": {"pass": True}}, "only": ["a", "K4"], "skipped": [], "pools": {"a": {"x": 2}}})
    assert m["K4"] == {"t": {"pass": True}} and m["skipped"] == ["b"] and m["pools"]["a"] == {"x": 2}
    assert merge_controls({"skipped": ["a"]}, {"only": [], "skipped": ["c"]})["skipped"] == ["c"]
    # the re-freeze path: refused without --refreeze, and after results were read on the freeze
    global READ_FILES, CALIBRATION_FILES
    rf, cf = READ_FILES, CALIBRATION_FILES
    try:
        assert _raises(SystemExit, write_pred)
        with tempfile.NamedTemporaryFile(dir=DATA) as t:
            READ_FILES = (os.path.relpath(t.name, ROOT),)
            assert _raises(SystemExit, write_pred, "rev test")
            READ_FILES, CALIBRATION_FILES = (), (os.path.relpath(t.name, ROOT),)   # rev 5b: an uncommitted input
            assert _raises(SystemExit, write_pred, "rev test")
    finally:
        READ_FILES, CALIBRATION_FILES = rf, cf


def _raises(exc, f, *a):
    try:
        f(*a)
    except exc:
        return True
    return False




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
    # rev 4: (P) only when G carries a term beyond U_dl; U's own part (beyond dl) alone is (iv), named
    assert outcome((0.58, 0.005), 0.58, aG=(0.0, 0.001), aU={"soft": (-0.58, 0.002), "fwd": (0.0, 0.001)}) == "iv: soft"
    assert outcome((1.33, 0.005), 4 / 3, aG=(1.33, 0.001), aU={"fwd": (0.0, 0.001)}) == "P"
    assert outcome((1.0, 0.005), 1.0, aG=(0.5, 0.001), aU={"soft": (-0.5, 0.001)}) == "P+iv: soft"
    # rev 4 gap 7: d_b without the sets' spread when P_b differs between sets
    two = [(LAM, 0.5 * Lr ** 2 + 1 * Lr), (LAM, 0.5 * Lr ** 2 + 3 * Lr)]
    assert abs(combine(two)[1][1] - 1.0) < 1e-6 and combine(two, b_spread=False)[1][1] < 1e-6 and b_sets_differ(two)
    assert b_verdicts([(LAM, 0 * Lr + 1), (LAM, 0 * Lr + 2)])[1] == "ii"
    sl, dsl = slope_fit(LAM, LAM)
    assert abs(sl - 1) < 1e-9 and dsl < 1e-9
    # rev 4 gap 4: L6 by beam
    tg = lambda coll, soft=(): {"tags": {"coll": coll, "soft": list(soft)}}
    assert l6_kind(tg([[0, 2], [1, 4]])) == "two beams" and l6_kind(tg([[0, 2], [0, 3]])) == "one beam"
    assert l6_kind(tg([[0, 2], [2, 3]])) == "one beam" and l6_kind(tg([[2, 3]], [4])) == "other"
    # rev 5, the top term per measured case: q-q time-like +4 Re P_T, q-g 0, g-g space-like -4 P, where rule (b)
    # 2 (b - n_g) agrees; the rest listed at 100 TeV, d + a_bound at 10 TeV, left out at 1 TeV
    from analysis.loop_r.top_vp import P as Psp, P_T, MT, a_bound
    Ph = np.zeros((1, 5, 4))
    Ph[0, 0], Ph[0, 1] = [5e4, 0, 0, 5e4], [5e4, 0, 0, -5e4]
    q2 = np.array([1e6])
    assert abs(top_vp(Ph, [(q2, True, ("q", "q"))], 2, 0)[0][0] - 4 * P_T(1e6 / MT ** 2)) < 1e-12
    assert abs(top_vp(Ph, [(q2, False, ("g", "g"))], 2, 4)[0][0] + 4 * Psp(1e6 / MT ** 2)) < 1e-12
    assert top_vp(Ph, [(q2, False, ("q", "g"))], 2, 2)[0][0] == 0 and top_vp(Ph, [(q2, True, ("g", "q"))], 2, 2)[0][0] == 0
    assert top_vp(Ph, [(q2, True, ("q", "q"))], 3, 1)[0] is not None       # q q~ -> q' q~' g: (a) = (b) = +4
    for props, b, ng in (([(q2, False, ("q", "q"))], 2, 0), ([(q2, True, ("q", "q"))], None, 0),
                         ([(q2, True, ("q", "q"))], 2, 2), ([(q2, False, ("g", "?"))], 2, 2)):
        assert top_vp(Ph, props, b, ng)[0] is None   # unmeasured, rule (b) undefined, (a) != (b), an end unknown
        t10 = top_vp(Ph / 10, props, b, ng)
        assert t10[0][0] == 0 and abs(t10[1] - a_bound(1e4)) < 1e-12 and 0.003 < t10[1] < 0.0035
        t1 = top_vp(Ph / 100, props, b, ng)
        assert t1[0][0] == 0 and t1[1] == 0.0
    r = top_vp(Ph, [(q2, True, ("q", "q")), (q2, False, ("q", "q"))], 2, 0)
    assert r[0] is None and [x["used"] for x in r[2]] == [True, False] and r[2][1]["rule_a"] == 4.0
    assert r[3]["b"] is not None and abs(r[3]["a"][0] - 4 * P_T(1e6 / MT ** 2) - 4 * Psp(1e6 / MT ** 2)) < 1e-12
    assert _coll_props(Ph, 2, 3, [2, -2, 21, 21, 23], False)[0][1:] == (True, ("g", "q"))
    assert _coll_props(Ph, 2, 3, [21, 21, 21, 21, 23], False)[0][2] == ("g", "?")
    assert _coll_props(Ph, 0, 2, [2, -2, 2, 23, 23], True)[0][1:] == (False, ("q", "q"))
    # the repo-reviewer's FIX at 58a899f6a, each finding replayed
    _selftest_controls_fixes()
    # rev 5b item 3: the split-order read's pre-registered release rule on made-up columns
    from analysis.loop_r.top_vp import P as Psp, MT
    from analysis.loop_r.forward_synth import V

    def raw_of(cq, cw, shift=0.0):
        ent, ref = {}, {}
        for nm in FOUR_Q:
            keys, c0 = [], []
            for rs in MOV_SQRTS:
                for side in "tu":
                    for v in V:
                        q, w = cq * Psp(v * rs ** 2 / MT ** 2) + 1.0, cw * Psp(v * rs ** 2 / MT ** 2) - 0.5
                        keys.append(f"{side}:{rs:g}:{np.log10(v):.1f}")
                        c0.append([0.9 * q + 0.1 * w, q, w])
                        ref.setdefault(f"{nm}_nlo:{side}", {}).setdefault(f"{rs:g}", {"v": [], "c0": []})
                        ref[f"{nm}_nlo:{side}"][f"{rs:g}"]["v"].append(v)
                        ref[f"{nm}_nlo:{side}"][f"{rs:g}"]["c0"].append(0.9 * q + 0.1 * w + shift)
            ent[nm] = {"keys": keys, "split_orders": [{"QCD": 6, "QED": 0}, {"QCD": 4, "QED": 2}], "c0": c0}
        return {"entries": ent}, ref
    rel = mov_release(*raw_of(4.0, 2.0))
    assert rel["quark_quark_spacelike"] == 4.0 and not rel["list_every_case"], rel["release"]
    assert rel["sides"]["v4_dd_dd:t"]["verdict"] == ("pure-QCD order follows +4: confirmed; QCD^4 QED^2 follows "
                                                     "2 (b_k - n_g) = +2")
    # the job's own format: orders as {"QCD": k} alone, pure QCD the highest power, listed last (2026-12-21 misfire)
    assert _pure_qcd([{"QCD": 2}, {"QCD": 4}, {"QCD": 6}]) == 3
    assert _pure_qcd([{"QCD": 6, "QED": 0}, {"QCD": 4, "QED": 2}]) == 1 and _pure_qcd([]) is None
    rel = mov_release(*raw_of(-4.0, 0.7))
    assert rel["quark_quark_spacelike"] is None and rel["list_every_case"]
    assert rel["sides"]["v4_dd_dd:t"]["verdict"].endswith("QCD^4 QED^2 listed (not 2 (b_k - n_g))")
    rel = mov_release(*raw_of(4.0, 2.0, shift=0.01))
    assert rel["quark_quark_spacelike"] is None and rel["sides"]["v4_dd_dd:t"]["differences"]
    assert rel["release"].startswith("not read: rerun the split-order chunks"), rel["release"]   # never "nothing released"
    # the controls job's pieces: the sidecar resolver on a fake tree, the chunked reach, the merge, K4's placement
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        e = lambda loop: {"subprocesses": [{"diagrams": [{"edges": [{"pdg": 6, "external": False, "in_loop": loop}]}]}]}
        json.dump(e(True), open(os.path.join(tmp, "v4_bbx_aag_nlo.diagrams.json"), "w"))
        json.dump(e(False), open(os.path.join(tmp, "v4_bbx_aag.diagrams.json"), "w"))   # the tree sidecar: never read
        pth, js = loop_sidecar("v4_bbx_aag_nlo", tmp)
        assert pth.endswith("v4_bbx_aag_nlo.diagrams.json") and js is not None
        assert loop_sidecar("v4_bbx_aa_nlo", tmp)[1] is None   # no prefix match
        json.dump(e(False), open(os.path.join(tmp, "v4_bbx_aa_nlo.diagrams.json"), "w"))
        try:
            loop_sidecar("v4_bbx_aa_nlo", tmp)
            raise RuntimeError("a sidecar with no in_loop edge was accepted")
        except AssertionError:
            pass
        ev = np.random.default_rng(1).uniform(0.1, 1, (7, 21))
        np.save(os.path.join(tmp, "ev.npy"), ev)
        pd = [((2, 3, 4), load_directions()["directions"][:5])]
        assert reach_depth(os.path.join(tmp, "ev.npy"), pd, chunk=2) == reach_depth(os.path.join(tmp, "ev.npy"), pd)
    m = merge_controls({"pools": {"a": {"x": 1}}, "K1_pools": ["a"], "provenance": [1], "skipped": ["b"]},
                       {"pools": {"b": {"x": 2}}, "K1_pools": ["b"], "provenance": [2], "skipped": []})
    assert set(m["pools"]) == {"a", "b"} and m["K1_pools"] == ["a", "b"] and m["provenance"] == [1, 2] and not m["skipped"]
    lab = globals()["_label"]

    def fake(n, P, **k):   # K4's placement asserts momentum conservation and s_ik <= 1e-3 |t| before labelling
        raise StopIteration(P.shape)
    globals()["_label"] = fake
    try:
        k4()
    except StopIteration as x:
        assert x.args[0][1:] == (5, 4)
    finally:
        globals()["_label"] = lab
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
    G = [guess(d, (2, 3, 4), pdg, x[1], b_born=1)[0] for x in pl]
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
                            "directions, and a growing term needs a degenerating ratio, a Born zero or a Landau singularity "
                            "(rev 4: or the ratio m_t^2/q^2 of an internal gluon's virtuality, the top VP below).",
        "top_vp": "rev 5b: the top quark in c0 at |q^2| >> m_t^2. Established: MadLoop subtracts massive modes at "
                  "zero momentum (Hirschi et al. arXiv:1103.0621 sect. 3.2.2, App. B.2); its heavy-flavour UV "
                  "counterterms carry b |A0|^2 (4/(3 eps)) T_F (mu_R^2/m_t^2)^eps in the alpha_s counterterm (eq. "
                  "(B.5), b the g_s power of the Born amplitude) and -n_g |A0|^2 (4/(3 eps)) T_F (mu_R^2/m_t^2)^eps in "
                  "the gluon wave function (eq. (B.7), n_g the external gluons), which cancel when b = n_g; so the "
                  "per-process coefficient is 2 (b - n_g) in units of P: an evaluator scheme choice, not a new "
                  "universal term; above m_t the top acts as a light flavour whose subtraction is not MS-bar (ours). "
                  "Measured on 2 -> 2 (data/top_vp.json @22048cc60, D = c0(100 TeV) - c0(1 TeV)): q q~ -> q' q~' +4 "
                  "dRe P_T(s/m_t^2) to 4e-9, q g 0, g q~ -> g q~ / g g -> q q~ 0, g g -> g g:t -3.994 dP(|t|/m_t^2): "
                  "all 2 (b - n_g). Open: the propagator shape (which q^2 enters P) in 2 -> 3, the quark-quark "
                  "space-like sides (Borns mixing QCD and EW: the split-order job), the legacy uubar_ddbar 12.414. "
                  "Next reading: MG5_aMC arXiv:1405.0301 (near eq. (2.81), App. D). G sets the measured case where "
                  "rule (b) agrees (synth5.top_vp)."},
    "per_limit": {
        "L1": {"one_loop": "Del Duca-Schmidt hep-ph/9810215 eq. (oneloop) (2 -> 3 MRK, gluon exchange, dispersive part; "
                           "impact factors eq. (vert), quark hep-ph/9711309 eq. (lqver), Lipatov vertex eq. (looplip)); "
                           "only the [8a,8a] part interferes with the tree at one loop (arXiv:2412.20578; our reading); "
                           "reggeized quark: Fadin-Sherman 1976-77, Bogdan-Fadin hep-ph/0601117, one-loop quark "
                           "trajectory hep-ph/0201240 eq. (delt) = the gluon's with C_A -> C_F",
               "P": "pred_regge: MRK from eq. (oneloop) with C_x per gap from the point's cc (gluon exchange in both gaps "
                    "and a central gluon only; else not set); QMRK by H0 (c0 - U_dl -> C_x L_g^2) where the forward "
                    "cluster keeps its shape (its invariants at the gap's |t| rate), else not set",
               "P_rev4": "quark-exchange MRK (rev 4, gap 6): H0 per gap whatever the exchange, G = U_dl + sum_g C_x(g) "
                         "ln^2(s_g/|t_g|), s_g = s_34 / s_45, C_x from the cc and only where each gap is a single gluon "
                         "(C_A) or quark (C_F) exchange (else listed); the reggeized quark is Bogdan-Fadin's; our "
                         "inference. Every gluon-exchange gap adds its top VP (top_vp)",
               "P_b": "eq. (oneloop)'s single logs where both gaps exchange gluons between gluon or quark legs; else listed "
                      "(quark-exchange MRK: listed)",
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
               "P": "pred_collinear: (C_P - C_i - C_j)/2 = <T_i.T_j>, U_dl's own coefficient, so 0; plus the top VP of "
                    "the splitting's gluon (time-like g -> q q~ / g g: +4 Re P_T(s_ij/m_t^2); space-like g -> g g: -4 "
                    "P(s_ij/m_t^2); space-like with a quark: listed above 1.5 TeV)",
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
               "P": "rev 4 (gap 4), split by beam (synth5.l6_kind): one final collinear to each beam is two "
                    "independent space-like single splittings, P = 0 from L4's source (CdFR, one beam each), G = the sum "
                    "of the two pred_collinear (our inference); two finals collinear to one beam (triple collinear, "
                    "space-like): not set, listed (Czakon-Sapeta arXiv:2204.11801 the next attempt if a term shows). "
                    "Double soft is not reachable at fixed sqrt s >> M_V with three finals; the double initial-collinear "
                    "limit of u d~ -> g g W+ exists only with the W mass (mass-only directions)",
               "P_b": "two beams: L4's; one beam: not set",
               "two_loop": "two-loop triple collinear: partial (Czakon-Sapeta arXiv:2204.11801 lists what is known)"},
        "L7": {"one_loop": "no theorem", "P": "0 (a nonzero read is (i) by construction)", "P_b": "0",
               "two_loop": "none"},
        "L8": {"one_loop": "massless: scale invariance (K1); colourless massive finals: no collinear singularity",
               "P": "0", "P_b": "rev 4: the top VP's slope in ln(s/m_t^2) per dominant internal gluon propagator, "
                                "4 x (1/6) = 2/3 in size (P(x) -> ln x/6 - 5/18): +2/3 time-like (the s-channel "
                                "measurement), -2/3 space-like between gluons (gg -> gg:t); listed where no single "
                                "channel dominates", "two_loop": "-"},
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
    "two_loop_decoupling": "rev 4: Chetyrkin-Kniehl-Steinhauser hep-ph/9706430 eqs. (9)-(10), pole mass M_h, a = "
                           "alpha_s/pi, L_h = ln(mu^2/M_h^2): a^(n_l)/a^(n_f) = 1 - a L_h/6 + a^2 (L_h^2/36 - (19/24) L_h "
                           "+ C_2), C_2 = -7/24 (MS-bar mass: eqs. (6)-(7), c_2 = 11/72). They state their c_2 agrees "
                           "with Larin-van Ritbergen-Vermaseren (Nucl. Phys. B438 (1995) 278) and disagrees with "
                           "Bernreuther-Wetzel (Nucl. Phys. B197 (1982) 228), the reviewer's citation, not on arXiv, not "
                           "read here.",
    "two_loop_field_decoupling": "rev 5b: Chetyrkin-Kniehl-Steinhauser hep-ph/9708255 App. B eq. (B.2), N_c = 3, "
                                 "covariant gauge, a = alpha_s^(n_f)(mu)/pi, L = ln(mu^2/m_h^2): quark field zeta_2 "
                                 "= 1 + a^2 (5/144 - L/12) + O(a^3) (no one-loop term), gluon field zeta_3 = 1 + a "
                                 "L/6 + a^2 (91/1152 + (29/96) L + (3/32) L^2) + O(a^3); both gauge dependent ('Of "
                                 "course, zeta_2 and zeta_3 are both gauge dependent'; the xi terms enter at a^3). "
                                 "Text: analysis/loop_r/given/cks_hep-ph_9708255.txt:1524-1580.",
    "notes": "texts read from arXiv TeX sources (scratchpad p/src_*); equation names are the TeX \\label names; "
             "readings marked 'ours' are inferences, not quotes"}


def write_pred(refreeze=None):
    """data/step28_pred.json: per stratum the published term, its completeness claim, P and P_b (the rule and the
    function of this file that evaluates it on the stored points against each U), the top term's record, the two-loop
    record; and the numbers on the pools whose Born has one colour structure (loop_factor's closed form), placed at
    sqrt s = 1 TeV. Refused once a committed pred.json carries its hashes, except as an explicit re-freeze
    (refreeze = the new rev's label): recorded in pred.json with the superseded freeze's commit and rev, so the old P
    stays in git history and the change is visible; refused too once results were read on a freeze (READ_FILES)"""
    import subprocess
    rel = os.path.relpath(PRED, ROOT)
    head = subprocess.run(["git", "show", f"HEAD:{rel}"], capture_output=True, text=True, cwd=ROOT)
    old = json.loads(head.stdout) if head.returncode == 0 else {}
    sup = list(old.get("supersedes", []))
    if "frozen_sha256" in old:
        if not refreeze:
            sys.exit(f"write_pred: {rel} is committed with its hashes at {freeze_commit()}: P is frozen; a re-freeze "
                     "is explicit: python3 analysis/loop_r/synth5.py pred --refreeze <rev label>")
        read = [f for f in READ_FILES if os.path.exists(os.path.join(ROOT, f))]
        if read:
            sys.exit(f"write_pred: results were read on the freeze {freeze_commit()} ({read}): P is never re-frozen "
                     "after its results are seen")
        if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode:
            sys.exit(f"write_pred: {rel} differs from HEAD's: commit or restore it before a re-freeze")
        if refreeze == old.get("freeze_rev"):
            sys.exit(f"write_pred: the freeze {freeze_commit()} already carries the label {refreeze!r}")
    calib = []
    for f in CALIBRATION_FILES:
        if os.path.exists(os.path.join(ROOT, f)):
            tracked = subprocess.run(["git", "ls-files", "--error-unmatch", f], cwd=ROOT, capture_output=True)
            if tracked.returncode or subprocess.run(["git", "diff", "--quiet", "HEAD", "--", f], cwd=ROOT).returncode:
                sys.exit(f"write_pred: the calibration input {f} must be committed before a freeze uses it")
            calib.append({"file": f, "sha256": _sha(open(os.path.join(ROOT, f), "rb").read()),
                          "commit": subprocess.run(["git", "log", "-1", "--format=%h", "--", f], cwd=ROOT,
                                                   capture_output=True, text=True).stdout.strip(),
                          "role": "calibration input: the split-order read's pre-registered release rule (rev 5b)"})
        sup.append({"commit": freeze_commit(), "freeze_rev": old.get("freeze_rev"), "design": old.get("design")})
    from analysis.loop_r.top_vp import a_bound
    pred = {"design": f"analysis/loop_r/design_step28.txt {refreeze or 'rev 5'} (rev 5: both FIXes of 2026-12-21 on rev "
                      "4; rev 5b: the design-reviewer's FIX on rev 5; later revs as the file says)",
            "freeze_rev": refreeze or "rev 5", "supersedes": sup, "calibration_inputs": calib,
            "frozen_with": "analysis/loop_r/synth5.py at the same commit, the functions of frozen_sha256 (sha256 of "
                           "inspect.getsource; check_frozen asserts them) and the files of FROZEN_SOURCES; P is never "
                           "edited after step 3",
            "U": [t for t, _ in U_READ], **LIT,
            "top_term": {"measured_2to2": {" ".join(k): v for k, v in TOP_CASE.items()},
                         "source": "data/top_vp.json @22048cc60 (top_vp.py): c0(100 TeV) - c0(1 TeV) at equal |t|/s",
                         "rule_a": "+4 per internal gluon propagator minus 4 per three-gluon vertex at its ends",
                         "rule_b": "2 (b - n_g), b the g_s power of the Born amplitude, n_g the external gluons: the "
                                   "zero-momentum heavy-flavour UV counterterms of MadLoop (Hirschi et al. "
                                   "arXiv:1103.0621 eqs. (B.5), (B.7)); defined on pure-QCD-order Borns",
                         "used": "a propagator's measured case where rule (b) is defined and agrees; else listed at "
                                 "100 TeV, d + a_bound(1e4) per propagator at 10 TeV, left out at 1 TeV",
                         "a_bound_10TeV": a_bound(1e4),
                         "established": "the per-process coefficient 2 (b - n_g) comes from MadLoop's zero-momentum "
                                        "top subtraction (arXiv:1103.0621 eqs. (B.5), (B.7)): an evaluator scheme "
                                        "choice, not a new universal term; at |q^2| >> m_t^2 the top acts as a light "
                                        "flavour (ours)",
                         "open": "the propagator shape (which q^2 enters P) in 2 -> 3; the quark-quark space-like "
                                 "case (mixed-order Borns: the split-order job); the legacy uubar_ddbar 12.414",
                         "next_reading": "MG5_aMC arXiv:1405.0301 (near eq. (2.81), App. D)"},
            "local": {n: local_predictions(n, check=False) for n in ("v4_bbx_aag_nlo", "v4_epem_ccxg_nlo")},
            "directions_file": os.path.relpath(DIRS, ROOT),
            "parent_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                            cwd=ROOT).stdout.strip()}
    pred["frozen_sha256"] = frozen_hashes(globals())   # its commit: freeze_commit()
    json.dump(pred, open(PRED, "w"), indent=1)
    print(json.dumps({n: len(v) for n, v in pred["local"].items()}))


def _sha(b):
    import hashlib
    return hashlib.sha256(b.encode() if isinstance(b, str) else b).hexdigest()


def frozen_hashes(ns, directions=None):
    """sha256 of inspect.getsource of each FROZEN_FUNCS in namespace ns (a module's globals), and of the directions
    file's bytes (directions: those bytes; default the file on disk)"""
    import inspect
    return {"functions": {f: _sha(inspect.getsource(ns[f])) for f in FROZEN_FUNCS},
            "sources": {f: _sha(open(os.path.join(ROOT, f), "rb").read()) for f in FROZEN_SOURCES},
            "directions_file": _sha(directions if directions is not None else open(DIRS, "rb").read())}


def freeze_commit():
    """the commit P is frozen at: the last one that changed step28_pred.json (it never changes after the freeze)"""
    import subprocess
    return subprocess.run(["git", "log", "-1", "--format=%h", "--", os.path.relpath(PRED, ROOT)], capture_output=True,
                          text=True, cwd=ROOT).stdout.strip()


def check_frozen():
    """assert that P's functions here and the directions file are the frozen ones (step28_pred.json's hashes)"""
    want = json.load(open(PRED)).get("frozen_sha256")
    assert want, "step28_pred.json carries no frozen_sha256: P is not frozen (python3 analysis/loop_r/synth5.py pred)"
    have = frozen_hashes(globals())
    bad = [f for f in FROZEN_FUNCS if have["functions"][f] != want["functions"].get(f)]
    bad += [f for f in FROZEN_SOURCES if have["sources"][f] != want.get("sources", {}).get(f)]
    bad += ["directions file"] * (have["directions_file"] != want["directions_file"])
    assert not bad, f"P's frozen pieces changed since {freeze_commit()}: {bad}"
    return freeze_commit()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "count":
        count()
    elif cmd == "rename":
        rename()
    elif cmd == "step0":
        step0()
    elif cmd == "selftest":
        selftest()
    elif cmd == "pred":   # pred --refreeze <rev label>: the explicit, recorded re-freeze
        write_pred(sys.argv[3] if sys.argv[2:3] == ["--refreeze"] and len(sys.argv) > 3 else None)
    elif cmd == "mov_points":   # the split-order job's placed points, committed before it is submitted
        mov_points()
    elif cmd == "mov_read":   # SITE_PYTHON_ITEM=loop_r ... mov_read: the split-order job's output, read on the site
        from analysis.common.readers import site_python
        raw = site_python(MOV_SITE, [MOV_OUT], "SYNTH5M", job=True, timeout=600, job_timeout=3600)
        raw["read"] = mov_release(raw)
        json.dump(raw, open(os.path.join(DATA, "step28_split_order.json"), "w"))
        print(json.dumps({k: v for k, v in raw["read"].items() if k != "l1_entries"}, indent=1))
    elif cmd == "controls":   # step 3: SITE_PYTHON_ITEM=loop_r ... controls (submits, then reads on the next call)
        from analysis.common.readers import site_python
        only = sys.argv[2:]   # the keys a first call skipped: merged into its file
        d = site_python(SITE, only, "SYNTH5C", job=True, timeout=600, job_timeout=JOB_LIMIT, partial="SYNTH5P")
        f = os.path.join(DATA, "step28_controls.json")
        check_frozen()   # this checkout's P is the frozen one, before anything is written
        d = read_controls(d, only, f)   # refuses an output not computed with the frozen P
        json.dump(d, open(f, "w"), indent=1)
        print(json.dumps({k: d.get(k) for k in ("commit", "K1", "K3", "K4", "timing", "skipped", "provenance")}))

    else:
        sys.exit(__doc__)
