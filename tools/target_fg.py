"""F_g: a physics factor for the amplitude target T = ln(|M|^2 / F_g), built only from known physics (no event's |M|^2,
no fitted statistic), so seen and unseen processes get it the same way.

    ln F_g = (4 - N) ln(s_hat / s0) + ln N_c^(L + n_g) - ln IDEN + ln X

The first three terms are F_R's (experiment._physics_logF with s0 = 1: units, colour, identical particles). X replaces
F_R's coupling powers (4 pi alpha_s)^q (4 pi alpha)^e and its antenna R:

    no external gluon:  X = sum_d  prod_v |g_v|^2 * prod_{internal lines e} (s_hat / |q_e^2 - m_e^2 + i m_e G_e|)^w_e
    external gluon(s):  X = R  *  mean_d [ prod_v |g_v|^2 * prod_{lines e outside R} (...)^w_e ]

- d runs over the kept tree diagrams of the process (data/diagrams/dc_<p>.diagrams.json, unitary gauge).
- g_v is the vertex coupling from the catalogue's MG5 sm param card (values below); QCD vertices take the event's
  own alpha_s. A coupling with mass dimension one (HHH, HWW, HZZ) enters as |g|^2 / s_hat, so X is dimensionless.
- q_e is the momentum through line e (the external momenta on one side; incoming ones count negative).
- w = 2 for a boson, 1 for a fermion.
- With external gluons, R (his antenna) stands for the QCD radiation and the exchanges between quark lines: gluons,
  quark lines of any mass next to a gluon (a b next to a gluon: (p_b - p_g)^2 - m_b^2 = -2 p_b.p_g, R's own
  invariant), and every line between two quark lines, colourless ones included (R's chain s/s_ij of a line without
  gluons already holds its pole). The diagrams add only the lines R does not describe:
    - a colourless line (photon, Z, W, H, leptons, neutrinos) with no coloured particle on one side: it attaches
      colourless particles (q q~ -> Z* -> Z H, W* -> e nu, gamma*/Z* -> W W);
    - a top line that decays into something colourless (one side all outgoing with a colourless particle among
      them: t -> b W, t -> t H, t -> t Z/photon). A top radiating a gluon (t* -> t g: 2 p_t.p_g) is R's invariant.
  A colourless line between two quark lines stays out, s- and t-channel alike: adding it counted its pole twice
  (review 2026-12-06, second round: t-channel dc_gus sd of T 1.45 -> 2.2; s-channel W* -> t b~ 0.8 -> 1.1 and the
  s_hat slope; 42 seen processes, with this rule none worse than F_R). The W resonance of W* -> q q~' is then not
  in F_g (as in F_R). load_process asserts that a side with colour has >= 2 coloured legs (a quark line).
  A mean over the diagrams, not a sum, keeps the diagram count out of T. For pure QCD, massive quarks included,
  F_g = F_R exactly.
- Known limit (not corrected, a convention): a quark line next to a colourless emission (q* -> q photon, b* -> b H,
  b* -> t W) is neither in R nor in the diagrams' part. There F_g = F_R times a constant: no worse than F_R, and
  without the propagator that the gluon-free branch has (e.g. bbx_ghh, gb_bhh, gg_btxwp).
- Vertex couplings follow one convention, half the sum over the fermion helicities: photon e^2 Q^2, Z GZ^2 (gV^2 +
  gA^2), gluon g_s^2, Yukawa (m/v)^2, and the purely left-handed W (g/2)^2 (review 2026-12-06: was (g/sqrt2)^2, the
  full sum, which weighted each W vertex 2x against photon and Z).

The sum over diagrams ignores interference, and single unitary-gauge diagrams are not gauge invariant. F_g is a
fixed convention, to be tested on the data (the s_hat slope of ln(|M|^2 / F_g) per process).

Use:
    proc = load_process("dc_bbx_hh")                     # once per process
    lnX  = log_X(p, alpha_s, proc)                       # p: (n, N, 4) in GeV, slots in registry order
    lnFg = log_Fg(name, p, alpha_s)                      # the full factor (imports experiment.py for F_R's parts)
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter
from functools import lru_cache

import numpy as np
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIAGRAMS = os.environ.get("FG_DIAGRAMS_DIR", os.path.join(HERE, "data", "diagrams"))

# ---- the catalogue's MG5 sm param card (param_card_sm.dat of the generation) ----------------------------------
AEWM1, GF = 132.507, 1.16639e-5
MZ, MH, MT, MB, MTA = 91.188, 125.0, 173.0, 4.7, 1.777
YUKAWA = {5: 4.7, 6: 173.0, 15: 1.777}                         # ymb, ymt, ymtau (GeV)
WIDTH = {6: 1.4915, 23: 2.441404, 24: 2.0476, 25: 6.382339e-3}
AEW = 1.0 / AEWM1
EE = math.sqrt(4 * math.pi * AEW)
MW = math.sqrt(MZ ** 2 / 2 + math.sqrt(MZ ** 4 / 4 - AEW * math.pi * MZ ** 2 / (GF * math.sqrt(2))))   # 80.419
SW2 = 1 - MW ** 2 / MZ ** 2
SW, CW = math.sqrt(SW2), math.sqrt(1 - SW2)
G = EE / SW                                                     # SU(2) coupling
GZ = G / CW
VEV = 2 * MW * SW / EE                                          # 246.2 GeV, as the sm model defines it
MASS = {5: MB, 6: MT, 15: MTA, 23: MZ, 24: MW, 25: MH}
COLOURLESS = {11, 12, 13, 14, 15, 16, 22, 23, 24, 25}            # leptons, neutrinos, photon, Z, W, H
BOSONS = {21, 22, 23, 24, 25}
Q = {1: -1 / 3, 2: 2 / 3, 3: -1 / 3, 4: 2 / 3, 5: -1 / 3, 6: 2 / 3, 11: -1, 12: 0, 13: -1, 14: 0, 15: -1, 16: 0}
T3 = {1: -.5, 2: .5, 3: -.5, 4: .5, 5: -.5, 6: .5, 11: -.5, 12: .5, 13: -.5, 14: .5, 15: -.5, 16: .5}
FERM = set(Q)
GS2 = "gs2"          # marker: a factor 4 pi alpha_s, filled per event


def vertex_log_c2(pdgs):
    """(ln |g|^2 without alpha_s, powers of g_s^2, mass dimension of g) of one vertex from the |pdg| of its lines.
    Vertex rules as the MG5 sm model (CKM = 1); None if the vertex is not recognised."""
    a = sorted(abs(p) for p in pdgs)
    f = [p for p in a if p in FERM]
    b = [p for p in a if p not in FERM]
    if len(f) == 2 and len(b) == 1:
        x, bos = f[0], b[0]
        if bos == 21:
            return 0.0, 1, 0
        if bos == 22:
            return 2 * math.log(EE * abs(Q[x])), 0, 0
        if bos == 23:
            gv, ga = T3[x] / 2 - Q[x] * SW2, T3[x] / 2
            return 2 * math.log(GZ * math.sqrt(gv ** 2 + ga ** 2)), 0, 0
        if bos == 24:
            return 2 * math.log(G / 2), 0, 0      # left-handed only: half the helicity sum, as photon and Z
        if bos == 25 and x in YUKAWA:
            return 2 * math.log(YUKAWA[x] / VEV), 0, 0
        return None
    if f:
        return None
    n = Counter(b)
    if b == [21, 21, 21]:
        return 0.0, 1, 0
    if b == [21, 21, 21, 21]:
        return 0.0, 2, 0
    if b == [25, 25, 25]:
        return 2 * math.log(3 * MH ** 2 / VEV), 0, 1
    if b == [25, 25, 25, 25]:
        return 2 * math.log(3 * MH ** 2 / VEV ** 2), 0, 0
    if len(b) == 3 and n[25] == 1 and n[24] == 2:
        return 2 * math.log(G * MW), 0, 1
    if len(b) == 3 and n[25] == 1 and n[23] == 2:
        return 2 * math.log(GZ * MZ), 0, 1
    if len(b) == 4 and n[25] == 2 and n[24] == 2:
        return 2 * math.log(G ** 2 / 2), 0, 0
    if len(b) == 4 and n[25] == 2 and n[23] == 2:
        return 2 * math.log(GZ ** 2 / 2), 0, 0
    if len(b) == 3 and n[24] == 2 and n[22] == 1:
        return 2 * math.log(EE), 0, 0
    if len(b) == 3 and n[24] == 2 and n[23] == 1:
        return 2 * math.log(G * CW), 0, 0
    if len(b) == 4 and n[24] == 4:
        return 2 * math.log(G ** 2), 0, 0
    if len(b) == 4 and n[24] == 2 and n[23] == 2:
        return 2 * math.log(G ** 2 * CW ** 2), 0, 0
    if len(b) == 4 and n[24] == 2 and n[23] == 1 and n[22] == 1:
        return 2 * math.log(EE * G * CW), 0, 0
    if len(b) == 4 and n[24] == 2 and n[22] == 2:
        return 2 * math.log(EE ** 2), 0, 0
    return None


class NoFg(AssertionError):
    """F_g is not defined for this process: no tree diagram (loop-induced), tree diagrams the module does not read
    (vertices outside the SM card, a colourless line between single coloured legs) or no sidecar."""


def _slot_perm(name, ext, registry_pdgs):
    """slot of each diagram leg: legs and slots matched by (pdg, in/out), in order among equal ones (identical
    particles: the diagram set holds every assignment, so any one is the same sum)"""
    slots = [(int(q), "in" if i < 2 else "out") for i, q in enumerate(registry_pdgs)]
    free, perm = list(range(len(slots))), []
    for _, pdg, st in ext:
        j = next((j for j in free if slots[j] == (pdg, st)), None)
        assert j is not None, f"{name}: legs {ext} != slots {tuple(registry_pdgs)}"
        free.remove(j)
        perm.append(j)
    return perm


@lru_cache(maxsize=None)
def load_process(name, diagrams_dir=None, registry_pdgs=None, path=None):
    """Per diagram: its coupling product (ln |g|^2 summed without alpha_s, the power of 4 pi alpha_s, the number of
    dimensionful vertices) and its internal lines (|pdg|, sign vector over the external slots). registry_pdgs (tuple)
    puts the diagram's legs in the event's slot order (catalog_v4's e+ e- sidecars list the e+ first); path: the
    sidecar itself (the run's _resolve_diagram_path)."""
    fn = path or os.path.join(diagrams_dir or DIAGRAMS, f"{name}.diagrams.json")
    d = json.load(open(fn))
    if d["n_subprocesses"] != 1:
        raise NoFg(f"{name}: {d['n_subprocesses']} subprocesses")
    sp = d["subprocesses"][0]
    ext = sorted((e["number"], e["pdg"], e["state"]) for e in sp["external"])
    nleg = len(ext)
    perm = list(range(nleg))
    if registry_pdgs is not None and [p for _, p, _ in ext] != list(registry_pdgs):
        perm = _slot_perm(name, ext, registry_pdgs)
        ext = [ext[perm.index(j)] for j in range(nleg)]          # slot order from here on
    sign = np.array([-1.0 if st == "in" else 1.0 for _, _, st in ext])
    colourless_leg = np.isin(np.array([abs(p) for _, p, _ in ext]), list(COLOURLESS))
    diagrams = []
    # F_g sums the tree diagrams: a one-loop sidecar's loop diagrams are left out (a loop line splits nothing, so its
    # momentum came out zero and its propagator at the clip), its Born trees kept; a loop-induced process has none
    trees = [dg for dg in sp["diagrams"] if dg.get("diagram_type", "tree") != "loop"]
    if not trees:
        raise NoFg(f"{name}: no tree diagram (loop-induced)")
    for dg in trees:
        nodes, edges = dg["nodes"], dg["edges"]
        adj = {i: [] for i in range(len(nodes))}
        for k, e in enumerate(edges):
            adj[e["u"]].append((e["v"], k))
            adj[e["v"]].append((e["u"], k))
        lc2, ngs, ndim, unmatched = 0.0, 0, 0, []
        for i, nd in enumerate(nodes):
            if nd["kind"] != "vertex":
                continue
            c = vertex_log_c2([edges[k]["pdg"] for _, k in adj[i]])
            if c is None:
                unmatched.append(sorted(abs(edges[k]["pdg"]) for _, k in adj[i]))
                continue
            lc2 += c[0]; ngs += c[1]; ndim += c[2]
        if unmatched:
            raise NoFg(f"{name}: vertices not recognised {unmatched}")
        lines = []
        for k, e in enumerate(edges):
            if e["external"]:
                continue
            # the external legs on the v side of this line (a tree: removing the line splits it in two)
            seen, stack, legs = {e["u"]}, [e["v"]], np.zeros(nleg)
            while stack:
                x = stack.pop()
                if x in seen:
                    continue
                seen.add(x)
                if nodes[x]["kind"] == "external":
                    legs[perm[nodes[x]["leg_number"] - 1]] = 1.0
                stack.extend(y for y, kk in adj[x] if kk != k)
            # ew_decay: one side of the line holds only outgoing particles (it can go on shell) and at least one of
            # them is colourless (a decay R does not describe: t -> b W, t -> t H)
            # colour_both: coloured particles on both sides (the line sits between quark lines: R's)
            side = legs > 0
            out = sign > 0
            ew_decay = any(bool(np.all(out[m]) and np.any(colourless_leg[m])) for m in (side, ~side))
            ncol = [int((~colourless_leg[m]).sum()) for m in (side, ~side)]
            colour_both = min(ncol) > 0
            if abs(e["pdg"]) in COLOURLESS:
                if not all(n == 0 or n >= 2 for n in ncol):
                    raise NoFg(f"{name}: colourless line with {ncol} coloured legs")
            lines.append((abs(e["pdg"]), legs * sign, ew_decay, colour_both))
        diagrams.append({"lc2": lc2, "ngs": ngs, "ndim": ndim, "lines": lines})
    pdgs = [p for _, p, _ in ext]
    has_gluon = any(abs(p) == 21 for p in pdgs)
    return {"name": name, "pdgs": pdgs, "diagrams": diagrams, "has_gluon": has_gluon}


def _mdot(a, b):
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)


def outside_R(pdg, ew_decay, colour_both):
    """A line the antenna R does not hold (module docstring): a colourless line with no coloured particle on one
    side, or a top decaying into something colourless."""
    return (pdg in COLOURLESS and not colour_both) or (pdg == 6 and ew_decay)


def log_props(p, diagram, gluon_branch=False, mass=None, width=None, clip=1e-24):
    """sum over the diagram's internal lines of w ln(s_hat / |q^2 - m^2 + i m G|), per event; with gluon_branch only
    the lines outside R (outside_R)."""
    mass = MASS if mass is None else mass
    width = WIDTH if width is None else width
    tot = p[:, 0] + p[:, 1]
    shat = _mdot(tot, tot)
    out = np.zeros(len(p))
    for pdg, sv, ew_decay, colour_both in diagram["lines"]:
        m = mass.get(pdg, 0.0)
        if gluon_branch and not outside_R(pdg, ew_decay, colour_both):
            continue
        q = np.einsum("l,nlc->nc", sv, p)
        d2 = (_mdot(q, q) - m * m) ** 2 + (m * width.get(pdg, 0.0)) ** 2
        w = 2.0 if pdg in BOSONS else 1.0
        out -= 0.5 * w * np.log(np.maximum(d2, clip * shat ** 2) / shat ** 2)
    return out


def log_X(p, alpha_s, proc, couplings="values", unit_couplings=False, **prop_kw):
    """ln X per event (module docstring). couplings="orders": every diagram's coupling product replaced by 1 (the
    propagators-only factor F_P; F_R's powers then stay in). unit_couplings: the same, for the propagator gate.
    Returns ln X without R; the caller adds ln R where proc["has_gluon"]."""
    p = np.asarray(p, dtype=np.float64)
    tot = p[:, 0] + p[:, 1]
    lshat = np.log(_mdot(tot, tot))
    lgs2 = np.log(4 * np.pi * np.asarray(alpha_s, dtype=np.float64))
    terms = []
    for dg in proc["diagrams"]:
        t = log_props(p, dg, gluon_branch=proc["has_gluon"], **prop_kw)
        if couplings == "values" and not unit_couplings:
            t = t + dg["lc2"] + dg["ngs"] * lgs2 - dg["ndim"] * lshat
        terms.append(t)
    terms = np.stack(terms)
    if proc["has_gluon"]:
        return logsumexp(terms, axis=0) - math.log(len(terms))
    return logsumexp(terms, axis=0)


# ---- the full factor, with F_R's own parts from experiment.py ------------------------------------------------
def _his_exp(name):
    import mg5_pipeline_final as mg
    from omegaconf import OmegaConf
    from experiment import AmplitudeExperiment
    e = object.__new__(AmplitudeExperiment)
    d = OmegaConf.to_container(OmegaConf.load(os.path.join(HERE, "config", "amplitudes.yaml")).data, resolve=False)
    d.update({"dataset": [name], "amp_orders": [list(mg.order_vector(mg.PROCESSES[name]))],
              "target_physics_factor": True, "target_physics_orders": True, "target_physics_antenna": True,
              "target_physics_dim_only": True, "target_physics_dim_ref": "shat", "target_physics_s0": 1.0,
              "target_physics_iden": True, "target_physics_eikonal": False, "target_physics_hybrid": False})
    e.cfg = OmegaConf.create({"data": d})
    e._slot_pdgs_by_name = {}
    e._diagram_born_orders = lambda n: None          # the registry's order vector (kept QCD order = data's alpha_s power)
    return e


def log_factors(name, p, alpha_s):
    """{"F_R", "F_P", "F_g"}: ln F per event. F_R = experiment._physics_logF (s0 = 1, orders, antenna, IDEN).
    F_P: F_R's coupling powers with the propagators (gluon-free: in place of R; gluons: the massive lines, mean over
    diagrams). F_g: F_P with the coupling values."""
    import mg5_pipeline_final as mg
    p = np.asarray(p, dtype=np.float64)
    e = _his_exp(name)
    lnFR = -np.asarray(e._physics_logF(name, p, alphas=alpha_s), dtype=np.float64)
    pdgs = [int(x) for x in mg.PROCESSES[name]["pdg_ids"]]
    return _factors(e, name, p, alpha_s, lnFR, pdgs, load_process(name, registry_pdgs=tuple(pdgs)))


def log_Fg_run(e, name, p, alpha_s, lnFR, pdgs, path):
    """ln F_g inside a run (data.target_physics_fg): F_R's parts from the run's own experiment e (its lnFR, orders
    read from the diagrams, recipe names), the diagrams from the run's sidecar path. Raises NoFg where F_g is not
    defined."""
    if path is None:
        raise NoFg(f"{name}: no diagram sidecar")
    p = np.asarray(p, dtype=np.float64)
    return _factors(e, name, p, alpha_s, lnFR, pdgs, load_process(name, registry_pdgs=tuple(pdgs), path=path))["F_g"]


def _factors(e, name, p, alpha_s, lnFR, pdgs, proc):
    trip = sum(1 <= abs(q) <= 6 and (q > 0) == (i > 1) for i, q in enumerate(pdgs))
    ng = sum(q == 21 for q in pdgs)
    lnR = np.asarray(e._antenna_log(name, p), dtype=np.float64) - (trip + ng) * math.log(3.0) \
        if (trip + ng) else np.zeros(len(p))
    lord = lnFR - (_units_colour_iden(e, name, p, pdgs, trip, ng) + lnR)     # F_R's coupling powers, per event
    base = lnFR - lord - (0.0 if proc["has_gluon"] else lnR)                 # units, colour, IDEN (and R with gluons)
    return {"F_R": lnFR,
            "F_P": base + lord + log_X(p, alpha_s, proc, couplings="orders"),
            "F_g": base + log_X(p, alpha_s, proc)}


def _units_colour_iden(e, name, p, pdgs, trip, ng):
    tot = p[:, 0] + p[:, 1]
    lshat = np.log(_mdot(tot, tot))
    return (4 - len(pdgs)) * lshat + (trip + ng) * math.log(3.0) - e._iden_log(name)
