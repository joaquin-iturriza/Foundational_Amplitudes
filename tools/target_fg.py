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

Extension to every catalogue process (fg_preproc, Joaquin 2026-12-09, D919: "We can't have a preprocessing that
doesn't work for loop induced, adapt it to everything"):
- Card: the values come from the generator's card of each process (Suprio's note, section 3), not one card for all:
  the module's constants are catalog_daniel's (MT 173, b 4.7); a catalog_v4 entry (beam_masses {}) has MT = ymt
  172.5, WT 1.4915 and a massless b without Yukawa (sm-no_b_mass, loop_sm-no_b_mass); an entry's param_card_patches
  and its recipe's physics masses and widths (the heavy-quark layer: m_t 50/300/600 at their LO widths) are applied.
- Non-SM models (Z' DMsimp_s_spin1, 2HDM): every vertex without a gluon, and the masses and widths, from the UFO model
  at the entry's card (tools/fg_ufo_couplings.py -> tools/target_fg_ufo.json), with the same helicity convention.
- Loop-induced processes (no tree diagram): X runs over the one-loop diagrams in unitary gauge (diagrams with a
  Goldstone or ghost line, MadLoop's Feynman-gauge pieces, are left out), each the loop contracted to an effective
  vertex: prod over all its vertices |g_v|^2 times (16 pi^2)^-2 (the loop factor of |M|^2), times the propagator
  factors of the lines off the loop (eq. 5 or 6 as for a tree: sum without external gluons, R times the mean with
  them). The loop lines carry no factor: their momentum is integrated, so no q^2 is fixed. A coupling that is zero at
  the card (a b Yukawa in the five-flavour scheme) removes its diagram.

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
COLOURLESS = {11, 12, 13, 14, 15, 16, 22, 23, 24, 25, 35, 36, 37, 5000001}   # + the 2HDM scalars and the Z' Y1
BOSONS = {21, 22, 23, 24, 25, 35, 36, 37, 5000001}
LOOP_FACTOR = -2 * math.log(16 * math.pi ** 2)                  # ln of (1 / 16 pi^2)^2: one loop in |M|^2
UNPHYSICAL = {82, 250, 251}                                     # ghost, Goldstones (and every |pdg| >= 9000000: ghosts)
UFO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "target_fg_ufo.json")
Q = {1: -1 / 3, 2: 2 / 3, 3: -1 / 3, 4: 2 / 3, 5: -1 / 3, 6: 2 / 3, 11: -1, 12: 0, 13: -1, 14: 0, 15: -1, 16: 0}
T3 = {1: -.5, 2: .5, 3: -.5, 4: .5, 5: -.5, 6: .5, 11: -.5, 12: .5, 13: -.5, 14: .5, 15: -.5, 16: .5}
FERM = set(Q)
GS2 = "gs2"          # marker: a factor 4 pi alpha_s, filled per event


def vertex_log_c2(pdgs, card=None):
    """(ln |g|^2 without alpha_s, powers of g_s^2, mass dimension of g) of one vertex from the |pdg| of its lines.
    Vertex rules as the MG5 sm model (CKM = 1), the Yukawas from `card` (process_card); a non-SM card's vertices
    without a gluon come from its UFO table. None if the vertex is not recognised; ln |g|^2 = -inf for a coupling that
    is zero at the card."""
    a = sorted(abs(p) for p in pdgs)
    card = card or {}
    if card.get("ufo") is not None and 21 not in a:
        v = card["ufo"].get(",".join(map(str, a)))
        return None if v is None else (float(v[0]), 0, int(v[1]))
    yukawa = card.get("yukawa", YUKAWA)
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
        if bos == 25 and x in yukawa:
            return (2 * math.log(yukawa[x] / VEV) if yukawa[x] > 0 else float("-inf")), 0, 0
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
    """F_g is not defined for this process: no diagram the module reads (no physical one-loop diagram either), vertices
    outside its card, a colourless line between single coloured legs, or no sidecar."""


def process_card(entry, physics=None):
    """The generator's card of a process as F_g reads it (module docstring, Card), as a JSON string (a hashable
    load_process argument): {"mass", "width", "yukawa": {|pdg|: GeV}, "ufo": the UFO vertex table or None}. entry: its
    mg5_pipeline_final.PROCESSES entry (None: the module's constants), physics: its recipe's physics block."""
    import mg5_pipeline_final as mg
    e = entry or {}
    mass, width, yuk, ufo = dict(MASS), dict(WIDTH), dict(YUKAWA), None
    if e.get("beam_masses") == {}:          # catalog_v4 (mg5_pipeline_final.py: five-flavour, every beam massless)
        mass.update({5: 0.0, 6: mg.V4_MT})
        yuk.update({5: 0.0, 6: mg.V4_MT})
        width[6] = mg.V4_WT
    pc = e.get("param_card_patches") or {}
    for sym, (tab, pdg) in {"MT": (mass, 6), "WT": (width, 6), "ymt": (yuk, 6), "MB": (mass, 5),
                            "ymb": (yuk, 5)}.items():
        if sym in pc:
            tab[pdg] = float(pc[sym])
    ph = physics or {}
    assert ph.get("alpha_ew") is None, "process_card: a physics.alpha_ew scan is not read by F_g's couplings"
    for pdg, m in (ph.get("masses") or {}).items():         # mg5_pipeline_final: the Yukawa follows the pole mass
        mass[abs(int(pdg))] = float(m)
        if abs(int(pdg)) in yuk:
            yuk[abs(int(pdg))] = float(m)
    for pdg, w in (ph.get("widths") or {}).items():
        width[abs(int(pdg))] = float(w)
    if e.get("model") not in (None, "sm", "sm-no_b_mass", "loop_sm", "loop_sm-no_b_mass"):
        tab = _ufo()
        key = ufo_card_key(e)                  # the build's key: the model and its card's patches
        if key not in tab["cards"]:
            raise NoFg(f"model {e.get('model')}: no UFO card in {os.path.basename(UFO)} (tools/fg_ufo_couplings.py)")
        c = tab["cards"][key]
        ufo = c["vertices"]
        for pdg, (m, w) in c["particles"].items():
            mass[int(pdg)], width[int(pdg)] = float(m), float(w)
    return json.dumps({"mass": mass, "width": width, "yukawa": yuk, "ufo": ufo}, sort_keys=True)


def ufo_card_key(entry):
    """tools/target_fg_ufo.json's key of a non-SM entry's card (tools/fg_ufo_couplings.py builds it the same way)"""
    import hashlib
    patches = dict(entry.get("param_card_patches") or {})
    return entry["model"] + "_" + hashlib.sha1(json.dumps(patches, sort_keys=True).encode()).hexdigest()[:8]


@lru_cache(maxsize=1)
def _ufo():
    if not os.path.exists(UFO):
        raise NoFg(f"no {os.path.basename(UFO)}: python tools/fg_ufo_couplings.py fetch")
    return json.load(open(UFO))


def _card(card):
    c = json.loads(card) if isinstance(card, str) else (card or {})
    return {**c, **{k: {int(p): v for p, v in c[k].items()} for k in ("mass", "width", "yukawa") if k in c}}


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
def load_process(name, diagrams_dir=None, registry_pdgs=None, path=None, card=None):
    """Per diagram: its coupling product (ln |g|^2 summed without alpha_s, the power of 4 pi alpha_s, the number of
    dimensionful vertices) and its internal lines (|pdg|, sign vector over the external slots). registry_pdgs (tuple)
    puts the diagram's legs in the event's slot order (catalog_v4's e+ e- sidecars list the e+ first); path: the
    sidecar itself (the run's _resolve_diagram_path); card: process_card's string (None: the module's constants). A
    process without a tree diagram (loop-induced) is read from its physical one-loop diagrams (module docstring)."""
    cd = _card(card)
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
    loop = not trees
    if loop:        # loop-induced: the one-loop diagrams in unitary gauge (no Goldstone or ghost line)
        trees = [dg for dg in sp["diagrams"]
                 if not any(abs(e["pdg"]) in UNPHYSICAL or abs(e["pdg"]) >= 9000000 for e in dg["edges"])]
        if not trees:
            raise NoFg(f"{name}: no tree and no physical one-loop diagram")
    for dg in trees:
        nodes, edges = dg["nodes"], dg["edges"]
        assert not loop or all("in_loop" in e for e in edges if not e["external"]), f"{name}: loop edges unflagged"
        adj = {i: [] for i in range(len(nodes))}
        for k, e in enumerate(edges):
            adj[e["u"]].append((e["v"], k))
            adj[e["v"]].append((e["u"], k))
        lc2, ngs, ndim, unmatched = 0.0, 0, 0, []
        for i, nd in enumerate(nodes):
            if nd["kind"] != "vertex":
                continue
            c = vertex_log_c2([edges[k]["pdg"] for _, k in adj[i]], cd)
            if c is None:
                unmatched.append(sorted(abs(edges[k]["pdg"]) for _, k in adj[i]))
                continue
            lc2 += c[0]; ngs += c[1]; ndim += c[2]
        if unmatched:
            raise NoFg(f"{name}: vertices not recognised {unmatched}")
        if loop:
            lc2 += LOOP_FACTOR
        if lc2 == float("-inf"):       # a coupling zero at the card: the diagram does not exist in the generated |M|^2
            continue
        lines = []
        for k, e in enumerate(edges):
            if e["external"] or e.get("in_loop"):     # a loop line: its momentum is integrated (module docstring)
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
    if not diagrams:
        raise NoFg(f"{name}: every diagram has a coupling that is zero at its card")
    pdgs = [p for _, p, _ in ext]
    has_gluon = any(abs(p) == 21 for p in pdgs)
    return {"name": name, "pdgs": pdgs, "diagrams": diagrams, "has_gluon": has_gluon, "loop_induced": loop,
            "mass": cd.get("mass", MASS), "width": cd.get("width", WIDTH)}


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
    prop_kw = {"mass": proc.get("mass"), "width": proc.get("width"), **prop_kw}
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


def run_card(e, name):
    """process_card of a run's process: its PROCESSES entry and recipe physics as the run resolves them"""
    import mg5_pipeline_final as mg
    spec = next((s for s in (getattr(e, "_recipe_specs", None) or []) if s["name"] == name), None)
    entry = mg.PROCESSES.get(name) if spec is None else \
        (mg.PROCESSES.get(spec["name"]) or mg.PROCESSES.get(spec.get("base", spec["name"])))
    return process_card(entry, None if spec is None else spec.get("physics"))


def log_Fg_run(e, name, p, alpha_s, lnFR, pdgs, path):
    """ln F_g inside a run (data.target_physics_fg): F_R's parts from the run's own experiment e (its lnFR, orders
    read from the diagrams, recipe names), the diagrams from the run's sidecar path, the values from the process's
    generator card (run_card). Raises NoFg where F_g is not defined."""
    if path is None:
        raise NoFg(f"{name}: no diagram sidecar")
    p = np.asarray(p, dtype=np.float64)
    proc = load_process(name, registry_pdgs=tuple(pdgs), path=path, card=run_card(e, name))
    return _factors(e, name, p, alpha_s, lnFR, pdgs, proc)["F_g"]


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
