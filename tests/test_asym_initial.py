"""model.input_asym_initial: Catani-Seymour's initial-state dipoles of wrappers._asym_terms, each against its limit.

u u~ > Z g (g): (1) initial-initial: the two dipoles' sum over the eikonal 2 C_F s s_ab/(s_aj s_bj) -> 1 as the gluon goes
soft; one dipole times s_aj/s -> C_F (1+x^2)/((1-x) x) as the gluon goes collinear to the incoming u, x = 1 - E_g/E_u;
(2) final-initial: g g collinear with fraction z, D s_ij/s -> C_A (1/z + 1/(1-z) - 2 + z(1-z)); (3) initial-final: a
gluon collinear to an incoming leg, D s_aj/s -> the same C_F (1+x^2)/((1-x) x); (4) off by default and nothing new on
e+ e- legs; every term finite."""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from particle_ids import GLOBAL_PROPERTY_MATRIX as G, global_encode  # noqa: E402
from wrappers import _CA, _CF, _asym_terms  # noqa: E402

Gt = torch.as_tensor(G)
E = 0.5
PA, PB = np.array([E, 0, 0, E]), np.array([E, 0, 0, -E])
MZ = 0.0912


def d(a, b):
    return a[0] * b[0] - a[1:] @ b[1:]


def terms(ev, pdg, initial=True):
    tok = torch.tensor(global_encode(np.array(pdg)))
    return _asym_terms(torch.tensor(ev), torch.tensor([0, len(ev)]), len(ev), Gt[tok, 7], Gt[tok, 2] >= 0,
                       torch.tensor([0.0]), None, initial)


def one(ld, on, mem, t):
    n = [k for k in range(mem.shape[0]) if tuple(mem[k].tolist()) == t and bool(on[0, k])]
    assert len(n) >= 1, t
    return float(ld[0, n[-1]].exp())        # the initial-state block comes last


def massless(e, th, ph=0.4):
    return e * np.array([1, np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])


def close_z(rest, pa=PA, pb=PB):
    """The Z momentum that conserves p_a + p_b = sum of the final momenta (rest: the coloured finals)."""
    return pa + pb - sum(rest)


def test_initial_initial_soft_and_collinear():
    pdg = [2, -2, 23, 21]
    for eg in (1e-3, 1e-5):
        g = massless(eg, 1.1)
        ev = np.array([PA, PB, close_z([g]), g])
        ld, on, mem = terms(ev, pdg)
        sab, saj, sbj, s = 2 * d(PA, PB), 2 * d(PA, g), 2 * d(PB, g), 4 * E * E
        tot = one(ld, on, mem, (0, 3, 1)) + one(ld, on, mem, (1, 3, 0))
        assert abs(tot / (2 * _CF * s * sab / (saj * sbj)) - 1) < 10 * eg, (eg, tot)
    for th in (1e-3, 1e-5):
        x = 0.7
        g = massless((1 - x) * E, th)
        ev = np.array([PA, PB, close_z([g]), g])
        ld, on, mem = terms(ev, pdg)
        got = one(ld, on, mem, (0, 3, 1)) * 2 * d(PA, g) / (4 * E * E)
        assert abs(got / (_CF * (1 + x * x) / ((1 - x) * x)) - 1) < 1e-4, (th, got)


def test_final_initial_and_initial_final_collinear():
    pdg = [2, -2, 23, 21, 21]
    z = 0.3
    for th in (1e-4, 1e-6):     # g g collinear, fractions z and 1 - z of a 0.3 E pair
        gi, gj = massless(0.3 * E * z, 0.9), massless(0.3 * E * (1 - z), 0.9 + th)
        ev = np.array([PA, PB, close_z([gi, gj]), gi, gj])
        ld, on, mem = terms(ev, pdg)
        got = one(ld, on, mem, (3, 4, 0)) * 2 * d(gi, gj) / (4 * E * E)
        want = _CA * (1 / z + 1 / (1 - z) - 2 + z * (1 - z))
        assert abs(got / want - 1) < 1e-3, (th, got, want)
    x = 0.6                     # gluon 4 collinear to the incoming u, spectator gluon 3
    for th in (1e-4, 1e-6):
        g3, g4 = massless(0.2 * E, 1.3), massless((1 - x) * E, th)
        ev = np.array([PA, PB, close_z([g3, g4]), g3, g4])
        ld, on, mem = terms(ev, pdg)
        got = one(ld, on, mem, (0, 4, 3)) * 2 * d(PA, g4) / (4 * E * E)
        want = _CF * (1 + x * x) / ((1 - x) * x)
        assert abs(got / want - 1) < 1e-3, (th, got, want)


def test_switch_and_finite():
    rng = np.random.default_rng(0)
    pdg = [2, -2, 23, 21, 21]
    for _ in range(50):
        g3, g4 = massless(rng.uniform(0.02, 0.3), rng.uniform(0.1, 3.0), 0.2), massless(rng.uniform(0.02, 0.3),
                                                                                       rng.uniform(0.1, 3.0), 2.5)
        ev = np.array([PA, PB, close_z([g3, g4]), g3, g4])
        ld, on, _ = terms(ev, pdg)
        assert torch.isfinite(ld[on]).all()
        n_off = int(terms(ev, pdg, initial=False)[1].sum())
        assert int(on.sum()) > n_off
    # e+ e- > u u~ g: colourless incoming legs, the switch adds no term
    q, qb = massless(0.4, 1.0), massless(0.35, 2.5, 3.0)
    g = PA + PB - q - qb
    ev = np.array([PA, PB, q, qb, g])
    assert int(terms(ev, [-11, 11, 2, -2, 21])[1].sum()) == int(terms(ev, [-11, 11, 2, -2, 21], False)[1].sum())
