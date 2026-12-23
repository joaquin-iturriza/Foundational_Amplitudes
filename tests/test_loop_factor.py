"""loop_factor.loop_factor (data.target_loop_factor, plan loop_r): K = 1 with two coloured legs, U_dl equal to part 1's
analysis code, the Coulomb term at its colour factor, and a refusal where colour-correlated Borns are needed."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from loop_factor import loop_factor  # noqa: E402


def _massless(rng, n, k):
    """n events of k random massless final momenta plus two back-to-back beams of energy 50"""
    d = rng.normal(size=(n, k, 3))
    e = rng.uniform(5, 40, size=(n, k, 1))
    fin = np.concatenate([e, e * d / np.linalg.norm(d, axis=-1, keepdims=True)], -1)
    beams = np.tile(np.array([[50, 0, 0, 50], [50, 0, 0, -50]], float), (n, 1, 1))
    return np.concatenate([beams, fin], 1)


def test_two_coloured_legs_is_plain_vb():
    p = _massless(np.random.default_rng(0), 50, 2)
    p[:, 3] = p[:, 2] * [1, -1, -1, -1]   # back to back at sqrt(s_hat) = 100: s_uu = s_hat
    p[:, 2:, 0] = 50
    p[:, 2, 1:] *= 50 / np.linalg.norm(p[:, 2, 1:], axis=-1, keepdims=True)
    p[:, 3, 1:] = -p[:, 2, 1:]
    k = loop_factor(p.reshape(50, -1), np.tile([11, -11, 2, -2], (50, 1)))
    np.testing.assert_allclose(k, 1.0)


@pytest.mark.parametrize("pdg", [[11, -11, 4, -4, 21], [2, -2, 23, 21], [2, -2, 1, -1]])
def test_double_logs_match_part1(pdg):
    sys.path.insert(0, os.path.join(ROOT, "analysis", "loop_r"))
    import limits
    n = 40
    p = _massless(np.random.default_rng(1), n, len(pdg) - 2)
    if 23 in pdg:   # the Z's mass does not enter U_dl
        p[:, pdg.index(23), 0] += 91.0
    s = np.full(n, 100.0 ** 2)
    U = limits.u_variants(p, pdg, s)["dl"]
    np.testing.assert_allclose(loop_factor(p.reshape(n, -1), np.tile(pdg, (n, 1))), np.sqrt(1 + U ** 2), rtol=1e-12)


@pytest.mark.parametrize("beams,coef", [([2, -2], -1.0 / 6), ([21, 21], 2 / 7 * 4 / 3 + 5 / 7 * (4 / 3 - 1.5))])
def test_coulomb_at_threshold(beams, coef):
    m, beta = 172.5, np.array([1e-4, 1e-3])
    e = m / np.sqrt(1 - beta ** 2)
    p = np.zeros((2, 4, 4))
    p[:, 0] = np.stack([e, 0 * e, 0 * e, e], 1)
    p[:, 1] = np.stack([e, 0 * e, 0 * e, -e], 1)
    p[:, 2] = np.stack([e, e * beta, 0 * e, 0 * e], 1)
    p[:, 3] = np.stack([e, -e * beta, 0 * e, 0 * e], 1)
    k = loop_factor(p.reshape(2, -1), np.tile(beams + [6, -6], (2, 1)))
    sud = 4 / 3 * np.log(4 * e ** 2 / m ** 2) ** 2
    np.testing.assert_allclose(k, np.abs(coef * np.pi ** 2 / beta + sud), rtol=1e-6)


def test_soft_current_switch():
    # the switched soft-current term: weight 1 where x_g << x0 (part 1's dls), 0 where x_g >> x0 (dl alone)
    sys.path.insert(0, os.path.join(ROOT, "analysis", "loop_r"))
    import limits
    n, pdg = 40, [11, -11, 4, -4, 21]
    p = _massless(np.random.default_rng(3), n, 3)
    s = np.full(n, 100.0 ** 2)
    u = limits.u_variants(p, pdg, s)
    for x0, key in ((1e9, "dls"), (1e-9, "dl")):
        np.testing.assert_allclose(loop_factor(p.reshape(n, -1), np.tile(pdg, (n, 1)), soft_x0=x0),
                                   np.sqrt(1 + u[key] ** 2), rtol=1e-9)


def test_several_colour_structures_refused():
    p = _massless(np.random.default_rng(2), 5, 3)
    with pytest.raises(ValueError, match="colour-correlated"):
        loop_factor(p.reshape(5, -1), np.tile([2, -2, 1, -1, 21], (5, 1)))


def _closed(pdg):
    from loop_factor import colour_matrix
    return colour_matrix(pdg)


@pytest.mark.parametrize("pdg,n_fin", [([2, -2, 1, -1], 2), ([11, -11, 2, -2, 21], 3)])
def test_cc_reproduces_closed_form(pdg, n_fin):
    """fed its own closed-form matrix as per-event colour-correlated Borns, U_dl (hence K) is the closed form's"""
    p = _massless(np.random.default_rng(5), 20, n_fin).reshape(20, -1)
    ids = np.tile(pdg, (20, 1))
    col, M = _closed(pdg)
    k_cc = loop_factor(p, ids, cc=np.broadcast_to(M, (20,) + M.shape), cc_legs=col)
    assert np.allclose(k_cc, loop_factor(p, ids), rtol=1e-13) and (k_cc > 1).any()


def test_cc_conservation_checked():
    col, M = _closed([2, -2, 1, -1])
    cc = np.tile(M, (4, 1, 1))
    cc[2, 0, 1] += 1e-3   # one event off colour conservation
    with pytest.raises(AssertionError, match="colour conservation"):
        loop_factor(_massless(np.random.default_rng(6), 4, 2).reshape(4, -1), np.tile([2, -2, 1, -1], (4, 1)),
                    cc=cc, cc_legs=col)


def _valid_cc(rng, cas):
    """a symmetric matrix with the Casimirs on the diagonal and colour-conserving rows (least-norm off-diagonals around
    a random point), as a sidecar of a Born with several colour structures would hold"""
    n = len(cas)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    A = np.zeros((n, len(pairs)))
    for k, (i, j) in enumerate(pairs):
        A[i, k] = A[j, k] = 1
    x0 = rng.normal(size=len(pairs))
    x = x0 + np.linalg.lstsq(A, -np.asarray(cas) - A @ x0, rcond=None)[0]
    M = np.diag(cas).astype(float)
    for k, (i, j) in enumerate(pairs):
        M[i, j] = M[j, i] = x[k]
    return M


def test_four_coloured_legs_with_cc():
    """u u~ -> d d~ g: refused without its colour-correlated Borns, read from them with them (per event)"""
    rng = np.random.default_rng(7)
    p = _massless(rng, 6, 3).reshape(6, -1)
    pdg = [2, -2, 1, -1, 21]
    cas = [4 / 3] * 4 + [3.0]
    cc = np.stack([_valid_cc(rng, cas) for _ in range(6)])
    K = loop_factor(p, np.tile(pdg, (6, 1)), cc=cc, cc_legs=[0, 1, 2, 3, 4])
    q = p.reshape(6, -1, 4)
    dot = lambda a, b: a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)
    s = dot(q[:, 0] + q[:, 1], q[:, 0] + q[:, 1])
    U = sum(cc[:, i, j] * np.log(s / np.abs(2 * dot(q[:, i], q[:, j]))) ** 2 / 2
            for i in range(5) for j in range(5) if i != j)
    assert np.allclose(K, np.sqrt(1 + U ** 2), rtol=1e-12)


def test_cc_with_massive_coloured_leg():
    """b g -> t W-: two massless coloured legs that are not a quark pair (no closed form) and a massive one; the sidecar
    is read, U_dl over the massless pair only (repo-reviewer 2026-12-05)"""
    rng = np.random.default_rng(8)
    p = _massless(rng, 4, 2).reshape(4, -1)
    cc = np.stack([_valid_cc(rng, [4 / 3, 3.0, 4 / 3]) for _ in range(4)])
    K = loop_factor(p, np.tile([5, 21, 6, -24], (4, 1)), cc=cc, cc_legs=[0, 1, 2])
    q = p.reshape(4, -1, 4)
    dot = lambda a, b: a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)
    s = dot(q[:, 0] + q[:, 1], q[:, 0] + q[:, 1])
    U = cc[:, 0, 1] * np.log(s / np.abs(2 * dot(q[:, 0], q[:, 1]))) ** 2
    assert np.allclose(K, np.sqrt(1 + U ** 2), rtol=1e-12)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))



def test_forward_terms():
    """forward=True adds C_F (L^2 - 3L), L = ln(s/min(|t|,|u|)), on q q~ -> Z Z (K = 1 without it) and (7/6) ln^2(s/|t|) to U on
    u u~ -> d d~; U is recovered with its sign from loop_factor's own pieces"""
    import loop_factor as lf
    E, c = 250.0, np.array([0.95, -0.3])
    sn = np.sqrt(1 - c ** 2)

    def rows(k):
        return np.array([[E, 0, 0, E, E, 0, 0, -E, E, k * a, 0, k * b, E, -k * a, 0, -k * b] for a, b in zip(sn, c)])
    s = (2 * E) ** 2
    P = rows(np.sqrt(E ** 2 - 91.19 ** 2))
    p = P.reshape(2, 4, 4)
    t, u = np.abs(lf._dot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2])), np.abs(lf._dot(p[:, 0] - p[:, 3], p[:, 0] - p[:, 3]))
    zz = np.tile([2, -2, 23, 23], (2, 1))
    assert np.allclose(loop_factor(P, zz), 1.0)
    assert np.allclose(loop_factor(P, zz, forward=True), np.sqrt(1 + (4 / 3 * (np.log(s / np.minimum(t, u)) ** 2
                                                                         - 3 * np.log(s / np.minimum(t, u)))) ** 2))
    Q = rows(E)
    q = Q.reshape(2, 4, 4)
    tq = np.abs(lf._dot(q[:, 0] - q[:, 2], q[:, 0] - q[:, 2]))
    col, M = lf.colour_matrix([2, -2, 1, -1])
    L = lambda I, J: np.log(s / np.abs(2 * lf._dot(q[:, I], q[:, J])))
    Udl = sum(M[a, b] * L(I, J) ** 2 / 2 for a, I in enumerate(col) for b, J in enumerate(col) if a != b)
    dd = np.tile([2, -2, 1, -1], (2, 1))
    assert np.allclose(loop_factor(Q, dd), np.sqrt(1 + Udl ** 2))
    assert np.allclose(loop_factor(Q, dd, forward=True), np.sqrt(1 + (Udl + 7 / 6 * np.log(s / tq) ** 2) ** 2))


def test_switched_terms_follow_their_limits():
    """data.target_loop_factor_switch (D838): each term weighted 1/(1+(v/v0)^4) by its own limit variable, so a top
    pair keeps its Coulomb term near threshold and loses it in the bulk; u u~ -> d d~ keeps its logs only forward"""
    import loop_factor as lf
    mt = 173.0

    def tt(beta, n=1):
        E = mt / np.sqrt(1 - beta ** 2)
        k = E * beta
        p = np.array([[E, 0, 0, E], [E, 0, 0, -E], [E, k, 0, 0], [E, -k, 0, 0]], float)
        return np.tile(p.reshape(1, -1), (n, 1))
    pdg = np.array([[11, -11, 6, -6]])
    for beta in (0.01, 0.5, 0.9):
        U = np.sqrt(loop_factor(tt(beta), pdg) ** 2 - 1)
        Us = np.sqrt(loop_factor(tt(beta), pdg, switched=True) ** 2 - 1)
        s = 4 * mt ** 2 / (1 - beta ** 2)
        uc, us = lf.CF * np.pi ** 2 / beta, lf.CF * np.log(s / mt ** 2) ** 2
        np.testing.assert_allclose(U, uc + us, rtol=1e-9)
        np.testing.assert_allclose(Us, uc * lf._w(beta, lf.SW_BETA) + us * lf._w(4 * mt ** 2 / s, lf.SW_SUD), rtol=1e-9)
    assert lf._w(0.01, lf.SW_BETA) > 0.99 and lf._w(0.9, lf.SW_BETA) < 1e-3
    # u u~ -> d d~ at 90 degrees (|t|/s = 1/2): every term switched off, K -> 1
    E = 50.0
    p = np.array([[E, 0, 0, E], [E, 0, 0, -E], [E, E, 0, 0], [E, -E, 0, 0]], float).reshape(1, -1)
    k = loop_factor(p, np.array([[2, -2, 1, -1]]), forward=True, switched=True)
    assert abs(k[0] - 1) < 0.05 and loop_factor(p, np.array([[2, -2, 1, -1]]), forward=True)[0] > 1.3
    # the per-term mix (step 14): Coulomb and Sudakov unswitched, double log and forward switched
    mix = ("dl", "fwd")
    np.testing.assert_allclose(loop_factor(tt(0.5), pdg, switched=mix), loop_factor(tt(0.5), pdg), rtol=1e-12)
    np.testing.assert_allclose(loop_factor(p, np.array([[2, -2, 1, -1]]), forward=True, switched=mix), k, rtol=1e-12)
    np.testing.assert_allclose(loop_factor(tt(0.5), pdg, switched=("coul", "sud", "dl", "fwd")),
                               loop_factor(tt(0.5), pdg, switched=True), rtol=1e-12)
    from experiment import loop_switch   # the config form: a Hydra list of terms, order-free
    from omegaconf import OmegaConf
    assert loop_switch(OmegaConf.create({"s": ["fwd", "dl"]}).s) == ["dl", "fwd"] and loop_switch(True) is True
    assert loop_switch(None) is False


def test_parts_sum_to_U():
    """parts receives each term of U; their sum gives K = sqrt(1 + U^2) (u u~ -> d d~ with the forward term)"""
    p = _massless(np.random.default_rng(9), 30, 2).reshape(30, -1)
    dd = np.tile([2, -2, 1, -1], (30, 1))
    parts = {}
    K = loop_factor(p, dd, forward=True, parts=parts)
    assert set(parts) == {"dl", "fwd"}
    assert np.allclose(K, np.sqrt(1 + (parts["dl"] + parts["fwd"]) ** 2))


@pytest.mark.parametrize("pdg", [[11, -11, 4, -4, 21], [2, -2, 23, 21], [2, -2, 1, -1]])
def test_single_logs_complete_the_ioperator(pdg):
    """U_dl + U_sl differs from part 1's whole -<I>_0/B (limits.u_ioperator, mu^2 = s) by a per-process constant only
    (the -pi^2/3 C_I, gamma_I and K_I terms), and single_logs=False leaves U unchanged"""
    sys.path.insert(0, os.path.join(ROOT, "analysis", "loop_r"))
    import limits
    n = 40
    p = _massless(np.random.default_rng(7), n, len(pdg) - 2)
    if 23 in pdg:
        p[:, pdg.index(23), 0] += 91.0
    s = np.full(n, 100.0 ** 2)
    parts, parts0 = {}, {}
    loop_factor(p.reshape(n, -1), np.tile(pdg, (n, 1)), single_logs=True, parts=parts)
    loop_factor(p.reshape(n, -1), np.tile(pdg, (n, 1)), parts=parts0)
    assert set(parts) == {"dl", "sl"} and set(parts0) == {"dl"} and np.ptp(parts["sl"]) > 0
    np.testing.assert_allclose(parts["dl"], parts0["dl"], rtol=1e-13)
    d = limits.u_ioperator(p, pdg, s) - parts["dl"] - parts["sl"]
    assert np.ptp(d) < 1e-9 * (1 + np.abs(d).max())


def test_exchange_casimir_per_channel():
    """plan loop_r step 22: the particle a 2->2 Born exchanges on each side (t: beam 1 with final 1, u: with final 2)"""
    from loop_factor import exchange_casimir as C
    CA, CF = 3.0, 4.0 / 3.0
    cases = {(21, 21, 21, 21): (CA, CA), (5, 5, 5, 5): (CA, CA), (5, -5, 5, -5): (CA, 0), (5, 21, 5, 21): (CA, CF),
             (1, 5, 5, 1): (0, CA), (5, -5, 21, 21): (CF, CF), (5, -5, 22, 22): (CF, CF), (2, -1, 24, 23): (CF, CF),
             (2, -2, 24, -24): (CF, 0), (1, -1, 24, -24): (0, CF), (5, -5, 24, -24): (0, CF),
             (5, 21, 22, 5): (CF, 0), (1, 21, 1, 23): (0, CF), (1, 21, 2, -24): (0, CF), (2, 3, 4, 1): (0, 0),
             (2, -2, 1, -1): (0, 0), (11, -11, 5, -5): (0, 0), (2, -2, 12, -12): (0, 0), (2, -1, 25, 24): (0, 0),
             (2, -1, 4, -3): (0, 0)}
    for pdg, want in cases.items():
        assert (C(pdg, 2), C(pdg, 3)) == pytest.approx(want), pdg
        # beam order: swapping the beams swaps the sides
        assert (C((pdg[1], pdg[0], pdg[2], pdg[3]), 3), C((pdg[1], pdg[0], pdg[2], pdg[3]), 2)) == pytest.approx(want), pdg


def test_forward_channel_mode():
    """forward='channel': C_X L^2 on the smaller side, today's term where both sides exchange a quark, one side only on
    W+W-, the 7/6 term on q q~ -> q' q~' by the quark's line in either beam order; forward=True unchanged"""
    import loop_factor as lf
    E, c = 250.0, np.array([0.95, -0.3, -0.97])
    sn = np.sqrt(1 - c ** 2)
    rows = lambda k: np.array([[E, 0, 0, E, E, 0, 0, -E, E, k * a, 0, k * b, E, -k * a, 0, -k * b] for a, b in zip(sn, c)])
    s = (2 * E) ** 2
    P = rows(np.sqrt(E ** 2 - 80.4 ** 2))
    p = P.reshape(-1, 4, 4)
    t, u = np.abs(lf._dot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2])), np.abs(lf._dot(p[:, 0] - p[:, 3], p[:, 0] - p[:, 3]))
    Lf = np.log(s / np.minimum(t, u))
    n = len(P)
    zz = np.tile([2, -2, 23, 23], (n, 1))
    np.testing.assert_allclose(loop_factor(P, zz, forward="channel"), loop_factor(P, zz, forward=True), rtol=1e-12)
    pa, pc = {}, {}
    loop_factor(P, np.tile([2, -2, 24, -24], (n, 1)), forward="channel", parts=pc)
    np.testing.assert_allclose(pc["fwd"], np.where(t < u, 4 / 3 * (Lf ** 2 - 3 * Lf), 0.0), rtol=1e-12, atol=1e-12)
    gcc = np.broadcast_to(4 * np.eye(4) - 1, (n, 4, 4))   # Casimirs C_A, colour conserving: only fwd is read
    loop_factor(P, np.tile([21, 21, 21, 21], (n, 1)), forward="channel", parts=pa, cc=gcc, cc_legs=[0, 1, 2, 3])
    np.testing.assert_allclose(pa["fwd"], 3.0 * Lf ** 2, rtol=1e-12)
    Q = rows(E)
    q = Q.reshape(-1, 4, 4)
    tq, uq = (np.abs(lf._dot(q[:, 0] - q[:, i], q[:, 0] - q[:, i])) for i in (2, 3))
    for pdg, v in (([2, -2, 1, -1], tq), ([-2, 2, 1, -1], uq), ([5, -5, -4, 4], uq), ([1, -1, 5, -5], tq)):
        pq = {}
        cc = np.broadcast_to(lf._UUDD, (n, 4, 4))   # conserving, Casimirs C_F (u u~ -> d d~'s own): only fwd is read
        loop_factor(Q, np.tile(pdg, (n, 1)), forward="channel", parts=pq, cc=cc, cc_legs=[0, 1, 2, 3])
        np.testing.assert_allclose(pq["fwd"], 7 / 6 * np.log(s / v) ** 2, rtol=1e-12)
    dd = np.tile([2, -2, 1, -1], (n, 1))
    np.testing.assert_allclose(loop_factor(Q, dd, forward="channel"), loop_factor(Q, dd, forward=True), rtol=1e-12)
    with pytest.raises(AssertionError):
        loop_factor(P, zz, forward="regge")


def test_forward_mode_through_experiment():
    """plan loop_r step 22: data.target_loop_factor_forward passes through as False / True / 'channel' (a sweep yaml's
    'true' a bool), and a parent fitted with today's term is refused under 'channel' (frozen stats)"""
    from experiment import check_frozen_target_over_born, loop_forward
    assert loop_forward("true") is True and loop_forward("false") is False and loop_forward(None) is False
    assert loop_forward("channel") == "channel" and loop_forward(True) is True
    with pytest.raises(AssertionError):
        loop_forward("regge")
    cfg = {"target_over_born": True, "target_loop_subtract": "U", "target_loop_factor_forward": "channel"}
    with pytest.raises(AssertionError, match="target_loop_factor_forward"):
        check_frozen_target_over_born({"target_over_born": True, "target_loop_subtract": "U", "target_loop_factor_forward": True}, cfg, None, False)
    check_frozen_target_over_born({"target_over_born": True, "target_loop_subtract": "U", "target_loop_factor_forward": "channel"}, cfg, None, False)


def _two_to_two(E, c, m3=0.0, m4=0.0):
    """2 -> 2 rows at sqrt s = 2E, final 3 at cos(theta) = c (masses m3, m4: equal-mass finals only when massive)"""
    k = np.sqrt(E ** 2 - m3 ** 2)
    sn = np.sqrt(1 - c ** 2)
    return np.array([[E, 0, 0, E, E, 0, 0, -E, E, k * a, 0, k * b, E, -k * a, 0, -k * b] for a, b in zip(sn, c)])


def test_forward_amplitude():
    """plan loop_r step 27 (design rev 3, part A): forward='amplitude' adds C_F - <T_t^2>/2 = -<T_1.T_X>/B L^2 on a
    side whose t channel carries a quark pair (u u~ -> d d~: 7/6 on the quark-line side, 1/3 on the other; q g -> gamma q
    -1/6 with the quark forward), the Regge C_x on an exchange side (as 'channel' on Z Z), and skips the soft term where
    x_g = 1 by kinematics (incoming gluon; q q~ -> g gamma), keeping it on q q~ -> g Z; forward=True keeps it"""
    import loop_factor as lf
    E, c = 250.0, np.array([0.99, -0.99])
    s = (2 * E) ** 2
    Q = _two_to_two(E, c)
    q = Q.reshape(-1, 4, 4)
    L = np.log(s / np.minimum(np.abs(lf._dot(q[:, 0] - q[:, 2], q[:, 0] - q[:, 2])),
                              np.abs(lf._dot(q[:, 0] - q[:, 3], q[:, 0] - q[:, 3]))))
    U = lambda pdg, **kw: (lambda parts: (loop_factor(Q, np.tile(pdg, (2, 1)), parts=parts, **kw), parts)[1])({})
    d = U([2, -2, 1, -1], forward="amplitude")["fwd"]
    np.testing.assert_allclose(d, np.array([7 / 6, 1 / 3]) * L ** 2)   # t side (u with d), u side (u with d~)
    a = U([2, 21, 22, 2], forward="amplitude", soft_x0=0.7)
    np.testing.assert_allclose(a["fwd"], np.array([4 / 3, -1 / 6]) * L ** 2)   # t side quark exchange C_F; u side: the quark forward
    assert "soft" not in a and "soft" in U([2, 21, 22, 2], forward=True, soft_x0=0.7)
    assert "soft" not in U([2, -2, 21, 22], forward="amplitude", soft_x0=0.7)
    Z = _two_to_two(E, c, 91.19)
    zz = {}
    loop_factor(Z, np.tile([2, -2, 21, 23], (2, 1)), forward="amplitude", soft_x0=0.7, parts=zz)
    assert "soft" in zz
    # A4 (design rev 5-7, Dixon-Kunszt-Signer): massive finals take C_F (L^2 - sum l_i^2) - 3 C_F (L - sum l_i),
    # l_i = ln(1 + M_i^2/|t|); at |t| >> M^2 it is 'channel''s C_F (L^2 - 3L)
    for E_ in (250.0, 5e4):
        ZZ = _two_to_two(E_, c, 91.19, 91.19)
        q = ZZ.reshape(-1, 4, 4)
        tX = np.minimum(np.abs(lf._dot(q[:, 0] - q[:, 2], q[:, 0] - q[:, 2])), np.abs(lf._dot(q[:, 0] - q[:, 3], q[:, 0] - q[:, 3])))
        Lz, l = np.log((2 * E_) ** 2 / tX), np.log1p(91.19 ** 2 / tX)
        pa, pc = {}, {}
        loop_factor(ZZ, np.tile([2, -2, 23, 23], (2, 1)), forward="amplitude", parts=pa)
        loop_factor(ZZ, np.tile([2, -2, 23, 23], (2, 1)), forward="channel", parts=pc)
        np.testing.assert_allclose(pa["fwd"], 4 / 3 * (Lz ** 2 - 2 * l ** 2) - 4 * (Lz - 2 * l), rtol=1e-10)
        np.testing.assert_allclose(pc["fwd"], 4 / 3 * Lz ** 2 - 4 * Lz, rtol=1e-10)
    # b b~ -> W+ W-: the exchange side's quark is a top, no published form: today's massless term kept
    WW = _two_to_two(5e4, np.array([-0.9999999]), 80.4, 80.4)
    pa, pc = {}, {}
    loop_factor(WW, np.array([[5, -5, 24, -24]]), forward="amplitude", parts=pa)
    loop_factor(WW, np.array([[5, -5, 24, -24]]), forward="channel", parts=pc)
    np.testing.assert_allclose(pa["fwd"], pc["fwd"], rtol=1e-12)


def test_forward_amplitude_w_exchange_side():
    """step 27 (i)'s bug: on u s -> c d and d s~ -> c~ u's u side a W connects both pairs (colourless exchange), so the
    quark-pair term must not fire there; the t side (no exchange, legs 1 and 3 quarks) keeps -<T_1.T_3>/B"""
    import loop_factor as lf
    E, c = 250.0, np.array([0.99, -0.99])
    q = _two_to_two(E, c).reshape(-1, 4, 4)
    s = lf._dot(q[:, 0] + q[:, 1], q[:, 0] + q[:, 1])
    M = np.broadcast_to(np.arange(16.0).reshape(4, 4) + 1, (2, 4, 4))   # any colour matrix: only the branch is tested
    L2 = lf._Lside(q, s) ** 2
    for pdg in ([2, 3, 4, 1], [1, -3, -4, 2]):
        out = lf._fwd_amplitude(q, np.array(pdg), s, [0, 1, 2, 3], M)
        np.testing.assert_allclose(out, [-M[0, 0, 2] * L2[0], 0.0])   # t side (c = 0.99), u side (W) 0


def test_amp_version_follows_the_values(monkeypatch):
    """the id is U_amp's values on probe rows: a change to a helper it reads (_charge) changes it"""
    import loop_factor as lf
    v = lf.amp_version()
    assert lf.amp_version() == v
    with monkeypatch.context() as m:
        m.setattr(lf, "_charge", lambda x: 0.0)
        assert lf.amp_version() != v
    # a sign flip of the forward term (K = sqrt(1 + U^2) would not see it on a row where it is all of U)
    f = lf._fwd_amplitude
    with monkeypatch.context() as m:   # a change on the top-exchange gate's side alone (b b~ -> W+ W-)
        m.setattr(lf, "_fwd_amplitude", lambda p, pdg, *a, **k: f(p, pdg, *a, **k) * (2.0 if abs(int(pdg[0])) == 5 else 1.0))
        assert lf.amp_version() != v
    monkeypatch.setattr(lf, "_fwd_amplitude", lambda *a, **k: -f(*a, **k))
    assert lf.amp_version() != v


def test_forward_amplitude_versioned():
    """the stats carry 'amplitude@<id>'; another id is refused by the frozen-stats check and by loop_factor"""
    from experiment import check_frozen_target_over_born, loop_forward
    import loop_factor as lf
    v = loop_forward("amplitude")
    assert v == "amplitude@" + lf.amp_version() and loop_forward(v) == v
    cfg = {"target_over_born": True, "target_loop_subtract": "U", "target_loop_factor_forward": "amplitude"}
    check_frozen_target_over_born({"target_over_born": True, "target_loop_subtract": "U", "target_loop_factor_forward": v}, cfg, None, False)
    with pytest.raises(AssertionError, match="target_loop_factor_forward"):
        check_frozen_target_over_born({"target_over_born": True, "target_loop_subtract": "U", "target_loop_factor_forward": "amplitude@0"}, cfg, None,
                                      False)
    with pytest.raises(AssertionError, match="another U"):
        loop_factor(_two_to_two(250.0, np.array([0.5])), np.array([[2, -2, 1, -1]]), forward="amplitude@0")


def test_published_u_is_pinned():
    """forward='published' (plan loop_r step 30) is the default target's U: its formula never changes under this name,
    so a checkpoint evaluates with the U it was trained on. If this fails, give the new formula a new name."""
    import loop_factor as LF
    assert LF.published_version() == "bb18e1af0b26"
    assert LF.amp_version() == "e1e21c1b799e"


def _coll5(z=0.3, th=1e-4, e=500.0):
    """legs 2, 3 collinear at fractions z, 1 - z, recoiling on leg 4; (1, 5, 4)"""
    a, b = np.array([np.sin((1 - z) * th), 0, np.cos((1 - z) * th)]), np.array([-np.sin(z * th), 0, np.cos(z * th)])
    k = np.stack([np.r_[z * e, z * e * a], np.r_[(1 - z) * e, (1 - z) * e * b]])
    r = -k[:, 1:].sum(0)
    k5 = np.r_[np.linalg.norm(r), r]
    h = (k[:, 0].sum() + k5[0]) / 2
    bx = np.array([0.6, 0, 0.8])
    return np.stack([np.r_[h, h * bx], np.r_[h, -h * bx], k[0], k[1], k5])[None]


def _pub(p, pdg, **k):
    import loop_factor as LF
    parts = {}
    LF.loop_factor(p.reshape(len(p), -1), np.tile(pdg, (len(p), 1)), soft_x0=0.7, forward="published", parts=parts, **k)
    return {n: np.broadcast_to(np.asarray(v, float), (len(p),)) for n, v in parts.items()}


def test_published_collinear_limits():
    """the splitting logs on a collinear outgoing pair: the change of U_dl + coll with the angle at fixed z is the
    published (C_P - C_i - C_j) l^2/2 + l [(C_P + C_i - C_j) ln z + (C_P + C_j - C_i) ln(1 - z)] + b l; b only for g -> q q~"""
    import loop_factor as LF
    CF, CA, z = LF.CF, LF.CA, 0.3
    ln = lambda p: np.log((p[:, 0, 0] + p[:, 1, 0]) ** 2 / (2 * LF._dot(p[:, 2], p[:, 3])))[0]
    P, Q = _coll5(z, 1e-4), _coll5(z, 1e-6)
    for pdg, a, b in (([-11, 11, 2, 21, -2], -CA, (2 * CF - CA) * np.log(z) + CA * np.log(1 - z)),
                      ([2, -2, 22, 21, 22], None, None)):
        if a is None:      # nothing: a photon and a gluon do not split from one leg
            assert LF._coll_limit(P, pdg, np.ones(1), [0, 1, 3], np.zeros((1, 3, 3)), 2, 3, P[:, :, 0]) is None
            continue
        u, w = _pub(P, pdg), _pub(Q, pdg)
        got = sum(w[k][0] - u[k][0] for k in ("dl", "soft", "coll"))
        l1, l2 = ln(P), ln(Q)
        assert abs(got - (a / 2 * (l2 ** 2 - l1 ** 2) + b * (l2 - l1))) < 1e-2, pdg


def test_published_singlet_pair_is_the_form_factor():
    """two quark lines that meet only through a Z and radiate a Higgs: U = sum over lines of -C_F l^2 - 3 C_F l at every scale"""
    import loop_factor as LF
    r = np.random.default_rng(1)
    p = _massless(r, 6, 3)
    cc = np.broadcast_to(np.kron(np.eye(2), [[LF.CF, -LF.CF], [-LF.CF, LF.CF]]), (6, 4, 4))
    u = _pub(p, [2, -2, 1, -1, 25], cc=cc, cc_legs=[0, 1, 2, 3])
    l = np.log((2 * LF._dot(p[:, 0], p[:, 1])) / (2 * LF._dot(p[:, 2], p[:, 3])))
    np.testing.assert_allclose(sum(u.values()), -LF.CF * l ** 2 - 3 * LF.CF * l, atol=1e-9)


def test_published_soft_any_born_is_the_older_soft_term():
    """on a q q~ g Born the general soft term is -C_A (l_ig l_jg - l_ig l_ij - l_jg l_ij + l_ij^2), the older U's"""
    import loop_factor as LF
    p = _massless(np.random.default_rng(2), 8, 3)
    col, M = LF.colour_matrix([-11, 11, 2, -2, 21])
    s = 2 * LF._dot(p[:, 0], p[:, 1])
    L = lambda i, j: np.log(s / (2 * LF._dot(p[:, i], p[:, j])))
    li, lj, lij = L(2, 4), L(3, 4), L(2, 3)
    out = LF._soft_limit(p, [-11, 11, 2, -2, 21], s, col, np.broadcast_to(M, (8, 3, 3)), 4)
    fwd = out + LF.CA * (li * lj - li * lij - lj * lij + lij ** 2)
    np.testing.assert_allclose(fwd, 0.0, atol=1e-9)


def test_published_reduced_colour_solves_the_soft_limit():
    """the four-leg colour of the Born without its soft gluon is recovered from the emission shares"""
    import loop_factor as LF
    M = np.array(LF._UUDD)
    e = np.abs(np.random.default_rng(3).normal(size=(5, 4, 4))) + 0.1
    e = e + e.transpose(0, 2, 1)
    e[:, range(4), range(4)] = 0
    w = M * e
    np.testing.assert_allclose(LF._reduced_colour([LF.CF] * 4, e, w.sum(2) / (w.sum((1, 2))[:, None] / 2)) * (1 - np.eye(4)),
                               np.broadcast_to(M * (1 - np.eye(4)), (5, 4, 4)), atol=1e-6)


def test_published_gap_is_the_regge_log_and_the_code_agrees_with_the_2_to_2_form():
    """one gluon across a gap: d(U)/d ln^2 s of V/B - U_dl is C_A, and its single log is _single_c0's"""
    import loop_factor as LF
    M = np.array(LF._UUDD)[[0, 2, 1, 3]][:, [0, 2, 1, 3]]     # u d~ -> u d~ + photon through one gluon
    one = np.broadcast_to(M, (1, 4, 4))
    out = []
    for E in (1e5, 1e6):       # fixed side kinematics (u photon | d~), s_hat grows
        kt = np.array([40.0, 0, 0])
        g = np.array([-25.0, 30.0, 0])
        k5 = np.r_[np.sqrt(g @ g + (0.4 * E) ** 2), g[:2], 0.4 * E]
        k3 = np.r_[0, kt[:2], 0.6 * E]
        k3[0] = np.linalg.norm(k3[1:])
        q = -(k3 + k5)[1:]
        k4 = np.r_[0, q[:2], -E]
        k4[0] = np.linalg.norm(k4[1:])
        tot = k3 + k4 + k5
        a, b = (tot[0] + tot[3]) / 2, (tot[0] - tot[3]) / 2
        p = np.stack([[a, 0, 0, a], [b, 0, 0, -b], k3, k4, k5])[None]
        s = np.array([4 * a * b])
        inv = {(i, j): np.abs(2 * LF._dot(p[:, i], p[:, j])) / s for i in range(5) for j in range(i + 1, 5)}
        G = {A: (y, t) for A, y, t in LF._gap_limits(p, [2, -1, 2, -1, 22], s, [0, 1, 2, 3], one, inv)}
        P = p[:, 0] - p[:, 2] - p[:, 4]
        out.append((np.log(s / np.abs(LF._dot(P, P)))[0], G[(2, 4)][1][0], G[(2, 4)][0][0]))
    (L1, t1, y1), (L2, t2, y2) = out
    b = 2 * LF.GAM["g"] - 4 * LF.GAM["q"]
    slope = (t2 - t1) / (L2 - L1)
    assert y2 < y1 < 1e-4
    # -1/2 sum T.T ln^2(|t|/s_IJ) = C_A L^2 + L x, x the rapidity offsets, O(1)
    assert abs(slope - (LF.CA * (L1 + L2) + b)) < 2 * LF.CA * abs(np.log(0.6 * 0.4)), slope


def test_published_heavy_quark_loop():
    """V/B of u u~ -> d d~ from MadGraph's loop_sm (massive b) less that of loop_sm-no_b_mass is 4 [P(s/m_b^2) + 5/18]: the
    numbers of data/forward_synth_all.json (uubar_ddbar_qcdborn_nlo less v4_bbx_ccx_qcdborn_nlo) at 1 and 100 TeV"""
    for rs, want in ((1e3, 7.146835), (1e5, 13.287151)):
        p = _two_to_two(rs / 2, np.array([0.3]))
        p = p.reshape(1, 4, 4)
        d = _pub(p, [2, -2, 1, -1], mb=4.7)["vp"] - _pub(p, [2, -2, 1, -1])["vp"]
        assert abs(d[0] + 10 / 9 - want) < 1e-5


def test_published_u_is_finite_and_bounded_off_the_limits():
    """no limit's term runs away where it is off: |soft + coll + gap| stays of the size of the logs on random events"""
    import loop_factor as LF
    p = _massless(np.random.default_rng(4), 400, 3)
    M = np.broadcast_to(np.array(LF._UUDD)[[0, 2, 1, 3]][:, [0, 2, 1, 3]], (400, 4, 4))
    u = _pub(p, [2, -1, 2, -1, 22], cc=M, cc_legs=[0, 1, 2, 3])
    x = sum(u.get(k, 0.0) for k in ("soft", "coll", "gap"))
    assert np.isfinite(x).all() and np.abs(x).max() < 200


@pytest.mark.parametrize("name,kind,moves,left", [
    ("v4_bg_bgg_nlo", "gaps", 38, 4.1), ("v4_bbx_aag_nlo", "gaps", 38, 4.1),      # two gaps, finals 2 to 7 apart in rapidity
    ("v4_gg_ttx_nlo", "tops", 300, 1.1), ("v4_ddx_ttx_nlo", "tops", 300, 1.1), ("ee_ttbarg_nlo", "tops", 280, 1.0)])
def test_published_against_placed_truth(name, kind, moves, left):
    """MadLoop's V/B on placed points (analysis/loop_r/published_points.py): V/B - U_dl runs with the gap or with sqrt(s_hat)
    (0.5 to 300 TeV), V/B - U stays, from the second gap spacing or from 30 TeV on (|t| > m_t^2 at every angle)"""
    import json
    import os
    r = json.load(open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "analysis", "loop_r", "data", "published_points.json")))[name]
    c0 = np.array([np.nan if v is None else v for v in r["c0"]])
    u = _pub(np.array(r["p"]), r["pdg"], mb=4.7 if name == "udbar_tbbar_nlo" else 0.0,
             **(dict(cc=np.array(r["cc"]), cc_legs=r["cc_legs"]) if "cc" in r else {}))
    for key in {k for k, d in zip(r["key"], r["kind"]) if d == kind}:
        i = np.array([j for j, k in enumerate(zip(r["key"], r["kind"])) if k == (key, kind) and np.isfinite(c0[j])])
        a, b = (c0 - u["dl"])[i], (c0 - sum(u.values()))[i]
        assert abs(a[-1] - a[0]) > moves and np.ptp(b[np.array(r["x"])[i] >= (3 if kind == "gaps" else 3e4)]) < left, (key, a, b)


def test_published_exchanged_top_against_placed_truth():
    """b b~ -> W+ W- (MadLoop, data/forward_synth_all.json): at fixed |u|/s_hat = 0.1 V/B - U_dl falls by the Yukawa coupling's log from 1 to
    100 TeV, and for |u| << m_t^2 it stops growing as the massive propagator does; V/B - U stays"""
    import json
    import os
    from analysis.loop_r import forward_synth as FS
    e, old, new = json.load(open(FS.OUT_ALL))["v4_bbx_wpwm_nlo:u"], [], []
    for rs in ("1000", "10000", "100000"):
        p, v = FS.events(float(rs), "u", *e["masses"], FS.V_MASSIVE if rs == "100000" else FS.V)
        c0, u = np.array(e[rs]["c0"], float), _pub(p, e["pdg"])
        old, new = old + [c0 - u["dl"] - u["fwd"]], new + [c0 - sum(u.values())]
    assert old[2][0] - old[0][0] < -50 and abs(new[2][0] - new[0][0]) < 8
    assert np.ptp(np.concatenate(new)) < 13, [np.round(x, 1) for x in new]


@pytest.mark.parametrize("pdg", [[2, 21, 22, 22, 2], [2, -2, 22, 23, 21], [2, -1, 24, 21, 22], [1, -1, 6, -6, 22], [5, -5, 24, -24, 22], [1, 21, 23, 1]])
def test_published_u_knows_no_names(pdg):
    """U follows from colour, charge, mass and momenta: the same under exchange of the beams, of the finals, under charge conjugation and between
    generations of massless quarks"""
    m = [{23: 91.188, 24: 80.419, 6: 172.5}.get(abs(x), 0.0) for x in pdg[2:]]
    r = np.random.default_rng(3)
    d = r.normal(size=(200, len(m), 3)) * 300
    d[:, -1] = -d[:, :-1].sum(1)
    k = np.concatenate([np.sqrt((d ** 2).sum(-1) + np.square(m))[..., None], d], -1)
    h, z = k[:, :, 0].sum(1) / 2, np.zeros(200)
    p = np.concatenate([np.stack([np.stack([h, z, z, h], -1), np.stack([h, z, z, -h], -1)], 1), k], 1)
    u = lambda q, x: sum(_pub(q, list(x)).values())
    n = len(pdg)
    beams, finals = [1, 0, *range(2, n)], [0, 1, *range(n - 1, 1, -1)]
    for q, x in ((p[:, beams], [pdg[i] for i in beams]), (p[:, finals], [pdg[i] for i in finals]), (p, [x if x in (21, 22, 23) else -x for x in pdg]),
                 (p, [x + 2 * int(np.sign(x)) if abs(x) in (1, 2) else x for x in pdg])):
        assert np.abs(u(q, x) - u(p, pdg)).max() < 1e-7, x
