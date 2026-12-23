"""Version 2 of the closed-form two-loop U (twoloop_constants.u2v2_*): its polylogarithms, the pole cancellation of every
limit factor (a transcription error in a pole term breaks it), and the limits of the joins. Synthetic points only."""
import numpy as np
import pytest

import twoloop_constants as tc


def test_polylog():
    mp = pytest.importorskip("mpmath")
    x = np.concatenate([-np.logspace(7, -6, 14), np.logspace(-6, -1, 6), np.linspace(0, 1, 40)[1:-1], [1 - 1e-6]])
    for n in (1, 2, 3, 4):
        assert np.allclose(tc._polylog(n, x), [float(mp.re(mp.polylog(n, v))) for v in x], rtol=1e-9), n


def test_poles_cancel(monkeypatch):
    seen = []
    mul = tc._mul

    def finish(D, r1, dip, f=tc._finish):
        P = f(D, r1, dip)
        n = r1.shape[1]
        R1 = (r1 - tc._ser({-1: tc._B / 2}, n)) / tc.KAP
        R2 = (D - mul(tc._ser({-1: tc._B}, 1), r1)
              + tc._ser({-1: -tc._B1 / 4, -2: tc._B ** 2 / 4}, n)) / tc.KAP ** 2
        I1 = -mul(tc._gam(1, (-1, -1)), sum(s * mul(tc._ser({-2: 1, -1: g}, 1), tc._pow(l)) for s, g, l in dip))
        I2 = (-mul(tc._ser({-1: tc.B0}, 1), I1)
              + mul(tc._gam(-1, (1, -2), (-1, -1)), tc._ser({-1: tc.B0, 0: tc.KCUSP}, 1), tc._twice(I1))
              + mul(tc._gam(1, (-1, -1)), tc._ser({-1: tc._HG}, 1)))
        seen.append(max(np.abs((R1 - I1)[:4]).max(), np.abs((R2 - I2)[:4]).max()))
        return P

    monkeypatch.setattr(tc, "_finish", finish)
    w, l, k = np.linspace(0, 1, 6)[1:-1], np.arange(-13, -1, 3), np.linspace(-2, 0, 4)
    tc._soft2(l, l + 1, k, tc.GQ, tc.GG)
    for qg in (True, False):
        for same in (True, False):
            tc._coll2(w, l, qg, same, k, k)
    assert len(seen) == 5 and max(seen) < 1e-9


def test_soft_is_the_soft_end_of_the_collinear_forms():
    """q -> q g and g -> g g at w -> 0 become the soft factor (s_bk = w s_Pk, parent invariant s_Pk)."""
    w, l, k = np.logspace(-7, -7, 1), np.full(1, -20), np.log(np.ones(1) / 2)
    s = tc._soft2(l, np.log(w) + k, k, tc.GQ, tc.GG)
    for same in (True, False):
        assert np.allclose(tc._coll2(w, l, True, same, None, k), s, rtol=1e-5)
    g = tc._soft2(np.log(w) + k, l, k, tc.GQ, tc.GG)
    for same in (True, False):
        assert np.allclose(tc._coll2(w, l, False, same, k, k), g, rtol=1e-5)


def _events(n, seed=0):
    """Massless 2 -> 4 points (RAMBO), E in GeV, incoming first."""
    r = np.random.default_rng(seed)
    q = r.normal(size=(n, 4, 3))
    e = -np.log(r.random((n, 4)) * r.random((n, 4)))
    q = np.concatenate([e[..., None], e[..., None] * q / np.linalg.norm(q, axis=-1, keepdims=True)], -1)
    Q = q.sum(1)
    M = np.sqrt(Q[:, 0] ** 2 - (Q[:, 1:] ** 2).sum(1))
    b, g = -Q[:, 1:] / M[:, None], Q[:, 0] / M
    bq = (b[:, None] * q[..., 1:]).sum(-1)
    p0 = g[:, None] * q[..., 0] + bq
    p = q[..., 1:] + b[:, None] * (q[..., 0] + bq / (1 + g)[:, None])[..., None]
    out = np.concatenate([p0[..., None], p], -1) / M[:, None, None] * 1000
    inc = np.zeros((n, 2, 4))
    inc[:, :, 0], inc[:, 0, 3], inc[:, 1, 3] = 500, 500, -500
    return np.concatenate([inc, out], 1)


def test_uugg_same_for_either_gluon_order():
    p = _events(500)
    a, b = tc.u2v2_uugg(np.zeros(500), p), tc.u2v2_uugg(np.zeros(500), p[:, [0, 1, 2, 3, 5, 4]])
    assert np.isfinite(a).all() and np.allclose(a, b, rtol=1e-9, atol=1e-6)


def test_gg_mean_joins_the_soft_mean():
    """Both orderings summed in each: the g || g form at w -> 0 is the soft form."""
    w, l, li, lk = np.logspace(-6, -6, 1), np.log([1e-9]), np.log([0.1]), np.log(4 * np.ones(1) / 5)
    s = np.array([tc._soft2(np.log(w) + li, l, li, tc.GQ, tc.GG), tc._soft2(l, np.log(w) + lk, lk, tc.GG, tc.GQ)])
    soft = tc._u2v2_mean(np.ones((2, 1)), s[:, 0], s[:, 1])
    g = np.array([tc._coll2(w, l, False, True, li, lk), tc._coll2(1 - w, l, False, True, li, lk)])
    assert np.allclose(tc._u2v2_mean(np.ones((2, 1)), g[:, 0], g[:, 1]), soft, rtol=1e-5)


def test_tt_joins():
    c = np.linspace(-1, 1, 5)[1:4] + 0.1
    for ini in ("qq", "gg"):
        assert np.allclose(tc.u2v2_tt(np.full(3, 1e-5), c, ini), tc.u2_tt(np.full(3, 1e-5), c, ini), rtol=1e-9)
    assert np.allclose(tc.u2v2_tt(np.full(3, 0.9), c, "gg"), tc.u2v2_tt(np.full(3, 0.9), -c, "gg"))   # Bose symmetry


def test_hh_limits():
    d = np.diff(tc.u2v2_hh(10 ** 6 * np.array([1, np.e])))[0]
    assert abs(d + 16) < 1e-6   # -8 per unit of ln s
