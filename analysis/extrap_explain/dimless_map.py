#!/usr/bin/env python3
"""extrap_explain step 11c: a target event x (final masses m_f) mapped onto a candidate process P's final masses M_f at
the same dimensionless kinematics: in the partonic rest frame sqrt(s') = sqrt(s) sum M_f / sum m_f (the profile
measure's sum m_f/sqrt(s) kept), every final 3-momentum direction kept, all scaled by one factor fixed by energy
conservation, massless beams along the incoming direction. The identity when M_f = m_f (in the rest frame).
    python analysis/extrap_explain/dimless_map.py   (selftest)
"""
import numpy as np


def _boost(p, b):
    """p (..., 4) boosted by velocity b (..., 3) (p -> rest frame of a system moving with b)"""
    b2 = np.sum(b * b, -1, keepdims=True)
    g = 1 / np.sqrt(1 - b2)
    bp = np.sum(b * p[..., 1:], -1, keepdims=True)
    gb = np.where(b2 > 0, (g - 1) / np.where(b2 > 0, b2, 1), 0)
    return np.concatenate([g * (p[..., :1] - bp), p[..., 1:] + gb * bp * b - g * b * p[..., :1]], -1)


def rest(mom):
    """(N, n, 4) events (2 beams first) -> the same in the rest frame of the incoming pair"""
    P = mom[:, 0] + mom[:, 1]
    return _boost(mom, (P[:, 1:] / P[:, :1])[:, None, :])


def dimless_map(mom, m, M, iters=100):
    """mom (N, n, 4), m the target's final masses (n-2), M the candidate's (n-2) -> (N, n, 4) on M, rest frame"""
    r = rest(np.asarray(mom, np.float64))
    m, M = np.asarray(m, float), np.asarray(M, float)
    rs = r[:, 0, 0] + r[:, 1, 0]
    rs2 = rs * M.sum() / m.sum()
    k = r[:, 2:, 1:] / rs[:, None, None]                     # dimensionless 3-momenta
    k2 = np.sum(k * k, -1)
    mu = M[None, :] / rs2[:, None]   # M_f / sqrt(s')
    lo, hi = np.zeros(len(r)), np.full(len(r), 2.0)
    E = lambda x: np.sqrt(x[:, None] ** 2 * k2 + mu ** 2).sum(1)
    while np.any(E(hi) < 1):
        hi = np.where(E(hi) < 1, 2 * hi, hi)
    for _ in range(iters):
        mid = (lo + hi) / 2
        big = E(mid) > 1
        hi, lo = np.where(big, mid, hi), np.where(big, lo, mid)
    xi = (lo + hi) / 2
    kp = xi[:, None, None] * k * rs2[:, None, None]
    out = np.empty_like(r)
    out[:, 2:, 1:] = kp
    out[:, 2:, 0] = np.sqrt(np.sum(kp * kp, -1) + M[None, :] ** 2)
    n = r[:, 0, 1:] / np.linalg.norm(r[:, 0, 1:], axis=-1, keepdims=True)
    out[:, 0, 0] = out[:, 1, 0] = rs2 / 2
    out[:, 0, 1:] = n * rs2[:, None] / 2
    out[:, 1, 1:] = -n * rs2[:, None] / 2
    return out


def _rambo_like(N, m, rs, rng):
    """test events: random directions, momenta scaled to rs (not flat; a test input only), boosted along z"""
    n = len(m)
    d = rng.normal(size=(N, n, 3))
    d -= d.mean(1, keepdims=True)
    k2 = np.sum(d * d, -1)
    lo, hi = np.zeros(N), np.full(N, 1e4)
    for _ in range(200):
        x = (lo + hi) / 2
        big = np.sqrt(x[:, None] ** 2 * k2 + np.asarray(m) ** 2).sum(1) > rs
        hi, lo = np.where(big, x, hi), np.where(big, lo, x)
    p = d * ((lo + hi) / 2)[:, None, None]
    ev = np.zeros((N, n + 2, 4))
    ev[:, 2:, 1:] = p
    ev[:, 2:, 0] = np.sqrt(np.sum(p * p, -1) + np.asarray(m) ** 2)
    ev[:, 0] = [rs / 2, 0, 0, rs / 2]
    ev[:, 1] = [rs / 2, 0, 0, -rs / 2]
    bz = rng.uniform(-0.6, 0.6, N)
    return _boost(ev, np.stack([0 * bz, 0 * bz, -bz], -1)[:, None, :])   # lab frame moving along z


def selftest():
    rng = np.random.default_rng(0)
    m, M = [172.5, 172.5, 125.0], [300.0, 300.0, 91.1876]
    ev = _rambo_like(500, m, 900.0, rng)
    r = rest(ev)
    assert np.allclose(r[:, :2].sum(1)[:, 1:], 0, atol=1e-8), "rest frame"
    same = dimless_map(ev, m, m)
    assert np.max(np.abs(same - r)) / 900 < 1e-12, np.max(np.abs(same - r))
    out = dimless_map(ev, m, M)
    tot = out[:, :2].sum(1) - out[:, 2:].sum(1)
    rs2 = out[:, 0, 0] + out[:, 1, 0]
    assert np.max(np.abs(tot)) / rs2.max() < 1e-9, "momentum conservation"
    msq = out[:, 2:, 0] ** 2 - np.sum(out[:, 2:, 1:] ** 2, -1)
    assert np.allclose(np.sqrt(np.maximum(msq, 0)), M, rtol=1e-9), "masses"
    assert np.allclose(rs2 / (r[:, 0, 0] + r[:, 1, 0]), sum(M) / sum(m)), "sum m_f/sqrt(s) kept"
    c = lambda a, b: np.sum(a * b, -1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
    assert np.allclose(c(out[:, 2:, 1:], r[:, 2:, 1:]), 1, atol=1e-12), "directions kept"
    print("dimless_map selftest ok")


if __name__ == "__main__":
    selftest()
