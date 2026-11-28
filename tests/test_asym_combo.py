"""model.input_asym_regular_target=emission (wrappers._asym_mu with logF): log(|M|^2 F) = log(sum_t exp(c_t) D_t F + exp(r)).
(1) with every D_t off it is the regular readout alone, whatever F: the emission-scale target's head; (2) where one D_t
dominates, lse - log F - (c_t + log D_t) -> 0: the factor's form of |M|^2, F divided back out; (3) logF=None is the
factor arm unchanged."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wrappers import _asym_mu  # noqa: E402

B, n, T = 3, 5, 2
ptr = torch.tensor([0, 5, 10, 15])
sd = torch.tensor(2.3, dtype=torch.float64)
g = torch.Generator().manual_seed(0)
mu_raw = torch.randn(B, generator=g, dtype=torch.float64)
alpha = torch.randn(B * n, generator=g, dtype=torch.float64)
members = torch.tensor([[2, 3, 4], [2, 4, -1]])
logF = torch.tensor([-7.0, 0.5, 12.0], dtype=torch.float64)


def test_terms_off_is_the_factor_target():
    logD = torch.randn(B, T, generator=g, dtype=torch.float64)
    off = torch.zeros(B, T, dtype=torch.bool)
    a = _asym_mu(mu_raw, alpha, ptr, n, logD, off, members, sd, logF=logF)
    b = _asym_mu(mu_raw, alpha, ptr, n, logD, off, members, sd)
    assert torch.allclose(a, b)
    assert torch.allclose(a * sd, sd * 10 * torch.tanh(mu_raw / 10))


def test_limit_is_the_factor_form():
    on = torch.tensor([[True, False]] * B)
    for big in (30.0, 60.0):
        logD = torch.full((B, T), big, dtype=torch.float64)
        lse = _asym_mu(mu_raw, alpha, ptr, n, logD, on, members, sd, logF=logF) * sd
        lse0 = _asym_mu(mu_raw, alpha, ptr, n, logD, on, members, sd) * sd
        gap = (lse - logF - lse0).abs().max()     # lse0 -> c_t + log D_t in the same limit
        assert gap < 1e-9 * (60 / big) ** 0 + torch.exp(torch.tensor(-big + 25.0)), (big, gap)


def test_none_unchanged():
    logD = torch.randn(B, T, generator=g, dtype=torch.float64)
    on = torch.tensor([[True, True], [True, False], [False, True]])
    a = _asym_mu(mu_raw, alpha, ptr, n, logD, on, members, sd, logF=None)
    b = _asym_mu(mu_raw, alpha, ptr, n, logD, on, members, sd)
    assert torch.equal(a, b)
