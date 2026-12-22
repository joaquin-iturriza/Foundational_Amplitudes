"""h8_read.lanczos: the top eigenpairs of a known low-rank-plus-small symmetric matrix (the Gauss-Newton shape of step 20)."""
import os, sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis", "ft_edge"))


def test_lanczos_top_eigenpairs():
    import h8_read as H
    n = 400
    g = torch.Generator().manual_seed(0)
    J = torch.randn(20, n, generator=g, dtype=torch.float64)
    A = J.T @ J / 20 + 1e-4 * torch.eye(n, dtype=torch.float64)
    ev, ritz, hist, res = H.lanczos(lambda v: A @ v, n, "cpu")
    assert max(res) < 1e-6
    true = torch.linalg.eigvalsh(A).flip(0)[:H.TOP_K]
    assert all(abs(a - float(b)) < 1e-6 * float(true[0]) for a, b in zip(ev, true))
    for e, r in zip(ev, ritz):
        assert float((A @ r - e * r).norm()) < 1e-5 * float(true[0])
