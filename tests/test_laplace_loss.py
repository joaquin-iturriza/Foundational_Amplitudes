"""training.heterosc_dist=laplace (D636): the Laplace NLL's mu optimum is the conditional median, the Gaussian's the mean."""
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from losses import HeteroscedasticLoss


def _fit(dist):
    g = torch.Generator().manual_seed(0)
    y = torch.distributions.LogNormal(0.0, 1.0).sample((20000,))   # skewed: median 1, mean e^0.5
    mu, ls = torch.zeros(1, requires_grad=True), torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([mu, ls], lr=0.05)
    loss = HeteroscedasticLoss(dist)
    for _ in range(3000):
        opt.zero_grad(); loss(mu.expand_as(y), y, ls.exp().expand_as(y)).backward(); opt.step()
    return float(mu), float(y.median()), float(y.mean())


def test_laplace_median():
    mu, med, mean = _fit("laplace")
    assert abs(mu - med) < 0.03, (mu, med)


def test_gaussian_mean():
    mu, med, mean = _fit("gaussian")
    assert abs(mu - mean) < 0.03, (mu, mean)


if __name__ == "__main__":
    test_laplace_median(); test_gaussian_mean(); print("OK")
