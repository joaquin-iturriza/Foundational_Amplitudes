"""ft_edge h8_read.nll_terms: the Gaussian NLL and its split are read whatever the run trains; under
training.heterosc_mu_only the optimizer's loss is the MSE and the flag is restored.
    .venv-cpu/bin/python -m pytest tests/test_ft_edge_h8_read.py
"""
import os, sys, types

import torch
from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis", "ft_edge"))
from experiment import AmplitudeExperiment as E  # noqa: E402
from h8_read import nll_terms  # noqa: E402


def fake(mu_only):
    cfg = OmegaConf.create({"training": {"loss": "HETEROSC", "heterosc_beta": 0.0, "heterosc_mu_only": mu_only,
                                         "is_weight_path": None}})
    OmegaConf.set_struct(cfg, True)
    ex = types.SimpleNamespace(cfg=cfg, device=torch.device("cpu"), model=types.SimpleNamespace(training=True))
    for name in ("_per_event_loss", "_is_weighted", "_get_is_weights"):
        setattr(ex, name, types.MethodType(getattr(E, name), ex))
    return ex


def test_nll_terms_both_losses():
    torch.manual_seed(0)
    y = torch.randn(7, 1, dtype=torch.float64)
    mu = (y + 0.1 * torch.randn(7, 1, dtype=torch.float64)).requires_grad_()
    sg = (0.05 + torch.rand(7, 1, dtype=torch.float64)).requires_grad_()
    want = ((y - mu) ** 2 / (2 * sg ** 2) + torch.log(sg))[:, 0]
    for mu_only in (False, True):
        ex = fake(mu_only)
        nll, nmu, nsg, train = nll_terms(ex, mu, y, sg)
        assert torch.allclose(nll, want) and torch.allclose(nmu, want) and torch.allclose(nsg, want)
        assert torch.allclose(train, ((mu - y) ** 2)[:, 0] if mu_only else want)
        assert bool(ex.cfg.training.heterosc_mu_only) == mu_only
        # the split's gradients sum to the NLL's (mean term through mu only, sigma term through sigma only)
        g = torch.autograd.grad(nll.sum(), (mu, sg), retain_graph=True)
        gm = torch.autograd.grad(nmu.sum(), (mu, sg), retain_graph=True, allow_unused=True)
        gs = torch.autograd.grad(nsg.sum(), (mu, sg), retain_graph=True, allow_unused=True)
        assert gm[1] is None and gs[0] is None
        assert torch.allclose(g[0], gm[0]) and torch.allclose(g[1], gs[1])
