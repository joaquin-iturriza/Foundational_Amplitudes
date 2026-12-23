"""s26_start.py (ft_edge step 26 B, C): the start's share under weight decay alone, and the momentum read's two modes:
with the updates multiplied by 0 the weights stand still and the buffer goes to grad / (1 - momentum)."""
import os, sys, types
import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis", "ft_edge")]
import s26_start as S  # noqa: E402
from optim.muon import MuonAdamW  # noqa: E402


class Exp:
    def __init__(self):
        torch.manual_seed(0)
        self.model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 1))
        self.optimizer = MuonAdamW([{"params": list(self.model.parameters())}], lr=1e-2, muon_filter=lambda p: p.shape == (4, 4), mup=False)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda i: 1.0)
        self.cfg = OmegaConf.create({"training": {"clip_grad_norm": 5}})
        self.train_loader, self.train_grad_norm = [(torch.randn(16, 4), torch.randn(16, 1) * 100)], []

    _cycle = staticmethod(lambda it: (b for _ in range(10 ** 6) for b in it))

    def _step(self, data, step):
        self.optimizer.zero_grad()
        ((self.model(data[0]) - data[1]) ** 2).mean().backward()
        self.train_grad_norm.append(float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5)))
        self.optimizer.step(); self.scheduler.step()


def test_momentum_still_and_moving(monkeypatch):
    e = Exp(); [e._step(e.train_loader[0], 0) for _ in range(3)]
    c = {"model": {k: v.clone() for k, v in e.model.state_dict().items()}, "optimizer": e.optimizer.state_dict(), "scheduler": e.scheduler.state_dict()}
    import copy; c = copy.deepcopy(c)
    monkeypatch.setattr(S, "ckpt", lambda rd, k: copy.deepcopy(c) if k == 23320 else None)
    r = S.momentum("x", e)["reads"]
    assert [(x["step"], x["mode"], x.get("missing", False)) for x in r] == [(23320, "schedule", False), (34000, "schedule", True), (23320, "still", False)]
    still = r[2]
    assert np.allclose(still["grad_all"], 5, rtol=1e-4) and np.ptp(still["grad_muon"]) < 1e-5
    assert abs(still["buffer"][-1] / (still["grad_muon"][0] / 0.05) - 1) < 0.02   # one batch, weights still: aligned gradients
    assert np.isclose(r[0]["buffer"][0], still["buffer"][0]) and r[0]["buffer"][-1] != still["buffer"][-1]


def test_pool_order():
    """events rotated, boosted, scaled, in float32 and shuffled find their own rows"""
    from scipy.spatial import cKDTree
    from scipy.stats import special_ortho_group
    rng, n, m = np.random.default_rng(0), 5000, 173.0
    q, c = rng.uniform(362, 1000, n), rng.uniform(-1, 1, n)
    b, s = np.sqrt(1 - (2 * m / q) ** 2), np.sqrt(1 - c ** 2)
    t = np.c_[s, 0 * c, c] * (b * q / 2)[:, None]
    z = np.tile([0, 0, 1.0], (n, 1)) * (q / 2)[:, None]
    P = np.stack([np.c_[q / 2, z], np.c_[q / 2, -z], np.c_[q / 2, t], np.c_[q / 2, -t]], 1) / q[:, None, None]
    rot = np.eye(4); rot[1:, 1:] = special_ortho_group.rvs(3, random_state=1)
    g, v = 1 / np.sqrt(1 - 0.09), 0.3
    boost = np.eye(4); boost[0, 0] = boost[1, 1] = g; boost[0, 1] = boost[1, 0] = g * v
    o = rng.permutation(n)
    x = torch.tensor((P @ rot.T @ boost.T)[o].reshape(-1, 4), dtype=torch.float32)
    assert np.array_equal(S.pool_order(x, np.arange(n + 1) * 4, cKDTree(np.c_[b, c])), o)


def test_decay(tmp_path):
    np.savez(tmp_path / "train_steps.npz", step=np.arange(4), lr=np.full(4, 0.1), grad_norm=np.array([1, np.nan, 1, 1]))
    assert np.isclose(S.decay(str(tmp_path), 3, 0.5), 0.95 ** 2)


def test_muon_names():
    n, p, wd = S.muon(types.SimpleNamespace(model=(e := Exp()).model, optimizer=e.optimizer))
    assert n == ["0.weight"] and wd == e.optimizer.param_groups[0]["weight_decay"]
