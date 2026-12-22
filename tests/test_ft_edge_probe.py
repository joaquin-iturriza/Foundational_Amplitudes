"""ft_edge step 22 Part A's one-step probe (trajectory.probe_from, probe_stats): the checkpoint's model, optimizer and
scheduler are restored (the lr at the start is the stored one), n steps of the run's own _step are taken, the
checkpoint file is never written, and the measures are in target units."""
import hashlib, os, re, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis", "ft_edge"))
import trajectory as TJ  # noqa: E402


class FakeExp:
    """a linear model with the run's pieces probe_from touches: optimizer, scheduler, _step, _cycle, train_loader"""
    def __init__(self, std):
        torch.manual_seed(0)
        self.model = torch.nn.Linear(3, 1)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-2)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=100)
        self.prepd_std = [np.array([std])]
        self.x, self.y = torch.randn(64, 3), torch.randn(64, 1) * 0.1
        self.train_loader = [(self.x[i:i + 16], self.y[i:i + 16]) for i in range(0, 64, 16)]
        self._consec_skips, self.steps_taken, self.train_loss = 0, [], []

    _cycle = staticmethod(lambda it: (b for _ in range(10 ** 6) for b in it))

    def _step(self, data, step):
        x, y = data
        if step == getattr(self, "skip_at", -1):
            return                           # a skipped update (_step's non-finite / max_grad_norm return)
        self.optimizer.zero_grad()
        ((self.model(x) - y) ** 2).mean().backward()
        self.optimizer.step()
        self.scheduler.step()
        self.steps_taken.append(step)
        self.train_loss.append(0.0)

    def read(self):
        with torch.no_grad():
            return self.model(self.x)[:, 0].double().numpy(), self.y[:, 0].double().numpy()


def _checkpoint(tmp_path, k):
    e = FakeExp(5.47)
    for i in range(k):
        e._step(e.train_loader[i % 4], i)
    p = os.path.join(tmp_path, f"model_run0_step{k}.pt")
    torch.save({"model": e.model.state_dict(), "optimizer": e.optimizer.state_dict(),
                "scheduler": e.scheduler.state_dict(), "step": k}, p)
    return p, e.scheduler.get_last_lr()[0], e.model.weight.detach().clone()


def test_restores_and_never_writes(tmp_path):
    p, lr_k, w_k = _checkpoint(str(tmp_path), 30)
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    e = FakeExp(5.47)                      # a fresh build: its own init and a fresh scheduler at step 0
    row = TJ.probe_from(e, p, 10, e.read)
    assert np.isclose(row["lr"][0], lr_k) and not np.isclose(lr_k, 1e-2)   # the stored lr, not the fresh one
    assert e.steps_taken == list(range(30, 40)) and row["step"] == 30 and row["n_steps"] == 10
    assert len(row["df_rms_each"]) == 10 and row["lr_after"][0] < row["lr"][0]   # the cosine went on from k
    assert hashlib.sha256(open(p, "rb").read()).hexdigest() == h
    assert not torch.equal(e.model.weight, w_k)   # it moved from the checkpoint's weights
    assert row["floor_rms"] == 0 and row["med_r0_floor"] == 0   # a deterministic read: no noise in either unit (revision 9)


def test_target_units():
    rng = np.random.default_rng(1)
    y = rng.normal(0, 0.027, 500)
    zs = [y + 0.01, y + 0.005, y + 0.002]          # two steps straight at the target, in standardised units
    a, b = TJ.probe_stats(zs, y, 1.0, [1e-3]), TJ.probe_stats(zs, y, 37.5, [1e-3])
    assert np.isclose(b["df_rms_per_step"], 37.5 * a["df_rms_per_step"])   # the same step moves 37.5x more on the target
    assert np.isclose(a["df_rms_per_step"], 0.008 / 2) and np.isclose(a["cos_df_neg_r0"], 1.0)
    assert np.isclose(a["df_rms_over_r0"], 0.8) and np.isclose(b["df_rms_over_r0"], 0.8)
    assert np.allclose(a["df_rms_each"], [0.005, 0.003])


def test_counts_skipped_steps(tmp_path):
    p, _, _ = _checkpoint(str(tmp_path), 30)
    e = FakeExp(5.47); e.skip_at = 33
    row = TJ.probe_from(e, p, 10, e.read)
    assert row["skipped"] == 1 and 33 not in e.steps_taken


def test_run_skips_continuation_offset(tmp_path):
    """a continuation's train_steps.npz counts from its start (23320 = increment_steps - iterations): run_skips on its
    read/ dir shifts the steps to absolute k (repo review ed74daaa9)"""
    import numpy as np, yaml
    import trajectory as TJ
    c = tmp_path / "trial_12100"; (c / "read").mkdir(parents=True)
    yaml.safe_dump({"training": {"increment_steps": 34000, "iterations": 10680}}, open(c / "config.yaml", "w"))
    g = np.ones(10680); g[24388 - 23320] = np.nan; g[24388 - 23320 + 600] = np.inf
    np.savez(c / "train_steps.npz", step=np.arange(10680), grad_norm=g)
    assert TJ.run_skips(str(c / "read"), 24388) == 1 and TJ.run_skips(str(c / "read"), 30000) == 0
    np.savez(tmp_path / "train_steps.npz", step=np.arange(30000), grad_norm=np.where(np.arange(30000) == 24388, np.nan, 1.0))
    assert TJ.run_skips(str(tmp_path), 24388) == 1   # a run's own log: absolute steps, no shift
