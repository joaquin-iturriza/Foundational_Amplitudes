"""ft_edge step 22 Part C's local gate (design revision 5): the continuation of a step-21 run (LP seed 42, trial 11730's
config.yaml from CC) as run.py composes it (Hydra --cfg job), the config checks (a), (c), (e), and the state checks
(b), (d) on the real cosine-with-warmup schedule: a resume that restarts the cycle or re-applies a start is refused.
The checks on the real checkpoint and pools (the val median against the original's at 23320) run in the job, before
any training step (cont_run.gate)."""
import os, shutil, subprocess, sys

import pytest
import torch
import yaml
from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis", "ft_edge"))
import cont_run as CR  # noqa: E402
from misc import cosine_warmup_scheduler  # noqa: E402

FIX = os.path.join(ROOT, "tests", "fixtures", "ftedge_s21_trial_11730_config.yaml")
NEW = "/sps/x/runs/ftedge_s22_cont_LP_ee_ttbar_nlo/trial_12120"


def _new(tmp_path):
    d = tmp_path / "runs" / "ftedge_s22_cont_LP_ee_ttbar_nlo" / "trial_12120"
    d.mkdir(parents=True)
    shutil.copyfile(FIX, d / "config.yaml")
    return str(d)


def test_hydra_cfg_job(tmp_path):
    new = _new(tmp_path)
    cmd = [sys.executable, os.path.join(ROOT, "run.py"), "--config-path", new, "--config-name", "config",
           "hydra.output_subdir=null", "hydra.run.dir=.", "hydra/job_logging=none", "hydra/hydra_logging=none",
           *("++" + o for o in CR.overrides(new, "/tmp/steps")), "--cfg", "job"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    c = yaml.safe_load(r.stdout)
    t, ft = c["training"], c["fine_tune"]
    assert c["warm_start_idx"] == 0 and c["run_dir"] == new and c["seed"] == 42
    assert t["iterations"] == 10680 and t["increment_steps"] == 34000 and t["is_dyhpo_run"] is False
    assert t["resume_seed_best"] is True and t["result_path"] == new + "/result.json"
    assert sorted(23320 + k for k in t["save_model_at_steps"]) == CR.GRID and CR.GRID[-1] == 34000
    assert {24388, 24389, 28660, 28661, 33000, 33001} <= set(CR.GRID) and len(CR.GRID) == 14
    assert ft["pretrained_path"] is None and ft["linear_probe"] is False
    assert t["lr"] == 0.007817 and ft["lr_scale"] == 0.233911 and t["cosanneal_warmup_frac"] == 0.1   # the run's own HPs
    assert c["data"]["train_draw"] == "seed" and c["data"]["train_subsample"] == 3162


def test_gate_cfg(tmp_path):
    new = _new(tmp_path)
    orig = OmegaConf.load(FIX)
    assert CR.gate_cfg(orig, CR.resumed_cfg(new, "/tmp/steps")) == []
    bad = CR.resumed_cfg(new, "/tmp/steps"); bad.training.iterations = 34000; bad.seed = 43
    msgs = CR.gate_cfg(orig, bad)
    assert any(m.startswith("(c) end") for m in msgs) and any(m.startswith("(a) seed") for m in msgs)
    bad = CR.resumed_cfg(new, "/tmp/steps"); bad.run_dir = orig.run_dir
    assert any(m.startswith("(e)") for m in CR.gate_cfg(orig, bad))


class Exp:
    """model, optimizer and the run's schedule (cosanneal_warmup_frac 0.1 of T_max), built as a fresh setup builds them"""
    def __init__(self, t_max, lr=1.83e-3):
        torch.manual_seed(1)
        self.model = torch.nn.Linear(4, 2)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)
        self.scheduler = cosine_warmup_scheduler(self.optimizer, int(0.1 * t_max), T_max=t_max, eta_min=1e-8)


def _ckpt():
    e = Exp(34000)
    torch.manual_seed(2)
    with torch.no_grad():
        e.model.weight.add_(torch.randn_like(e.model.weight))
    for _ in range(CR.START):
        e.scheduler.step()   # the schedule to step 23320 (the weights' moves do not enter the checks)
    return {"model": {k: v.clone() for k, v in e.model.state_dict().items()}, "optimizer": e.optimizer.state_dict(),
            "scheduler": e.scheduler.state_dict()}


def _resume(ck, t_max):
    e = Exp(t_max)
    e.model.load_state_dict(ck["model"]); e.optimizer.load_state_dict(ck["optimizer"]); e.scheduler.load_state_dict(ck["scheduler"])
    return e


@pytest.mark.filterwarnings("ignore")
def test_gate_state():
    ck = _ckpt()
    assert CR.gate_state(_resume(ck, 34000), ck) == []
    # the cycle restarted at the segment's own length (a DyHPO resume's T_max = iterations): refused
    assert any("restarted" in m for m in CR.gate_state(_resume(ck, 10680), ck))
    # a start applied again after the warm start (a parent load, a probe refit): refused
    e = _resume(ck, 34000)
    with torch.no_grad():
        e.model.bias.add_(1.0)
    assert any(m.startswith("(b)") for m in CR.gate_state(e, ck))
    # a fresh scheduler at step 0 (the load skipped): refused
    e = Exp(34000); e.model.load_state_dict(ck["model"]); e.optimizer.load_state_dict(ck["optimizer"])
    assert any("last_epoch" in m for m in CR.gate_state(e, ck))


@pytest.mark.filterwarnings("ignore")
def test_base_experiment_resume_restores_lr(tmp_path):
    """the real resume order (base_experiment: optimizer loaded in _init_optimizer, then _init_scheduler builds the
    schedule, which sets lr to its step 0, and loads its state): the groups' lr must be the stored one at the start"""
    from base_experiment import BaseExperiment
    ck = _ckpt()
    os.makedirs(tmp_path / "models")
    torch.save(ck, tmp_path / "models" / "model_run0.pt")
    e = Exp(34000)
    e.model.load_state_dict(ck["model"]); e.optimizer.load_state_dict(ck["optimizer"])
    e.warm_start = True
    e.cfg = OmegaConf.create({"run_dir": str(tmp_path), "warm_start_idx": 0, "training": {
        "scheduler": "CosineAnnealingLR", "is_dyhpo_run": False, "increment_steps": 34000, "iterations": 10680,
        "cosanneal_warmup_frac": 0.1, "scheduler_scale": 1, "cosanneal_eta_min": 1e-8}})
    BaseExperiment._init_scheduler(e)
    assert CR.gate_state(e, ck) == []


def test_resumed_finetune_keeps_offshell_scale(tmp_path):
    """the 2026-12-22 gate failure (LP 12120: val median 0.170 against the original's 0.00247 at 23320): the resumed
    fine-tune (fine_tune.pretrained_path null, warm start) refitted the off-shellness columns on its own pools instead
    of reading the scale it trained with, columns 0, 1 the parent's (trial 11730's data_stats.json, below)"""
    import numpy as np
    from experiment import AmplitudeExperiment
    rec = [[1.2694594902396998, -0.646925083827699, 0.0], [9.773382883560421, 5.131674177870821, 1.0]]
    own = (np.array([0.9, -0.2, 0.0]), np.array([3.0, 2.0, 1.0]))   # a refit on the probe's pools: another scale
    e = type("E", (), {})()
    e.cfg, e.warm_start = CR.resumed_cfg(_new(tmp_path), "/tmp/steps"), True
    assert e.cfg.data.offshell_per_event and e.cfg.fine_tune.offshell_stats == "parent"
    e._frozen_offshell = rec
    mu, sd = AmplitudeExperiment._resolve_offshell_stats(e, lambda: own, 3)
    assert mu.tolist() == rec[0] and sd.tolist() == rec[1] and e._offshell_stats == rec
    e._frozen_offshell = None   # a run whose record predates the key: the refit, as before
    mu, _ = AmplitudeExperiment._resolve_offshell_stats(e, lambda: own, 3)
    assert mu.tolist() == own[0].tolist()


def test_resumed_finetune_keeps_its_weights(tmp_path, monkeypatch):
    """a warm start that keeps fine_tune.pretrained_path (a DyHPO rung resume, sweep/run_trial.py) continues its own
    checkpoint: the parent's weights are not loaded over it and the linear probe is not refitted (repo review
    880a95909); a cold start still loads and fits both"""
    import base_experiment, fine_tune
    from experiment import AmplitudeExperiment
    calls = []
    monkeypatch.setattr(base_experiment.BaseExperiment, "init_model", lambda self: None)
    monkeypatch.setattr(AmplitudeExperiment, "_load_pretrained_weights", lambda self, p, **k: calls.append("load"))
    monkeypatch.setattr(fine_tune, "linear_probe_head", lambda exp: calls.append("probe"))
    cfg = OmegaConf.load(FIX)
    assert cfg.fine_tune.pretrained_path and cfg.fine_tune.linear_probe and not cfg.fine_tune.freeze_blocks
    for warm, want in ((True, []), (False, ["load", "probe"])):
        e = object.__new__(AmplitudeExperiment)
        e.cfg, e.warm_start = cfg, warm
        calls.clear()
        AmplitudeExperiment.init_model(e); AmplitudeExperiment._init_ewc(e)
        assert calls == want, (warm, calls)


@pytest.mark.filterwarnings("ignore")
def test_step24_options(tmp_path):
    """step 24: the lr multiplier written into the checkpoint reaches every later step of the schedule and passes the gate;
    the head's factor and float64 reach the config; a plain continuation is unchanged"""
    import copy, json
    new = _new(tmp_path)
    plain = CR.overrides(new, "/tmp/steps")
    assert not any("head_lr_scale" in o or "training.dtype" in o for o in plain)
    ck = _ckpt(); up = CR.scale_lr(copy.deepcopy(ck), 7.02)
    a, b = _resume(ck, 34000), _resume(up, 34000)
    for e, c in ((a, ck), (b, up)):   # _init_scheduler's restore of the stored lr
        for g, lr in zip(e.optimizer.param_groups, c["scheduler"]["_last_lr"]):
            g["lr"] = lr
    assert CR.gate_state(b, up) == [] and CR.gate_decay(b, ck, 7.02) == []
    assert CR.gate_decay(a, ck, 7.02) and CR.gate_decay(a, ck, 1.0) == []   # the multiplier lost on the way: refused
    b.optimizer.param_groups[0]["weight_decay"] *= 7.02
    assert CR.gate_decay(b, ck, 7.02)   # the decay scaled up with the lr: refused
    for _ in range(3):
        assert abs(b.optimizer.param_groups[0]["lr"] / a.optimizer.param_groups[0]["lr"] - 7.02) < 1e-3
        a.scheduler.step(); b.scheduler.step()
    json.dump({"lr_mult": 1.0, "head_scale": 1 / 37.5, "dtype": "float64"}, open(os.path.join(new, "cont_opts.json"), "w"))
    cfg = CR.resumed_cfg(new, "/tmp/steps")
    assert cfg.fine_tune.head_lr_scale == 1 / 37.5 and cfg.training.dtype == "float64"
    e = _resume(ck, 34000); e.model.double()
    assert CR.gate_state(e, ck) == []


def test_step27_start(tmp_path):
    """step 27: from the kept step-3540 checkpoint, the run still ends at 34000 on the original's schedule and passes the config gate"""
    new = _new(tmp_path)
    try:
        CR.set_start(3540)
        cfg = CR.resumed_cfg(new, "/tmp/steps")
        assert cfg.training.iterations == 30460 and cfg.training.increment_steps == 34000
        want = sorted(3540 + int(k) for k in cfg.training.save_model_at_steps)
        assert want == CR.GRID and {5164, 23320, 24388, 24389, 33001, 34000} <= set(want) and min(want) > 3540
        assert CR.gate_cfg(OmegaConf.load(FIX), cfg) == []
    finally:
        CR.set_start(23320)
    assert len(CR.GRID) == 14
