import warnings
warnings.filterwarnings("ignore", message=".*NumPy 1.x.*")
warnings.filterwarnings("ignore", message=".*_ARRAY_API.*")

import os

import hydra
import torch
from omegaconf import OmegaConf, open_dict
from experiment import AmplitudeExperiment
from base_experiment import clear_start_only, _readout
from preprocessing import unresolved_amp_trafos


def sigma_stage_cfg(cfg):
    """The config of the sigma-only stage that ends a HETEROSC run (training.heterosc_sigma_stage_steps, D70): the
    run's own config, warm-started from its best checkpoint, with the trunk and mu frozen (heterosc_sigma_only) and the
    D69 sweep's best settings. None when the run is not a HETEROSC run or the stage is off. A heterosc_mu_only run
    (plain MSE on mu, sigma without gradient) gets the stage too: MSE training, then the sigma fit (D831)."""
    t = cfg.training
    steps = int(t.get("heterosc_sigma_stage_steps", 250))     # 250 also for a config written before the key (D70)
    if (str(t.get("loss")) != "HETEROSC" or steps <= 0 or t.get("heterosc_sigma_only", False)
            or not cfg.get("run_dir")):
        return None
    s = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    with open_dict(s):
        s.run_dir = os.path.join(cfg.run_dir, "sigma_stage")
        s.run_name = None
        s.warm_start_idx = None
        # the run resolved data.amp_trafos in place (its representative, 'signedlog:<s>' once a training pool is
        # signed); the stage's config.yaml keeps the unresolved base, so a probe read from this dir resolves its own
        # transform as a fresh run does (tools/zero_shot_parent.py). The stage itself reads the frozen per-pool ones.
        s.data.amp_trafos = unresolved_amp_trafos(s.data.amp_trafos)
        s.ema = False
        s.training.save_model_at_steps = []   # its steps 1..250 would replace the main run's snapshots of those steps
        s.find_BS = False   # the noise reads describe the main training, not the sigma-only stage (critical_batch D560)
        # this segment's best: a run resumed past its time limit is run_idx 1 (training.resume_seed_best makes its
        # best the best over both segments); a fresh run is run_idx 0
        s.fine_tune.pretrained_path = os.path.join(cfg.run_dir, "models", f"model_run{int(cfg.get('run_idx') or 0)}_best.pt")
        s.fine_tune.lr_scale = 1.0
        s.fine_tune.layer_decay = 1.0
        s.fine_tune.freeze_blocks = []
        s.fine_tune.reset_output_head = False
        # the stage loads this run's own model, already at its width: a width-growth run's grow_width would try to
        # grow it again (plan warm_start step 4: FA-ccin2p3-1b390f47, ea48ea8c failed here, 16 -> 16 heads)
        s.fine_tune.grow_width = False
        s.fine_tune.moment_fill_steps = 0   # the stage starts from this run's model; no moment fill (D303)
        if "lora" in s.fine_tune:
            s.fine_tune.lora.enabled = False   # the loaded model has its adapters merged; new ones would freeze sigma and move mu
        s.training.weight_decay = 0.0       # decoupled decay would shrink the grad-zeroed mu rows
        clear_start_only(s.fine_tune)      # nor a second shrink, live start or optimizer-state load (step 14)
        if "muon_warmup_steps" in s.fine_tune:
            s.fine_tune.muon_warmup_steps = 0   # the stage is its own optimizer on sigma; no Muon warmup (D303)
        if "adamw_warmup_steps" in s.fine_tune:
            s.fine_tune.adamw_warmup_steps = 0  # nor an AdamW one: the sigma stage trains its readout at full lr
        if "context_dropout" in s.model:
            s.model.context_dropout = 0.0          # mu frozen: every event keeps its trained c_p (D105)
        s.training.heterosc_sigma_only = True
        s.training.heterosc_mu_only = False         # the stage fits sigma on the NLL, whatever the main run trained
        s.training.heterosc_select = "nll"          # mu is frozen here, so only the NLL can tell the steps apart
        s.training.lr = float(t.get("heterosc_sigma_stage_lr", 0.01) or 0.01)
        s.training.iterations = steps
        s.training.increment_steps = steps
        s.training.cosanneal_warmup_frac = 0.0
        if s.training.scheduler == "WSD":
            s.training.scheduler = "CosineAnnealingLR"  # the stage keeps the cosine a WSD main run would replace
        s.training.regularization_lambda = 0.0
        s.training.result_path = None
        # 25 validations by default (every 10 steps of 250, as in the D69 sweep); fewer for short runs
        s.training.validate_frac = 1.0 / int(t.get("heterosc_sigma_stage_validations", 25) or 25)
        # the stage's evaluation writes the calibrated model's per-event predictions and sigma (preds_<split>.npz in
        # sigma_stage/), so a het trial needs no separate evaluation job for its Delta plots and pulls
        s.evaluation.save_predictions = True
        # plots: only what sigma changes (mu is frozen, so its histograms and pages are the main run's)
        s.plotting.sigma_only = True
    return s


def new_run_draws_by_seed(cfg):
    """D907 ('from now on seeds define the shuffle too') for every new run, whatever builds it: a config without
    data.train_draw is a pre-D907 run's config.yaml (the default config carries the key), and a new run on it
    (warm_start_idx null) draws its training rows by its seed. A resume (warm_start_idx set) keeps its rows; a rebuild
    of an old run that must keep them sets data.train_draw=prefix (scripts/job_rerun_trial.sh)."""
    if cfg.get("warm_start_idx") is None and "data" in cfg and "train_draw" not in cfg.data:
        with open_dict(cfg):
            cfg.data.train_draw = "seed"
        print("[run] config without data.train_draw (pre-D907): this new run draws its training rows by its seed",
              flush=True)


@hydra.main(config_path="config", config_name="amplitudes", version_base=None)
def main(cfg):
    new_run_draws_by_seed(cfg)
    if cfg.exp_type == "amplitudes":
        exp = AmplitudeExperiment(cfg)
    else:
        raise ValueError(f"exp_type {cfg.exp_type} not implemented")

    match cfg.training.dtype:
        case 'float16':
            torch.set_default_dtype(torch.float16)
        case 'float64':
            torch.set_default_dtype(torch.float64)
        case 'float32':
            torch.set_default_dtype(torch.float32)
        case _:
            raise ValueError(f"dtype {cfg.dtype} not implemented")

    exp()
    stage = sigma_stage_cfg(exp.cfg)
    if stage is not None:
        # the stage trains on the data just used: reuse it in this process instead of reading every pool again
        # (on the catalog the reload was most of the stage's 44 min); the trained model is freed first
        exp.model = exp.optimizer = exp.scheduler = exp.ema = None
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        nxt = AmplitudeExperiment(stage)
        nxt._reuse_data_from = exp
        nxt()
        check_and_promote_stage(exp.cfg.run_dir, stage, nxt.model)


def check_and_promote_stage(run_dir, stage, model):
    """The one way a finished sigma stage becomes the run's final model: the check (refuses, raising), then the promotion.
    Called by run.py after its own stage and by tools/sigma_stage.py, so no stage reaches models/ unchecked."""
    lin = _readout(model)
    free = {n: int(stage.model.net.out_channels) for n, p in model.named_parameters()
            if p is lin.weight or p is lin.bias}
    check_stage_kept_mean(stage.fine_tune.pretrained_path, stage.run_dir, free, [n for n, _ in model.named_parameters()])
    promote_final_model(run_dir, stage.run_dir)


def check_stage_kept_mean(pre_path, stage_dir, free, param_names):
    """The sigma stage trains only the last k rows of the readout (free: {readout tensor name: k}); every other tensor
    of each model it saved must equal the run's model it loaded (pre_path, as the stage read it). Raises before
    promote_final_model otherwise, so models/ keeps the training's model, after moving <stage_dir> to <stage_dir>_refused
so no reader takes its predictions or plots (sigma_stage/preds_*.npz) for the run's final model. Catches any start-time change the stage
    inherits, not only the one seen: ft_edge step 16's LP runs, whose stage re-ran fine_tune.linear_probe and replaced
    the trained mu row (FA-ccin2p3-6ed409e2), were promoted unnoticed."""
    import glob
    from base_experiment import _torch_load, _ckpt_scored_state, _merge_lora_state
    pre, _ = _ckpt_scored_state(_torch_load(pre_path, map_location="cpu", weights_only=False), param_names)
    merged = any(k.endswith(".lora_A") for k in pre)
    pre = _merge_lora_state(pre, pre_path)   # a LoRA run's stage loads its adapters folded in
    rtol, atol = (1e-4, 1e-6) if merged else (0.0, 0.0)   # the fold is float arithmetic, maybe on a GPU in TF32
    bad = []
    same = lambda a, b: (torch.equal(a, b) if not torch.is_floating_point(a) or a.shape != b.shape
                         else torch.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))   # an unfilled nan buffer is no change
    for f in sorted(glob.glob(os.path.join(stage_dir, "models", "model_run*.pt*"))):
        post = _torch_load(f, map_location="cpu", weights_only=False)["model"]
        for name in sorted(set(pre) | set(post)):
            a, b = pre.get(name), post.get(name)
            if a is None or b is None:
                bad.append(f"{os.path.basename(f)}:{name} only in one")
            elif torch.is_tensor(a) and name in free and a.dim() > 0 and a.shape[0] > free[name]:
                if not same(a[:-free[name]], b[:-free[name]]):
                    bad.append(f"{os.path.basename(f)}:{name} rows [:-{free[name]}]")
            elif torch.is_tensor(a) and name not in free and not same(a, b):
                bad.append(f"{os.path.basename(f)}:{name}")
    if bad:
        sd = stage_dir.rstrip("/")
        base, n = os.path.join(os.path.dirname(sd), "." + os.path.basename(sd) + "_refused"), 0
        while os.path.exists(base + (f"{n}" if n else "")):   # a refused rerun keeps the earlier refusal beside it
            n += 1
        os.rename(stage_dir, base + (f"{n}" if n else ""))
        raise RuntimeError(f"sigma stage changed more than the sigma rows (not promoted; models/ keeps the "
                           f"training's model): {bad[:10]}")


def promote_final_model(run_dir, stage_dir):
    """The sigma fit is the last part of a HETEROSC run's training (D70), so the run's models/ holds the model it
    ends with (the user, 2026-10-23: "There is no point in keeping the model pre sigma fit"): the stage's checkpoints
    replace the pre-fit ones in <run_dir>/models, and <stage_dir>/models becomes a link to it, so a reader of either
    path gets the run's final model. The stage's plots, predictions and log stay in <stage_dir>."""
    import shutil
    src, dst = os.path.join(stage_dir, "models"), os.path.join(run_dir, "models")
    if os.path.islink(src) or not os.path.isdir(src) or not os.listdir(src):
        return
    os.makedirs(dst, exist_ok=True)
    new = os.listdir(src)
    for f in new:   # the new files first: a kill at any point leaves a loadable best model in models/
        shutil.move(os.path.join(src, f), os.path.join(dst, f))
    for f in os.listdir(dst):   # then the old ones the stage did not overwrite
        if f.startswith("model_run") and "_step" not in f and f not in new:   # save_model_at_steps snapshots are kept
            os.remove(os.path.join(dst, f))
    os.rmdir(src)
    os.symlink(os.path.relpath(dst, stage_dir), src)
    print(f"[run] final model (after the sigma fit) in {dst}; {src} links to it", flush=True)


if __name__ == "__main__":
    main()