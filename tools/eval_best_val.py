"""Score a run's best checkpoint on its own validation split, as training did: val_loss_no_reg (the validation
aggregate without the regularizer) and each process's standardized loss. For runs that diverged before writing a
result: their best checkpoint is still their value (CLAUDE.md, reported values), and their logs print the
regularized loss to four decimals, which the L2 term swamps at large lambda. The run is rebuilt with EMA off and the
weights validation used (rebuild_run.load_best_weights: the EMA weights where EMA was on; in a checkpoint older than
D63 the "model" entry alone is the live weights at the best step).
The rebuilt statistics are asserted against the run's data_stats.json. Prints one EVAL_BEST JSON line per run.
Needs a GPU.
    python tools/eval_best_val.py <run_dir> [<run_dir> ...]
EVAL_LIVE=1 scores the checkpoint's "model" entry alone, as this tool did before D63's EMA readers (2026-10-15): in an
older checkpoint with EMA on that is the live weights, not the EMA weights validation used.
EVAL_FULL=1 reads the whole validation pools (data.eval_subsample=null) instead of the run's cap; proc_val_mse is each
process's mu-MSE of the standardised target (HETEROSC runs).
EVAL_FROZEN=1 builds on the run's own data_stats.json (as a fine-tune reads its parent's, rebuild_run's route) instead of
refitting them on this site's train pools: for a run read on a site whose train pools are not the ones it trained on
(each site generates its own; the finale parent trained on lxplus, read on CC). The val pools must still be the run's.
EVAL_MED=1 also writes the per-event validation predictions (experiment.evaluate, evaluation.save_predictions) and
prints one EVAL_MED JSON line: per process med|log(|M|^2_pred/|M|^2_true)| over its validation events (med_log_ratio).
"""
import json, os, sys, tempfile
import atexit, shutil

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import siteconf  # noqa: E402
from rebuild_run import _build, load_best_weights  # noqa: E402

def med_log_ratio(z):
    """{process: median over its events of |log|pred| - log|true||} from a preds_<split>.npz's raw_pred/raw_truth (|M|^2)."""
    r = np.abs(np.log(np.abs(z["raw_pred"].ravel())) - np.log(np.abs(z["raw_truth"].ravel())))
    pid = z["process_id"].ravel()
    return {str(n): float(np.median(r[pid == i])) for i, n in enumerate(z["names"]) if (pid == i).any()}


for run_dir in (sys.argv[1:] if __name__ == "__main__" else []):
    cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    with open_dict(cfg):
        cfg.train = False; cfg.evaluate = False; cfg.plot = False; cfg.save = False
        cfg.use_mlflow = False; cfg.count_flops = False; cfg.ema = False
        cfg.warm_start_idx = None
        cfg.training.validate_frac = 0; cfg.training.validate_every_n_steps = 1   # _validate records every call
        if cfg.get("fine_tune") is not None:
            cfg.fine_tune.pretrained_path = None
        if os.environ.get("EVAL_FROZEN") == "1":
            # stats from <pretrained_path>/../../data_stats.json = the run's own; the weights are replaced below
            own = os.path.join(run_dir, "models", "model_run0_best.pt")
            cfg.fine_tune.pretrained_path = own if os.path.exists(own) else own + ".gz"
            cfg.fine_tune.target_stats = "parent"; cfg.fine_tune.offshell_stats = "parent"
            # the stats are the run's own, so this site's train pools are only loaded, never read for a number
            cfg.data.allow_mixed_generation = True
        if os.environ.get("EVAL_FULL") == "1":
            cfg.data.eval_subsample = None   # the whole val pools, whatever cap the run trained with
        cfg.run_dir = tempfile.mkdtemp(prefix="evalbest_", dir=os.environ["SCRATCH"])
        atexit.register(shutil.rmtree, cfg.run_dir, True)  # a scratch run dir: nothing reads it after the process
        # a run copied from another site keeps that site's absolute paths (its recipe): re-root them here
        if cfg.data.get("processes_file"):
            cfg.data.processes_file = siteconf._expand_str(str(cfg.data.processes_file))
    saved = json.load(open(os.path.join(run_dir, "data_stats.json")))
    if cfg.data.get("offshell_per_event", False) and saved.get("offshell_stats") is not None:
        with open_dict(cfg):
            cfg.data.offshell_stats = saved["offshell_stats"]
    exp = _build(cfg, None, None, None)
    for k in ("prepd_mean", "prepd_std"):
        got = [float(x) for x in getattr(exp, k)]
        assert np.allclose(got, saved[k], rtol=1e-6), f"{run_dir}: rebuilt {k} {got} != {saved[k]}"
    if os.environ.get("EVAL_LIVE") == "1":
        from rebuild_run import _load_best_ckpt
        exp.model.load_state_dict(_load_best_ckpt(run_dir)["model"]); ema_applied = False
    else:
        ema_applied = load_best_weights(exp.model, run_dir)
    exp.model.to(exp.device, dtype=exp.dtype).eval()
    exp.ema, exp.train_sampler = None, None
    exp.val_loss, exp.val_loss_no_reg, exp.val_mse = [], [], []
    exp.proc_val_losses, exp.proc_val_losses_no_reg = {}, {}
    exp._init_regularization()
    with torch.no_grad():
        exp._validate(0)
    print("EVAL_BEST " + json.dumps({
        "run_dir": run_dir, "val_loss": exp.val_loss_no_reg[-1], "ema_applied": ema_applied,
        "live_only": os.environ.get("EVAL_LIVE") == "1",
        "proc_val_losses_no_reg": {n: v[-1] for n, v in exp.proc_val_losses_no_reg.items()},
        "proc_val_mse": getattr(exp, "proc_val_mse", {}),
        "prepd_std": saved["prepd_std"]}), flush=True)
    if os.environ.get("EVAL_MED") == "1":
        with open_dict(exp.cfg):
            exp.cfg.evaluation.save_predictions = True
        exp.evaluate()
        z = np.load(os.path.join(cfg.run_dir, "preds_val.npz"))
        med = med_log_ratio(z)
        print("EVAL_MED " + json.dumps({"run_dir": run_dir, "truth_kind": str(z["truth_kind"]), "dtype": str(z["raw_pred"].dtype),
                                        "n_nonfinite": sum(not np.isfinite(v) for v in med.values()),
                                        "med_log_ratio": med}), flush=True)
