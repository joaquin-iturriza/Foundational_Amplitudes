"""Plan ft_edge step 2: the per-checkpoint read of one run (GPU: xformers), run in the run's own job after training.

For the run in <run_dir> (its config.yaml, models/model_run<i>_step<k>.pt[.gz] from training.save_model_at_steps and
models/model_run<i>_best.pt[.gz]) the experiment is rebuilt as the run built it (init_data, init_model: the parent and
head map, shrink_perturb, or the muP init), which gives the step-0 model theta_0. Then for step 0 and every checkpoint:
  val, train   median |r|, r = ln(pred/true) = (mu - y) * prepd_std (the standardised ln target), on the first N_VAL
               validation events and the D training events; mean r^2 beside it; val per region (step 1's four)
  weights      per group (embedding and frames, each block, the head) ||w_k - w_0|| / ||w_0|| and the step from the
               previous checkpoint ||w_k - w_prev|| / ||w_prev||, on the live weights ('model_live'; 'model' is the
               EMA when ema is on, D63, and is what every error reads)
  cka          linear CKA of each block's per-event mean-pooled output against the parent's (runs with a parent;
               else against the run's own step 0) on the first N_CKA val events
  refit        val median |r| of a ridge head refit on the frozen trunk (linear_readout.ridge_loo on the D events);
               refit_blocks: the same on each block's per-event mean-pooled output (b0..b7, the CKA's features)
  swap         val median |r| of the head of the first step checkpoint k1 on the body at k (head_k1_body_k) and of
               the head at k on the body at k1 (head_k_body_k1): whether the head or the body moved off the start
  optimizer    global norms of each optimizer state tensor kind (Muon momentum_buffer, AdamW exp_avg, exp_avg_sq)
  lr           the scheduled learning rate of each param group at that step (the checkpoint's scheduler state)
and once: val median |r| along theta(a) = (1 - a) theta_0 + a theta_best, N_ALPHA alphas.
    python analysis/ft_edge/trajectory.py <run_dir> [--ckpt-dir D] [--source TRIAL_DIR]   # -> <run_dir>/trajectory.json
    python analysis/ft_edge/trajectory.py <old run_dir> --best-only --out <json>          # step 0 and best, no steps
--ckpt-dir: where the step checkpoints are (training.save_model_at_steps_dir, the job's transient scratch; default
<run_dir>/models); the last is copied gzipped into <run_dir>/models, the rest stay transient inputs.
--source: the trial whose config.yaml the run repeats; every key that differs is listed in the json (config_diff).
--best-only: the measures of step 0 and of the best checkpoint of a finished run (the CKA range check of the design).
--outputs-only (ft_edge step 22 Part A; job_outputs.sh, a GPU job since a CC CPU job ran out of memory): only the network's mean output mu on the first N_VAL val
events at step 0 and every kept checkpoint (<run_dir>/models), in target units (x prepd_std): its spread, the change
from the previous checkpoint, the head's mean row norm, and the val median beside the run's stored GPU trajectory.json
value (the cpu_gpu_rel* fields: a check against the stored read, GPU against GPU when run on a GPU; rec['device'] says which); mu of every read saved to <out>.npz.
    python analysis/ft_edge/trajectory.py <run_dir> --outputs-only --out <json>
--probe (step 22 Part A's outcome, job_probe.sh, a GPU job): from each kept checkpoint in --steps, the model, optimizer and
scheduler restored, --probe-n optimizer steps of the run's own _step on its training batches; per step the val mean
output's rms change in target units, and over all n the change against the residual at the start and its cosine.
    python analysis/ft_edge/trajectory.py <run_dir> --probe --steps K1 K2 ... --out <json> [--ckpt-dir D]
--val-check (step 22 revision 10 F1, job_valcheck.sh, a GPU job): the best checkpoint's val mu-MSE on the run's full val
loader by its own _validate, against its result json's val_mse_curve at best_step, within F1b's float32 tolerance.
    python analysis/ft_edge/trajectory.py <run_dir> --val-check --out <json>
"""
import argparse, glob, json, os, re, shutil, sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

N_VAL = 5000    # source: the design (step 1's split size; median standard error ~1-2%, below the seed spread)
N_CKA = 2000    # source: the design (linear_readout's size)
N_ALPHA = 21    # source: the design, resolution of the line only
TOP, SING, LOW = 0.1, 0.1, 0.5   # step 1's regions (readout.py, D598/D613/D614)


def flat(d, pre=""):
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def config_diff(run_dir, source):
    """{key: [source value, run value]} for every key of the two config.yaml files that differs"""
    import yaml
    a, b = (flat(yaml.safe_load(open(os.path.join(d, "config.yaml")))) for d in (source, run_dir))
    return {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}


def build(run_dir, work, dtype=None, whole_pool=False, val_as_given=False):
    """dtype: float32 or float64 in place of the run's own (rounding_read.py). whole_pool: every event of the training pool in the
    train loaders, for reads of loaded weights only (s26_start.py): S's own mu, sigma are then the pool's, no head is fitted, and the
    inputs stay on the run's own scales (its data_stats.json). val_as_given: the validation momenta without the run's random frames, so
    the features of two runs are read on the same inputs"""
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    OmegaConf.set_struct(cfg, False)
    if dtype:
        cfg.training.dtype = dtype
    if whole_pool:
        cfg.data.train_subsample = 50000   # the pool's size (s26_edge.N_POOL)
        own = json.load(open(os.path.join(run_dir, "data_stats.json")))
        cfg.data.offshell_stats = own["offshell_stats"]   # else refitted over the 50000 events, as a run without a parent refits the rest
        if (cfg.get("fine_tune", None) or {}).get("pretrained_path") is None:
            cfg.data.input_stats_from, cfg.data.input_stats_parts = run_dir, ["tokenizer", "momenta", "mass"]
        if cfg.get("fine_tune", None) is not None:
            cfg.fine_tune.linear_probe = False
    if val_as_given:
        cfg.data.unaugmented_roles = ["val"]
    D = int(cfg.data.train_subsample)
    cfg.run_dir = work    # the rebuild writes nothing into the run itself; removed at the end
    cfg.warm_start_idx = None
    cfg.use_mlflow = False
    cfg.plot = False
    cfg.ema = False
    cfg.evaluation.train_subsample = D
    torch.set_default_dtype(torch.float64 if str(cfg.training.get("dtype", "float32")) == "float64" else torch.float32)
    from experiment import AmplitudeExperiment
    exp = AmplitudeExperiment(cfg)
    exp._init()
    exp.init_physics()
    exp.init_geometric_algebra()
    exp.init_data()
    if whole_pool:
        new = [exp.mom_div, exp.mom_mean[0], exp.mom_std[0], *np.ravel(exp._dimless_mass_stats), *np.ravel(exp._offshell_stats)]
        old = [own["mom_div"], own["mom_mean"], own["mom_std"], *np.ravel(own["dimless_mass_stats"]), *np.ravel(own["offshell_stats"])]
        assert np.array_equal(np.array(new, float), np.array(old, float)), f"the rebuilt input scales {new} are not the run's {old}"
    exp._init_dataloader()
    exp.init_model()
    exp.model.to(exp.device, dtype=exp.dtype).eval()
    return exp, cfg, D


def blocks_of(model):
    bl = [(n, m) for n, m in model.named_modules() if re.search(r"(^|\.)blocks\.\d+$", n)]
    assert bl, "no transformer blocks found (named ...blocks.<i>)"
    return bl


def group_of(name):
    m = re.search(r"blocks\.(\d+)\.", name)
    if m:
        return f"block{int(m.group(1))}"
    return "head" if "linear_out" in name else "embedding_frames"


def swap(head_state, body_state):
    """a state dict with the head's tensors (group_of 'head') from head_state and every other from body_state"""
    return {k: (head_state if group_of(k) == "head" else body_state)[k] for k in body_state}


def ymin_of(particles, ptr):
    """y_min = min over leg pairs of |s_ij| / s_hat (legs 0, 1 incoming, as reread.features), per event"""
    p = particles.double().cpu().numpy()
    ptr = ptr.cpu().numpy()
    mink = lambda a: a[..., 0] ** 2 - (a[..., 1:] ** 2).sum(-1)
    out = np.full(len(ptr) - 1, np.nan)
    for e in range(len(ptr) - 1):
        q = p[ptr[e]:ptr[e + 1], :4]
        s = mink(q[0] + q[1])
        if s <= 0:
            continue
        n = len(q)
        out[e] = min(abs(mink(q[i] + (1 if (i < 2) == (j < 2) else -1) * q[j])) / s
                     for i in range(n) for j in range(i + 1, n) if not (i == 0 and j == 1))
    return out


def forward(exp, loader, n_max, want_feats):
    """mu, y (standardised), y_min, and per-event pooled block outputs and head input, for the first n_max events"""
    # the head: the net's own linear_out (L-GATr slim's attention layers carry linear_out modules of their own)
    lins = [m for n, m in exp.model.named_modules() if n.split(".")[-1] == "linear_out" and not re.search(r"(^|\.)blocks\.\d+\.", n)]
    assert len(lins) == 1, f"expected one linear_out, found {len(lins)}"
    bl = blocks_of(exp.model)
    store, hooks = {}, []
    # L-GATr slim passes (vectors (..., N, 4, C_v), scalars (..., N, C_s)) between blocks and into the head: both,
    # flattened per particle below, are its features (LLoCa: the one tensor, as before)
    slim = "Slim" in type(getattr(exp.model, "net", exp.model)).__name__
    both = lambda t: tuple(x.detach() for x in t[:2])
    if want_feats:
        hooks.append(lins[0].register_forward_hook(lambda m, i, o: store.__setitem__("head", both(i) if slim else i[0].detach())))
        for k, (_, b) in enumerate(bl):
            hooks.append(b.register_forward_hook(
                lambda m, i, o, k=k: store.__setitem__(f"b{k}", both(o) if slim else (o[0] if isinstance(o, tuple) else o).detach())))
    Z, Y, YM, F = [], [], [], {}
    n = 0
    with torch.no_grad():
        for particles, y, tokens, order_labels, ptr, process_ids in loader:
            ptr = ptr.to(exp.device)
            out = exp.model(particles.to(exp.device), tokens.to(exp.device), mean=exp.mom_mean[0],
                            std=exp.mom_std[0], ptr=ptr, order_labels=order_labels.to(exp.device),
                            process_ids=process_ids.to(exp.device))
            Z.append(out[:, 0].double().cpu().numpy()); Y.append(y[:, 0].double().numpy())
            YM.append(ymin_of(particles, ptr))
            if want_feats:
                seg = torch.repeat_interleave(torch.arange(len(ptr) - 1, device=exp.device), ptr[1:] - ptr[:-1])
                cnt = (ptr[1:] - ptr[:-1]).unsqueeze(1)
                for key, x in store.items():
                    if isinstance(x, tuple):   # slim's (vectors, scalars): one row per particle, both concatenated
                        npart = int(ptr[-1])
                        if any(p.numel() % npart for p in x):
                            continue
                        x = torch.cat([p.reshape(npart, -1) for p in x], 1)
                    x = x.reshape(-1, x.shape[-1])
                    if x.shape[0] != int(ptr[-1]):
                        continue     # an output not per particle (none expected): left out, never mis-pooled
                    pooled = torch.zeros(len(ptr) - 1, x.shape[1], device=exp.device, dtype=x.dtype).index_add_(0, seg, x)
                    F.setdefault(key, []).append((pooled / cnt.to(x.dtype)).double().cpu().numpy())
            n += len(ptr) - 1
            if n >= n_max:
                break
    for h in hooks:
        h.remove()
    cut = lambda a: np.concatenate(a)[:n_max]
    return cut(Z), cut(Y), cut(YM), {k: cut(v) for k, v in F.items()}


def cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return float(np.linalg.norm(Y.T @ X) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def regions(y, ym):
    """step 1's four regions on the trained target (tree: |M|^2; one loop with target_over_born: V/B)"""
    n = len(y)
    o = np.argsort(y)
    top = np.zeros(n, bool); top[o[-int(round(TOP * n)):]] = True
    low = np.zeros(n, bool); low[o[:int(round(LOW * n))]] = True
    rest = ~top & ~low
    sing = np.zeros(n, bool)
    ok = rest & np.isfinite(ym)
    if ok.mean() > 0.99 * rest.mean():    # y_min known for >99% of those events (step 1's YCOVER)
        idx = np.where(ok)[0]
        sing[idx[np.argsort(ym[idx])[:int(round(SING * n))]]] = True
    return {"top10_M2": top, "bottom50_M2": low, "singular10_ymin": sing, "rest": rest & ~sing}


def errs(r, masks=None):
    d = {"med_r": float(np.median(np.abs(r))), "mse": float(np.mean(r ** 2)), "n": int(len(r))}
    if masks is not None:
        d["regions"] = {k: float(np.median(np.abs(r[m]))) for k, m in masks.items() if m.any()}
    return d


def output_stats(z, zp, y, std, dk):
    """the mean output's measures in target units (ln V/B): z, zp mu (standardised) now and at the previous read, y the
    standardised target, std prepd_std, dk the steps between the two reads"""
    d = {"out_std": float(np.std(z) * std), "target_std": float(np.std(y) * std),
         "med_r": float(np.median(np.abs((z - y) * std)))}
    if zp is not None:
        dz = (z - zp) * std
        d.update(d_out_rms=float(np.sqrt(np.mean(dz ** 2))), d_out_med=float(np.median(np.abs(dz))),
                 d_out_rms_per_step=float(np.sqrt(np.mean(dz ** 2)) / dk) if dk else None)
        rp = (zp - y) * std    # the residual left at the previous read: the change against it (design review FIX F1)
        nr = float(np.sqrt(np.mean(rp ** 2)))
        d["d_out_over_r_prev"] = float(np.sqrt(np.mean(dz ** 2)) / nr) if nr else None
        nz = float(np.linalg.norm(dz) * np.linalg.norm(rp))
        d["cos_d_out_neg_r_prev"] = float(-(dz @ rp) / nz) if nz else None
    return d


def outputs_only(a, rd, out):
    """--outputs-only: mu on the val events at step 0 and every kept checkpoint, no features, ridge, CKA or swap"""
    work = os.path.join(os.path.dirname(os.path.abspath(out)), "zz_outs_" + os.path.basename(os.path.dirname(rd)) + "_" + os.path.basename(rd))   # sweep + trial: unique (repo review a094d6787)
    shutil.rmtree(work, ignore_errors=True)   # this read's own scratch, left by a killed attempt (FA-ccin2p3-9321fae0's OOM)
    exp, cfg, D = build(rd, work)
    std = float(np.asarray(exp.prepd_std[0]).ravel()[0])
    ck = sorted(glob.glob(os.path.join(rd, "models", "model_run*_step*.pt*")),
                key=lambda p: int(re.search(r"_step(\d+)\.pt", p).group(1)))
    assert ck, f"{rd}/models: no kept step checkpoints (job_traj.sh --keep-steps)"
    gpu = {}
    tj = os.path.join(rd, "trajectory.json")
    if os.path.exists(tj):
        gpu = {r["step"]: r["val"]["med_r"] for r in json.load(open(tj))["steps"] if "val" in r}
    reads = [(0, {k: v.detach().clone().cpu() for k, v in exp.model.state_dict().items()})]
    reads += [(int(re.search(r"_step(\d+)\.pt", p).group(1)), p) for p in ck]
    rec = {"run_dir": rd, "prepd_std": std, "n_val": N_VAL, "device": str(exp.device), "steps": []}
    Z, zp, kp = {}, None, 0
    for k, st in reads:
        state = st if isinstance(st, dict) else load(st)["model"]
        exp.model.load_state_dict(state)
        z, y, _, _ = forward(exp, exp.val_loader, N_VAL, False)
        row = {"step": k, **output_stats(z, zp, y, std, k - kp)}
        heads = [n for n in state if group_of(n) == "head" and torch.is_floating_point(state[n]) and state[n].ndim >= 1]
        assert heads and all(state[n].shape[0] == 2 for n in heads), f"head rows {[tuple(state[n].shape) for n in heads]}: expected [mu, sigma]"
        row["mu_row_norm"] = float(sum(float((state[n][0].double() ** 2).sum()) for n in heads) ** 0.5)
        if k in gpu:
            row["gpu_med_r"] = gpu[k]
            row["cpu_gpu_rel"] = abs(row["med_r"] - gpu[k]) / gpu[k]
        if a.repeat > 1:   # revision 11 F3': the same read again (the RNG free, lloca's frame noise redrawn)
            rr = [row["med_r"]] + [float(np.median(np.abs((forward(exp, exp.val_loader, N_VAL, False)[0] - y) * std)))
                                   for _ in range(a.repeat - 1)]
            row["med_r_repeats"] = rr
            if k in gpu and k:
                t3 = 4 * 2.0 ** -24 * 2.0 ** np.floor(np.log2(np.abs(z).max())) * std   # F3's float32 tolerance
                row["agree_r11"], row["miss_sd_r11"] = pred_ok(gpu[k], rr, float(t3))
        rec["steps"].append(row)
        Z[f"z_{k}"] = z
        zp, kp = z, k
        print("OUTS " + json.dumps({"run": os.path.basename(rd), **row}), flush=True)
    Z["y"] = y
    np.savez_compressed(out + ".npz", **Z)
    rel = [r["cpu_gpu_rel"] for r in rec["steps"] if "cpu_gpu_rel" in r]
    rec["cpu_gpu_rel_max"] = max(rel) if rel else None
    shutil.rmtree(work, ignore_errors=True)
    dump(rec, out)
    print("OUTPUTS_DONE " + json.dumps({"run_dir": rd, "out": out, "cpu_gpu_rel_max": rec["cpu_gpu_rel_max"]}), flush=True)


def probe_stats(zs, y, std, lr):
    """the one-step probe's measures (step 22 Part A, revision 4): zs the val mean outputs (standardised) at the
    checkpoint and after each of the n optimizer steps from it, y the standardised target, std prepd_std, lr the
    scheduled lr per group at the checkpoint. In target units: the rms change per step (each step and over all n),
    the change over all n against the residual at the start, and its cosine with -residual (progress against jitter)."""
    n = len(zs) - 1
    d = [(zs[i + 1] - zs[i]) * std for i in range(n)]
    dz, r0 = (zs[-1] - zs[0]) * std, (zs[0] - y) * std
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)))
    nz = float(np.linalg.norm(dz) * np.linalg.norm(r0))
    return {"n_steps": n, "lr": lr, "med_r0": float(np.median(np.abs(r0))), "r0_rms": rms(r0),
            "df_rms_each": [rms(x) for x in d], "df_rms_per_step": rms(dz) / n,
            "df_rms_over_r0": rms(dz) / rms(r0) if rms(r0) else None,
            "cos_df_neg_r0": float(-(dz @ r0) / nz) if nz else None}


def probe_init(exp, cfg):
    """the training pieces probe_from's restore and _step need on a build(), as train() sets them"""
    exp._init_loss(); exp._init_regularization(); exp._init_ewc(); exp._init_optimizer(); exp._init_scheduler()
    exp._step_log, exp.train_loss, exp.train_lr, exp.train_grad_norm, exp.train_loss_no_reg, exp.train_mse = [], [], [], [], [], []
    exp._consec_skips, exp._diverged, exp._diverge_patience = 0, False, cfg.training.get("diverge_patience", 50)
    ft = cfg.get("fine_tune", None)   # as train() sets them: _step applies min(1, step / N) at step k + i itself
    exp._muon_warmup = int(ft.get("muon_warmup_steps", 0) or 0) if ft is not None else 0
    exp._adamw_warmup = int(ft.get("adamw_warmup_steps", 0) or 0) if ft is not None else 0
    exp.training_start_time = __import__("time").time()


def restore(exp, c):
    """probe_from's restore of a checkpoint dict: the live weights the run continued from (D63), optimizer, scheduler"""
    exp.model.load_state_dict(c.get("model_live", c["model"]))
    exp.optimizer.load_state_dict(c["optimizer"])
    exp.scheduler.load_state_dict(c["scheduler"])


def f1_tol(z, y, mse):
    """revision 10 F1b: the float32 resolution of a val mu-MSE, from each event's standardized mean output z_i and
    residual r_i = z_i - y_i: delta_i = 4 x 2^-24 x 2^floor(log2|z_i|) = 2 x spacing(float32 |z_i|), which is also
    defined at z_i = 0 (the smallest subnormal step, where log2 is not); tol = mean(2|r_i| delta_i + delta_i^2) + 1e-6 x
    mse (the float32 summation)"""
    d = 2 * np.spacing(np.abs(np.asarray(z)).astype(np.float32)).astype(np.float64)
    r = np.abs(np.asarray(z, dtype=np.float64) - np.asarray(y, dtype=np.float64))
    return float(np.mean(2 * r * d + d ** 2) + 1e-6 * mse)


NONDET = set()   # --deterministic: the warnings of ops without a deterministic kernel, written into the val-check row
T_999_9 = 4.78   # source: step22_design.txt revision 11 (two-sided 0.999 Student t, 9 degrees of freedom, n = 10)


def pred_ok(ref, reps, tol):
    """revision 11 (F1', F3'): the stored value as one more draw of the repeated read: |ref - mean| <= t x sd x
    sqrt(1 + 1/n) + tol (the float32 tolerance); t is T_999_9, for n = 10. Returns (agree, miss in sd units or None)"""
    v = np.asarray(reps, dtype=np.float64)
    assert len(v) == 10, f"revision 11's t is for n = 10 repeats, got {len(v)}"
    sd = float(np.std(v, ddof=1))
    d = abs(ref - float(v.mean()))
    return bool(d <= T_999_9 * sd * (1 + 1 / len(v)) ** 0.5 + tol), (d / sd if sd else None)


def result_of(rd, cfg):
    """the run's result json: <run_dir>/result.json (a continuation, or a run whose inherited sweep result existed),
    for a continuation's read/ dir the continuation's, else training.result_path (a sweep trial's results file)"""
    if os.path.basename(rd) == "read":   # its config.yaml is the original's: its result_path is the original's record
        f = os.path.join(os.path.dirname(rd), "result.json")
        assert os.path.exists(f), f"{rd}: the continuation's {f} is missing"
        return f
    for f in (os.path.join(rd, "result.json"), cfg.training.get("result_path", None)):
        if f and os.path.exists(f):
            return f
    raise AssertionError(f"{rd}: no result json (result.json or training.result_path {cfg.training.get('result_path')})")


def val_check(rd, out, inject=None, repeat=1, hash_frames=False):
    """--val-check (step 22 revision 10 F1): the best checkpoint's val mu-MSE on the run's full val loader, by the run's
    own _validate on a build(), against the result json's val_mse_curve at best_step (the measure it selected on), with
    F1b's tolerance; val_loss_no_reg (val_curve) beside it by its absolute difference, described only. inject(exp), the
    positive control's known class (F5), is applied after the load."""
    work = os.path.join(os.path.dirname(os.path.abspath(out)), "zz_val_" + os.path.basename(os.path.dirname(rd)) + "_" + os.path.basename(rd))
    shutil.rmtree(work, ignore_errors=True)
    exp, cfg, D = build(rd, work)
    res = result_of(rd, cfg)
    R = json.load(open(res))
    bs = int(R["best_step"])
    assert "val_mse_curve" in R and bs in R["val_steps"], f"{res}: no val_mse_curve, or best_step {bs} not in val_steps"
    i = R["val_steps"].index(bs)
    # a continuation's read/ dir holds only its step checkpoints: its best is the continuation's own, in <new>/models
    # (FA-ccin2p3-b921ee43: keep_and_read's model_run1_best glob found none, the continuation saves model_run0_best)
    own = os.path.dirname(rd) if os.path.basename(rd) == "read" else rd
    best = sorted(glob.glob(os.path.join(own, "models", "model_run*_best.pt*")))
    assert len(best) == 1, f"{rd}/models: best checkpoints {best}"
    c = load(best[0])
    # a HETEROSC run's best is the sigma stage's (promoted, run.py promote_final_model): its step is the stage's, and
    # its mean output the step's (the stage trains only the sigma row, mu detached); else its step is best_step's
    # (check_stage_kept_mean asserts every non-sigma tensor bit-identical to the pre-stage best before the promotion);
    # promoted exactly when promote_final_model linked the stage's models/ back (a stage killed before it is not)
    promoted = os.path.islink(os.path.join(own, "sigma_stage", "models"))
    assert promoted or c.get("step") == bs - 1, f"{best[0]}: step {c.get('step')}, best_step {bs}"
    # before the load: _init_ewc re-fits a linear-probe fine-tune's head on a cold build (the class F5 injects)
    exp._init_loss(); exp._init_regularization(); exp._init_ewc()
    exp.model.load_state_dict(c["model"])
    if inject is not None:
        inject(exp)
    exp.ema, exp.train_sampler = None, None
    exp.val_loss, exp.val_loss_no_reg, exp.val_mse, exp.val_steps = [], [], [], []
    exp.proc_val_losses, exp.proc_val_losses_no_reg = {}, {}
    exp.cfg.training.validate_every_n_steps = 1   # _validate records this call
    exp.cfg.training.track_train_eval = False      # no training-split pass: only the validation is read
    exp.model.eval()
    with torch.no_grad():
        for _ in range(repeat):   # repeat > 1: the same validation again on the same build (is the forward deterministic?)
            exp._validate(0)
    z, y, _, _ = forward(exp, exp.val_loader, 10 ** 9, False)
    mse, rec = float(exp.val_mse[0]), float(R["val_mse_curve"][i])
    tol = f1_tol(z, y, rec)
    reps = [float(v) for v in exp.val_mse]
    hashed, frame_reg = None, None
    if hash_frames:   # revision 11's confirmation: lloca's frame noise from a fixed hash, not the global RNG
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        import rebuild_run
        rebuild_run.deterministic_frame_noise()
        with torch.no_grad():
            for _ in range(3):
                exp._validate(0)
        hashed = [float(v) for v in exp.val_mse[len(reps):]]
        # revision 11 FIX A: how many frame vectors the regularizers change per validation (described, not an outcome)
        frame_reg = {k: v / 3 for k, v in rebuild_run.FRAME_REG.items()}
    row = {"run_dir": rd, "result_json": res, "best_file": best[0], "best_step": bs, "ckpt_step": c.get("step"),
           "promoted": promoted, "n_val": int(len(y)), "device": str(exp.device),
           "val_mse_recorded": rec, "val_mse_rebuild": mse, "val_mse_forward": float(np.mean((z - y) ** 2)),
           "val_mse_repeats": reps, "abs_diff": abs(mse - rec), "tol": tol, "agree": abs(mse - rec) <= tol,
           "agree_r11": pred_ok(rec, reps, tol)[0] if len(reps) == 10 else None,
           "miss_sd_r11": pred_ok(rec, reps, tol)[1] if len(reps) == 10 else None,
           "rel_sd": float(np.std(reps, ddof=1) / np.mean(reps)) if len(reps) > 1 else None,
           "val_mse_hashed": hashed, "frame_reg_per_val": frame_reg,
           "deterministic": torch.are_deterministic_algorithms_enabled(), "nondeterministic_ops": sorted(NONDET), "hashed_spread_over_tol": (max(hashed) - min(hashed)) / tol if hashed else None,
           "val_nll_recorded": float(R["val_curve"][i]), "val_nll_rebuild": float(exp.val_loss_no_reg[0]),
           "nll_abs_diff": abs(float(exp.val_loss_no_reg[0]) - float(R["val_curve"][i])), "injected": inject is not None}
    shutil.rmtree(work, ignore_errors=True)
    dump(row, out)
    print("VALCHECK " + json.dumps(row), flush=True)
    return row


def probe_from(exp, ck_path, n, read):
    """n optimizer steps of the run's own training from one kept checkpoint (model, optimizer, scheduler restored;
    the run's _step: its loss, clipping, mu-row scale, scheduler step), on the run's training batches; read() gives
    (z, y) on the val events. The checkpoint is only read. Returns probe_stats plus the step and the lr after n steps."""
    c = load(ck_path)
    k = int(re.search(r"_step(\d+)\.pt", ck_path).group(1))
    restore(exp, c)
    lr = [float(g["lr"]) for g in exp.optimizer.param_groups]
    exp.model.eval()
    z, y = read()
    z2, sd = read()[0], float(np.asarray(exp.prepd_std[0]).ravel()[0])
    floor = float(np.sqrt(np.mean(((z2 - z) * sd) ** 2)))   # no step: the read's own noise (revision 7)
    # the same noise in med_r0's own unit (revision 9): the repeated read's median |r0| against the first's
    med_floor = float(abs(np.median(np.abs((z2 - y) * sd)) / np.median(np.abs((z - y) * sd)) - 1))
    zs = [z]
    it = iter(exp._cycle(exp.train_loader))
    n0 = len(exp.train_loss)   # grows only on a step that updated (_step returns early on a skip)
    for i in range(n):
        exp.model.train()
        exp._step(next(it), k + i)
        exp.model.eval()
        zs.append(read()[0])
    return {"step": k, **probe_stats(zs, y, float(np.asarray(exp.prepd_std[0]).ravel()[0]), lr),
            "lr_after": [float(g["lr"]) for g in exp.optimizer.param_groups],
            "skipped": n - (len(exp.train_loss) - n0), "floor_rms": floor, "med_r0_floor": med_floor}   # steps that took no update (non-finite or max_grad_norm)


def run_skips(rd, k, w=500):
    """the run's own non-finite skips (train_steps.npz, skipped steps included) within w steps of k; None without it"""
    from omegaconf import OmegaConf
    off, f = 0, os.path.join(rd, "train_steps.npz")
    up = os.path.join(os.path.dirname(rd), "train_steps.npz")
    if not os.path.exists(f) and os.path.exists(up):
        # a continuation's read/ dir: its log one level up counts from the continuation's start (its loop runs from 0)
        f, t_ = up, OmegaConf.load(os.path.join(os.path.dirname(rd), "config.yaml")).training
        off = int(t_.increment_steps) - int(t_.iterations)
    if not os.path.exists(f):
        return None
    t = np.load(f)
    m = np.abs(t["step"] + off - k) <= w
    return int((~np.isfinite(t["grad_norm"][m])).sum())


def probe(a, rd, out):
    """--probe: probe_from at each of --steps (kept checkpoints of the run, or of --ckpt-dir); one json per run"""
    work = os.path.join(os.path.dirname(os.path.abspath(out)), "zz_probe_" + os.path.basename(os.path.dirname(rd)) + "_" + os.path.basename(rd))
    shutil.rmtree(work, ignore_errors=True)
    exp, cfg, D = build(rd, work)
    probe_init(exp, cfg)
    ckdir = a.ckpt_dir or os.path.join(rd, "models")
    rec = {"run_dir": rd, "n_val": N_VAL, "n_steps": a.probe_n, "batchsize": int(cfg.training.batchsize), "reads": []}
    read = lambda: forward(exp, exp.val_loader, N_VAL, False)[:2]
    for k in a.steps:
        p = sorted(glob.glob(os.path.join(ckdir, f"model_run*_step{k}.pt*")))
        if not p:
            rec["reads"].append({"step": k, "missing": True}); print(f"PROBE step {k} missing", flush=True); continue
        row = probe_from(exp, p[0], a.probe_n, read)
        row["run_skips_500"] = run_skips(rd, k)
        rec["reads"].append(row)
        print("PROBE " + json.dumps({"run": os.path.basename(rd), **{x: row[x] for x in row if x != "df_rms_each"}}), flush=True)
    shutil.rmtree(work, ignore_errors=True)
    dump(rec, out)
    print("PROBE_DONE " + out, flush=True)


def dump(rec, out):
    """the json written whole or not at all (a resubmit skips a run whose json exists)"""
    json.dump(rec, open(out + ".tmp", "w"), indent=1)
    os.replace(out + ".tmp", out)


def load(path):
    from base_experiment import _torch_load
    return _torch_load(path, map_location="cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--source", default=None)
    ap.add_argument("--best-only", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--outputs-only", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--val-check", action="store_true")
    ap.add_argument("--repeat", type=int, default=1)   # --val-check: validations on the one build; --outputs-only: reads per step
    ap.add_argument("--hash-frames", action="store_true")   # --val-check: 3 more validations with deterministic_frame_noise
    ap.add_argument("--steps", type=int, nargs="+", default=[])
    ap.add_argument("--probe-n", type=int, default=10)   # source: the design (revision 4: n = 10 optimizer steps)
    ap.add_argument("--deterministic", action="store_true")   # revision 11's other source: deterministic CUDA kernels
    a = ap.parse_args()
    rd = os.path.abspath(a.run_dir)
    if a.deterministic:   # before any CUDA work; warn_only names each op that has no deterministic kernel
        import warnings
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
        warnings.simplefilter("always")
        _show = warnings.showwarning
        warnings.showwarning = lambda m, c, f, l, *r: (NONDET.add(str(m)[:200]) if "deterministic" in str(m) else None, _show(m, c, f, l, *r))
    if a.probe:
        assert a.out and a.steps, "--probe writes outside the run and needs --steps"
        return probe(a, rd, os.path.abspath(a.out))
    if a.val_check:
        assert a.out, "--val-check writes outside the run: give --out"
        return val_check(rd, os.path.abspath(a.out), repeat=a.repeat, hash_frames=a.hash_frames)
    if a.outputs_only:
        assert a.out, "--outputs-only writes outside the run: give --out"
        return outputs_only(a, rd, os.path.abspath(a.out))
    out = a.out or os.path.join(rd, "trajectory.json")
    work = os.path.join(os.path.dirname(os.path.abspath(out)), "zz_traj_" + os.path.basename(os.path.dirname(rd)) + "_" + os.path.basename(rd))   # sweep + trial: unique (repo review a094d6787)
    shutil.rmtree(work, ignore_errors=True)   # this read's own scratch, left by a killed attempt (as --outputs-only's)
    from linear_readout import ridge_loo
    exp, cfg, D = build(rd, work)
    std = float(np.asarray(exp.prepd_std[0]).ravel()[0])
    model = exp.model
    theta0 = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}   # a scratch start is redrawn in the run's dtype: float64 gives another draw, so dist_rel and cka of a scratch float64 continuation are not from its own start
    params = [n for n, _ in model.named_parameters()]
    # the parent's features: the run's own init when it is the parent (no shrink_perturb), else the parent rebuilt
    ft = cfg.get("fine_tune", {}) or {}
    has_parent = bool(ft.get("pretrained_path"))
    ref_state = theta0
    if has_parent and ft.get("shrink_perturb") is not None:
        exp.cfg.fine_tune.shrink_perturb = None
        exp.init_model()
        exp.model.to(exp.device, dtype=exp.dtype).eval()
        ref_state = {k: v.detach().clone().cpu() for k, v in exp.model.state_dict().items()}
        model = exp.model
    model.load_state_dict(ref_state)
    _, _, _, Fref = forward(exp, exp.val_loader, N_CKA, True)

    ckdir = a.ckpt_dir or os.path.join(rd, "models")
    ck = [] if a.best_only else sorted(glob.glob(os.path.join(ckdir, "model_run*_step*.pt*")),
                                       key=lambda p: int(re.search(r"_step(\d+)\.pt", p).group(1)))
    assert ck or a.best_only, f"{ckdir}: no step checkpoints (training.save_model_at_steps)"
    best = glob.glob(os.path.join(rd, "models", "model_run*_best.pt*"))
    rec = {"run_dir": rd, "D": D, "prepd_std": std, "n_val": N_VAL, "n_cka": N_CKA, "has_parent": has_parent,
           "cka_reference": "parent" if has_parent else "own step 0", "steps": []}
    if a.source and not os.path.exists(os.path.join(a.source, "config.yaml")):
        rec["config_diff"] = f"source {a.source} not on this site: diffed at the readout from the fetched config.yaml"
    elif a.source:
        rec["source"] = os.path.abspath(a.source)
        rec["config_diff"] = config_diff(rd, a.source)
        print("CONFIG_DIFF " + json.dumps(rec["config_diff"], default=str), flush=True)
    prev_live = theta0

    def read(step, state, live, opt, sched=None):
        nonlocal prev_live
        model.load_state_dict(state)
        zv, yv, ymv, Fv = forward(exp, exp.val_loader, N_VAL, True)
        zt, yt, _, Ft = forward(exp, exp.train_eval_loader, 10 ** 9, True)
        assert len(yt) == D, f"{len(yt)} training events read, the run trains on {D}"
        rv, rt = (zv - yv) * std, (zt - yt) * std
        w, b, lam, _ = ridge_loo(Ft["head"], yt)
        row = {"step": step, "val": errs(rv, regions(yv, ymv)), "train": errs(rt),
               "refit_val": errs((Fv["head"] @ w + b - yv) * std), "ridge_lambda": lam,
               "refit_blocks": {k: errs((Fv[k] @ wb + bb - yv) * std)["med_r"]
                                for k in sorted(Ft) if k.startswith("b") for wb, bb, _, _ in [ridge_loo(Ft[k], yt)]},
               "ymin_known": float(np.isfinite(ymv).mean()),
               "cka": {k: cka(Fv[k][:N_CKA], Fref[k]) for k in sorted(Fref) if k.startswith("b")}}
        g0, gd, gs, gp = {}, {}, {}, {}
        for n in params:
            g = group_of(n)
            w0, wk, wp = theta0[n].double(), live[n].double().cpu(), prev_live[n].double().cpu()   # all on the CPU
            g0[g] = g0.get(g, 0) + float((w0 ** 2).sum()); gd[g] = gd.get(g, 0) + float(((wk - w0) ** 2).sum())
            gs[g] = gs.get(g, 0) + float(((wk - wp) ** 2).sum()); gp[g] = gp.get(g, 0) + float((wp ** 2).sum())
        row["dist_rel"] = {g: (gd[g] / g0[g]) ** 0.5 if g0[g] else None for g in g0}
        row["step_rel"] = {g: (gs[g] / gp[g]) ** 0.5 if gp[g] else None for g in gp}
        if opt:
            kinds = {}
            for s in opt.get("state", {}).values():
                for kk, v in s.items():
                    if torch.is_tensor(v) and v.numel() > 1:
                        kinds[kk] = kinds.get(kk, 0) + float((v.double() ** 2).sum())
            row["optimizer_norm"] = {kk: v ** 0.5 for kk, v in kinds.items()}
        if sched and sched.get("_last_lr") is not None:
            row["lr"] = [float(x) for x in sched["_last_lr"]]      # the scheduled lr per param group at this step
        if first is not None:   # the head / body swap against the first step checkpoint's scored weights
            row["swap"] = {}
            for name, (hd, bd) in {"head_k1_body_k": (first, state), "head_k_body_k1": (state, first)}.items():
                model.load_state_dict(swap(hd, bd))
                zs, ys, _, _ = forward(exp, exp.val_loader, N_VAL, False)
                row["swap"][name] = float(np.median(np.abs((zs - ys) * std)))
        prev_live = {k: v.detach().clone().cpu() for k, v in live.items()}
        rec["steps"].append(row)
        print(f"TRAJ step {step} val {row['val']['med_r']:.3g} train {row['train']['med_r']:.3g} "
              f"refit {row['refit_val']['med_r']:.3g}", flush=True)

    first = None
    read(0, theta0, theta0, None)
    if ck:
        first = load(ck[0])["model"]
        rec["swap_ref_step"] = int(re.search(r"_step(\d+)\.pt", ck[0]).group(1))
    for p in ck:
        c, k = load(p), int(re.search(r"_step(\d+)\.pt", p).group(1))
        live = c.get("model_live", c["model"])
        if not all(torch.isfinite(v).all() for v in live.values() if torch.is_tensor(v) and torch.is_floating_point(v)):
            rec["steps"].append({"step": k, "nonfinite": True})   # saved after a blow-up: listed, not read
            print(f"TRAJ step {k} non-finite weights", flush=True)
            continue
        try:
            read(k, c["model"], live, c.get("optimizer"), c.get("scheduler"))
        except Exception as ex:   # a blowing-up run's last finite checkpoint may still break a read (ridge on huge features)
            rec["steps"].append({"step": k, "error": f"{type(ex).__name__}: {ex}"})
            print(f"TRAJ step {k} unread: {ex}", flush=True)
    if a.best_only:
        c = load(best[0])
        read("best", c["model"], c.get("model_live", c["model"]), c.get("optimizer"))
        print("CKA_BEST " + json.dumps({"run_dir": rd, "cka": {str(r["step"]): r["cka"] for r in rec["steps"]}}),
              flush=True)
    # the straight line from theta_0 to the best checkpoint's scored weights (buffers: the best's)
    if best and not a.best_only:
        tb = load(best[0])["model"]
        rec["best_file"] = best[0]
        line = []
        for al in np.linspace(0, 1, N_ALPHA):
            st = {k: ((1 - al) * theta0[k] + al * v) if (k in params and torch.is_floating_point(v)) else v
                  for k, v in tb.items()}
            model.load_state_dict(st)
            zv, yv, _, _ = forward(exp, exp.val_loader, N_VAL, False)
            line.append({"alpha": float(al), "val_med_r": float(np.median(np.abs((zv - yv) * std)))})
        rec["interp"] = line
    if os.path.abspath(ckdir) != os.path.join(rd, "models"):
        import gzip
        rec["kept"] = []
        for p in ck[-1:]:    # the last step alone stays with the run (CC's disk, 2026-12-23: 14 MB a step; h8_read.py, which reads step 1, needs --keep-steps)
            dst = os.path.join(rd, "models", os.path.basename(p) + ("" if p.endswith(".gz") else ".gz"))
            with open(p, "rb") as fi, gzip.open(dst, "wb", compresslevel=9) as fo:
                shutil.copyfileobj(fi, fo)
            rec["kept"].append(dst)
    shutil.rmtree(work, ignore_errors=True)
    dump(rec, out)
    print("TRAJECTORY_DONE " + out, flush=True)


if __name__ == "__main__":
    main()
