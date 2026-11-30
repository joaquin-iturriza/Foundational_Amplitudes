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
  refit        val median |r| of a ridge head refit on the frozen trunk (linear_readout.ridge_loo on the D events)
  optimizer    global norms of each optimizer state tensor kind (Muon momentum_buffer, AdamW exp_avg, exp_avg_sq)
and once: val median |r| along theta(a) = (1 - a) theta_0 + a theta_best, N_ALPHA alphas.
    python analysis/ft_edge/trajectory.py <run_dir> [--prune]     # -> <run_dir>/trajectory.json
--prune: after the read, the step checkpoints other than the first and the last are deleted (listed in the json).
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


def build(run_dir):
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    OmegaConf.set_struct(cfg, False)
    D = int(cfg.data.train_subsample)
    cfg.run_dir = os.path.join(run_dir, "zz_traj")    # the rebuild writes nothing into the run itself; removed at the end
    cfg.warm_start_idx = None
    cfg.use_mlflow = False
    cfg.plot = False
    cfg.ema = False
    cfg.evaluation.train_subsample = D
    torch.set_default_dtype(torch.float32)
    from experiment import AmplitudeExperiment
    exp = AmplitudeExperiment(cfg)
    exp._init()
    exp.init_physics()
    exp.init_geometric_algebra()
    exp.init_data()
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
    lins = [m for n, m in exp.model.named_modules() if n.split(".")[-1] == "linear_out"]
    assert len(lins) == 1, f"expected one linear_out, found {len(lins)}"
    bl = blocks_of(exp.model)
    store, hooks = {}, []
    if want_feats:
        hooks.append(lins[0].register_forward_hook(lambda m, i, o: store.__setitem__("head", i[0].detach())))
        for k, (_, b) in enumerate(bl):
            hooks.append(b.register_forward_hook(
                lambda m, i, o, k=k: store.__setitem__(f"b{k}", (o[0] if isinstance(o, tuple) else o).detach())))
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


def load(path):
    from base_experiment import _torch_load
    return _torch_load(path, map_location="cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--prune", action="store_true")
    a = ap.parse_args()
    rd = os.path.abspath(a.run_dir)
    from linear_readout import ridge_loo
    exp, cfg, D = build(rd)
    std = float(np.asarray(exp.prepd_std[0]).ravel()[0])
    model = exp.model
    theta0 = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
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

    ck = sorted(glob.glob(os.path.join(rd, "models", "model_run*_step*.pt*")),
                key=lambda p: int(re.search(r"_step(\d+)\.pt", p).group(1)))
    assert ck, f"{rd}: no step checkpoints (training.save_model_at_steps)"
    best = glob.glob(os.path.join(rd, "models", "model_run*_best.pt*"))
    rec = {"run_dir": rd, "D": D, "prepd_std": std, "n_val": N_VAL, "n_cka": N_CKA, "has_parent": has_parent,
           "cka_reference": "parent" if has_parent else "own step 0", "steps": []}
    prev_live = theta0

    def read(step, state, live, opt):
        nonlocal prev_live
        model.load_state_dict(state)
        zv, yv, ymv, Fv = forward(exp, exp.val_loader, N_VAL, True)
        zt, yt, _, Ft = forward(exp, exp.train_eval_loader, 10 ** 9, True)
        assert len(yt) == D, f"{len(yt)} training events read, the run trains on {D}"
        rv, rt = (zv - yv) * std, (zt - yt) * std
        w, b, lam, _ = ridge_loo(Ft["head"], yt)
        row = {"step": step, "val": errs(rv, regions(yv, ymv)), "train": errs(rt),
               "refit_val": errs((Fv["head"] @ w + b - yv) * std), "ridge_lambda": lam,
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
        prev_live = {k: v.detach().clone().cpu() for k, v in live.items()}
        rec["steps"].append(row)
        print(f"TRAJ step {step} val {row['val']['med_r']:.3g} train {row['train']['med_r']:.3g} "
              f"refit {row['refit_val']['med_r']:.3g}", flush=True)

    read(0, theta0, theta0, None)
    for p in ck:
        c = load(p)
        read(int(re.search(r"_step(\d+)\.pt", p).group(1)), c["model"], c.get("model_live", c["model"]),
             c.get("optimizer"))
    # the straight line from theta_0 to the best checkpoint's scored weights (buffers: the best's)
    if best:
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
    if a.prune and len(ck) > 2:
        rec["pruned"] = ck[1:-1]
        for p in ck[1:-1]:
            os.remove(p)
    shutil.rmtree(os.path.join(rd, "zz_traj"), ignore_errors=True)
    json.dump(rec, open(os.path.join(rd, "trajectory.json"), "w"), indent=1)
    print("TRAJECTORY_DONE " + os.path.join(rd, "trajectory.json"), flush=True)


if __name__ == "__main__":
    main()
