"""ft_edge step 18 premise (design review 2026-12-22, H8): does the Gaussian NLL's sigma term push the body at the start?

The step-17 runs train training.loss=HETEROSC (beta 0, heterosc_mu_only false): the minimized loss is the per-event
NLL r^2 / (2 sigma^2) + ln sigma (r = mu - y, standardized), the mean of every training event (one process). The linear
probe fits only the mean row of the head; the sigma row stays the parent's. For each run dir, on its kept step
checkpoints (job_traj.sh --keep-steps) up to MAX_STEP, and the rebuild (trajectory.build, no probe) for reference:
  per step    on all D training events: NLL, mean ln sigma, mean r^2 / sigma^2, MSE of r (standardized) and of
              ln(V/B) (x prepd_std^2), median |ln ratio|
  steps 1,5,10  (the step-1 checkpoint is the start: the warmup's lr is 0 at step 0) the full-batch gradient of the NLL split into its mean term (sigma detached: the gradient through mu)
              and its sigma term (mu detached: through sigma), per parameter group, with the MSE's gradient, the L2 penalty's
              (reg) and the optimizer's (train = nll + reg) beside them
  update      d = theta_next - theta_base (live weights, the next kept checkpoint; 1 -> 2 is the first update): per group ||d||, the cosine of d to -g (NLL), -g_mu, -g_sigma,
              -g_mse, the first-order changes g.d of each, and the NLL and MSE at theta_base + a d_group (d on that group
              only), a in ALPHAS
Groups: trajectory.group_of's (embedding_frames, block<i>), the head's mean and sigma rows apart, and the optimizer's
kinds (muon: optim.muon.is_muon_param; adamw: every other parameter).
    python analysis/ft_edge/h8_read.py <run_dir> ...      (on the site, a GPU job: xformers)  -> H8 <json> per run
"""
import glob, json, os, re, sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trajectory import build, group_of, load  # noqa: E402

MAX_STEP = 92                   # source: the design review's "steps 0-92" (the rise of step17's first_steps read)
ALPHAS = [0.5, 1.0, 2.0]        # source: this read; the first update's line, halved and doubled
GRAD_STEPS = [1, 5, 10]         # source: this read; the start, and two steps inside the rise (step 17 first_steps)


def head_name(model):
    """the net's own readout (L-GATr slim's attention layers carry linear_out modules too), as trajectory.forward"""
    names = [n for n, _ in model.named_modules() if n.split(".")[-1] == "linear_out" and not re.search(r"(^|\.)blocks\.\d+\.", n)]
    assert len(names) == 1, names
    return names[0]


def masks(model):
    """{group: {param name: bool mask of its elements}}; the head's rows split into mean (all but the last) and sigma"""
    from optim.muon import is_muon_param
    hn = head_name(model)
    out = {}
    for n, p in model.named_parameters():
        full = torch.ones(p.shape, dtype=torch.bool)      # on the CPU: dot() reads there
        g = group_of(n)
        if n.startswith(hn + "."):
            assert p.shape[0] == 2, f"{n}: expected the [mu, sigma] rows, shape {tuple(p.shape)}"
            mu = torch.zeros_like(full); mu[0] = True
            out.setdefault("head_mu", {})[n] = mu
            out.setdefault("head_sigma", {})[n] = ~mu
        else:
            out.setdefault(g, {})[n] = full
        out.setdefault("muon" if is_muon_param(p) else "adamw", {})[n] = full
        out.setdefault("all", {})[n] = full
    return out


def nll_terms(exp, y_pred, y, sigma):
    """per event: the Gaussian NLL, its mean term (sigma detached), its sigma term (mu detached), whatever the run
    trains (heterosc_mu_only makes _per_event_loss return the MSE: the NLL is read with the flag off), and the loss the
    optimizer saw (the NLL, or the MSE under heterosc_mu_only)"""
    from omegaconf import open_dict
    mu_only = bool(exp.cfg.training.get("heterosc_mu_only", False))
    train = exp._per_event_loss(y_pred, y, sigma=sigma)
    with open_dict(exp.cfg):
        exp.cfg.training.heterosc_mu_only = False
        try:
            nll = exp._per_event_loss(y_pred, y, sigma=sigma)
            mu = exp._per_event_loss(y_pred, y, sigma=sigma.detach())
            sg = exp._per_event_loss(y_pred.detach(), y, sigma=sigma)
        finally:
            exp.cfg.training.heterosc_mu_only = mu_only
    return nll, mu, sg, train


def evaluate(exp, want_grad):
    """NLL, its parts and the MSE over the training events; with want_grad the gradients (summed per event / D) of the
    NLL, its mean term, its sigma term and the MSE, as {param name: tensor}"""
    model = exp.model
    params = dict(model.named_parameters())
    G = {k: {n: torch.zeros_like(p, dtype=torch.float64) for n, p in params.items()} for k in ("nll", "mu", "sigma", "mse", "opt")} if want_grad else None
    acc = {"nll": 0.0, "ln_sigma": 0.0, "r2_over_s2": 0.0, "mse": 0.0}
    absr, n = [], 0
    std = float(np.asarray(exp.prepd_std[0]).ravel()[0])
    for data in exp.train_eval_loader:
        with torch.set_grad_enabled(want_grad):
            y_pred, y, _, sigma, _ = exp._forward_lloca(data)
            assert sigma is not None, "not a HETEROSC run"
            nll, nll_mu, nll_sig, train = nll_terms(exp, y_pred, y, sigma)
            r = (y_pred - y).flatten(1).mean(1)
            sc = torch.clamp(sigma, min=1e-15, max=1e5).flatten(1).mean(1)
        B = len(r)
        acc["nll"] += float(nll.double().sum()); acc["ln_sigma"] += float(torch.log(sc).double().sum())
        acc["r2_over_s2"] += float(((r / sc) ** 2).double().sum()); acc["mse"] += float((r ** 2).double().sum())
        absr.append((r.detach().abs() * std).double().cpu().numpy()); n += B
        if want_grad:
            terms = {"nll": nll.sum(), "mu": nll_mu.sum(), "sigma": nll_sig.sum(), "mse": (r ** 2).sum(),
                     "opt": train.sum()}
            for k, L in terms.items():
                gr = torch.autograd.grad(L, list(params.values()), retain_graph=True, allow_unused=True)
                for (nm, _), g in zip(params.items(), gr):
                    if g is not None:
                        G[k][nm] += g.double()
    D = int(exp.cfg.data.train_subsample)
    assert n == D, f"{n} training events read, the run trains on {D}"
    if want_grad:
        G = {k: {nm: v / n for nm, v in g.items()} for k, g in G.items()}
        # the penalty _batch_loss_lloca adds (lambda * L2): its own term, and in "train", the gradient the optimizer saw
        if not hasattr(exp, "regularization_lambda"):
            exp._init_regularization()   # the training's own penalty setup (trajectory.build does not train)
        reg = exp._reg_term(model)
        gr = torch.autograd.grad(reg, list(params.values()), allow_unused=True) if torch.is_tensor(reg) and reg.requires_grad else [None] * len(params)
        G["reg"] = {nm: (g.double() if g is not None else torch.zeros_like(p, dtype=torch.float64)) for (nm, p), g in zip(params.items(), gr)}
        G["train"] = {nm: G["opt"][nm] + G["reg"][nm] for nm in params}   # the optimizer's gradient (NLL or MSE, + L2)
    out = {k: v / n for k, v in acc.items()}
    out["mse_ln"] = out["mse"] * std ** 2
    out["med_abs_ln"] = float(np.median(np.concatenate(absr)))
    return out, G


def dot(a, b, m):
    return sum(float((a[n].double().cpu()[mk] * b[n].double().cpu()[mk]).sum()) for n, mk in m.items())


def run_one(rd):
    import shutil
    work = os.path.join(os.path.dirname(rd), "zz_h8_" + os.path.basename(rd))
    shutil.rmtree(work, ignore_errors=True)   # this tool's own scratch left by a killed job (the rebuild refuses an existing dir)
    exp, cfg, D = build(rd, work)
    # TF32 rounds matmuls to ~1e-3, above the probe's standardized residuals ~5e-4 (fine_tune.linear_probe_head)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    model = exp.model
    theta0 = {k: v.detach().clone() for k, v in model.state_dict().items()}
    M = masks(model)
    ck = sorted(glob.glob(os.path.join(rd, "models", "model_run*_step*.pt*")),
                key=lambda p: int(re.search(r"_step(\d+)\.pt", p).group(1)))
    ck = [p for p in ck if int(re.search(r"_step(\d+)\.pt", p).group(1)) <= MAX_STEP]
    assert ck and re.search(r"_step1\.pt", ck[0]), f"{rd}: no kept step-1 checkpoint"
    rec = {"run_dir": os.path.relpath(rd, ROOT), "D": D, "prepd_std": float(np.asarray(exp.prepd_std[0]).ravel()[0]),
           "loss": str(cfg.training.loss), "heterosc_mu_only": bool(cfg.training.get("heterosc_mu_only", False)),
           "heterosc_beta": float(cfg.training.get("heterosc_beta", 0.0) or 0.0), "steps": []}
    s0, _ = evaluate(exp, False)
    rec["steps"].append({"step": 0, **s0})   # the rebuild: no linear probe (the run fits it at its start), for reference
    steps = {int(re.search(r"_step(\d+)\.pt", p).group(1)): p for p in ck}
    for k, p in steps.items():
        model.load_state_dict(load(p)["model"])
        sk, _ = evaluate(exp, False)
        rec["steps"].append({"step": k, **sk})
        print(f"H8STEP {os.path.basename(rd)} step {k} nll {sk['nll']:.4g} mse_ln {sk['mse_ln']:.3g} "
              f"ln_sigma {sk['ln_sigma']:.3g}", flush=True)
    # the step-1 checkpoint is the run's start (the warmup's lr at step 0 is 0: theta_1 = the rebuild, probe written),
    # so the first update is theta_2 - theta_1; a later base reads the update over the next checkpoint interval
    rec["grad"], rec["update"] = {}, {}
    ks = sorted(steps)
    for kb in GRAD_STEPS:
        if kb not in steps or ks.index(kb) + 1 >= len(ks):
            continue
        kn = ks[ks.index(kb) + 1]
        cb = load(steps[kb])
        base = {k: v.to(theta0[k].device) for k, v in cb.get("model_live", cb["model"]).items()}
        nxt = load(steps[kn]); nxt = nxt.get("model_live", nxt["model"])
        model.load_state_dict(base)
        _, G = evaluate(exp, True)
        rec["grad"][str(kb)] = {g: {f"norm_{k}": dot(G[k], G[k], m) ** 0.5 for k in G} | {
            "cos_mu_sigma": dot(G["mu"], G["sigma"], m) / max((dot(G["mu"], G["mu"], m) * dot(G["sigma"], G["sigma"], m)) ** 0.5, 1e-300),
            "cos_nll_mse": dot(G["nll"], G["mse"], m) / max((dot(G["nll"], G["nll"], m) * dot(G["mse"], G["mse"], m)) ** 0.5, 1e-300)}
            for g, m in M.items()}
        d = {n: (nxt[n].to(base[n].device).double() - base[n].double()) for n in M["all"]}
        upd = {"to_step": kn}
        for g, m in M.items():
            dn = dot(d, d, m) ** 0.5
            row = {"norm_d": dn, "norm_base": dot(base, base, m) ** 0.5}
            for kk in G:
                gn = dot(G[kk], G[kk], m) ** 0.5
                gd = dot(G[kk], d, m)
                row[f"g{kk}_dot_d"] = gd                                  # first-order change of that term along d
                row[f"cos_d_neg_g{kk}"] = -gd / max(gn * dn, 1e-300)
            line = []
            for a in ALPHAS:
                st = dict(base)
                for n, mk in m.items():
                    st[n] = (base[n].double() + a * d[n] * mk.to(d[n].device)).to(base[n].dtype)
                model.load_state_dict(st)
                sa, _ = evaluate(exp, False)
                line.append({"alpha": a, "nll": sa["nll"], "mse": sa["mse"], "ln_sigma": sa["ln_sigma"]})
            row["line"] = line
            upd[g] = row
        rec["update"][str(kb)] = upd
    import shutil
    shutil.rmtree(os.path.join(os.path.dirname(rd), "zz_h8_" + os.path.basename(rd)), ignore_errors=True)
    return rec


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        rd = os.path.join(ROOT, arg)
        try:
            print("H8 " + json.dumps(run_one(rd)), flush=True)
        except Exception as ex:      # one run's failure is listed, never stops the others
            print("H8 " + json.dumps({"run_dir": arg, "error": f"{type(ex).__name__}: {ex}"}), flush=True)
