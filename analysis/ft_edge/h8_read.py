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
    got = set()   # the parameters the optimizer's loss reaches (a .grad of None in training is skipped by the optimizer)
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
                        if k == "opt":
                            got.add(nm)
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
        got |= {nm for nm, g in zip(params, gr) if g is not None}
        exp._h8_got = got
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


K_MINI = 8                      # source: step 19 design revision 2 (K = 8 mini-batch replays)
R_RAND = 4                      # source: step 19 design revision 2 (R = 4 random directions)
ALPHAS19 = [0.25, 0.5, 1.0, 2.0]   # source: step 19 design revision 2
EXACT_TOL = 1e-2                # source: step 19 design review 2026-12-22 (rounding of the recovered g1 inside Newton-Schulz)


def step1(rd):
    """step 19 (analysis/ft_edge/step19_design.txt, revision 2): exact optimizer replays at the step-1 checkpoint.
    Each direction d is read as the training MSE (and NLL) along theta_1 + a d, its norm per optimizer kind and
    cos(d, d_1); replays clip and step as base_experiment._step does, from the checkpoint's optimizer/scheduler state."""
    import shutil
    work = os.path.join(os.path.dirname(rd), "zz_h8_" + os.path.basename(rd))
    shutil.rmtree(work, ignore_errors=True)
    exp, cfg, D = build(rd, work)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    ft = cfg.get("fine_tune", None) or {}
    assert not (ft.get("muon_warmup_steps") or ft.get("adamw_warmup_steps")), "replay does not set the warmup multipliers"
    # the rest of base_experiment._step the replay does not do: each must be off (repo-review FIX at f02313458)
    import base_experiment as BE
    tr = cfg.training
    assert tr.get("clip_grad_value") is None and int(tr.get("batch_accumulation", 1)) == 1, "clip_grad_value / batch_accumulation"
    assert not tr.get("per_process_accumulation"), "per_process_accumulation"
    assert not (ft.get("ewc") or {}).get("enabled", False) and getattr(exp, "ewc", None) is None, "EWC"
    assert tr.get("max_grad_norm") is None or BE.MIN_STEP_SKIP >= 1, "the max_grad_norm skip applies at step 1"
    # the eval-mode branches that differ from training (experiment.py): importance weights, the tau floor, the sign head
    assert tr.get("is_weight_path") is None and float(tr.get("loss_aggregation_tau", 0.0) or 0.0) == 0.0 \
        and not tr.get("sign_head", False), "a train-mode-only loss branch is on"
    assert not any((isinstance(m, torch.nn.Dropout) and m.p > 0) or (getattr(m, "_dropout_prob", 0) or 0) > 0
                   for m in exp.model.modules()), \
        "a dropout layer: the eval-mode replay gradient is not the training's"
    model = exp.model
    M = masks(model)
    kinds = {k: M[k] for k in ("muon", "adamw")}
    def one(k):   # .pt or .pt.gz (job_traj.sh --keep-steps gzips)
        g = glob.glob(os.path.join(rd, "models", f"model_run*_step{k}.pt*"))
        assert len(g) == 1, f"{rd}: step-{k} checkpoints {g}"
        return g[0]
    ck1, ck2 = load(one(1)), load(one(2))
    dev = next(model.parameters()).device
    base = {k: v.to(dev) for k, v in ck1.get("model_live", ck1["model"]).items()}
    nxt = ck2.get("model_live", ck2["model"])
    params = dict(model.named_parameters())
    d1 = {n: nxt[n].to(dev).double() - base[n].double() for n in params}
    exp._init_optimizer()
    exp._init_scheduler()
    clip = cfg.training.clip_grad_norm

    def restore(opt_state=True):
        model.load_state_dict(base)
        if opt_state:
            exp.optimizer.load_state_dict(ck1["optimizer"])
            if ck1.get("scheduler") is not None:
                exp.scheduler.load_state_dict(ck1["scheduler"])

    def apply(g):
        for n, p in params.items():
            p.grad = g[n].to(p.dtype).to(dev).clone() if n in g else None
        exp._clip_grad_norm(clip)
        exp._optimizer_step()

    def delta():
        return {n: p.detach().double() - base[n].double() for n, p in params.items()}

    def replay(g):
        restore()
        apply(g)
        return delta()

    def replay_both(g):   # fresh optimizer: step 0 at the schedule's lr (0) with g, the scheduler stepped, then g again
        restore(False)
        exp._init_optimizer()
        exp._init_scheduler()
        apply(g)
        moved = max(float((p.detach().double() - base[n].double()).abs().max()) for n, p in params.items())
        exp.scheduler.step()
        apply(g)
        d = delta()
        exp._init_optimizer(); exp._init_scheduler()
        return d, moved

    def scaled(d):   # d rescaled per optimizer kind to d_1's norm there
        out = {}
        for k, m in kinds.items():
            f = (dot(d1, d1, m) / max(dot(d, d, m), 1e-300)) ** 0.5
            out.update({n: d[n] * f for n in m})
        return out

    def read(d, alphas=ALPHAS):
        row = {f"norm_{k}": dot(d, d, m) ** 0.5 for k, m in kinds.items()}
        row["cos_d1"] = dot(d, d1, M["all"]) / max((dot(d, d, M["all"]) * dot(d1, d1, M["all"])) ** 0.5, 1e-300)
        row.update({f"cos_d1_{k}": dot(d, d1, m) / max((dot(d, d, m) * dot(d1, d1, m)) ** 0.5, 1e-300) for k, m in kinds.items()})
        line = []
        for a in alphas:
            model.load_state_dict({n: (base[n].double() + a * d[n]).to(base[n].dtype) if n in d else base[n] for n in base})
            sa, _ = evaluate(exp, False)
            line.append({"alpha": a, "mse": sa["mse"], "nll": sa["nll"]})
        row["line"] = line
        return row

    restore()
    s1, G = evaluate(exp, True)
    gfull = {n: G["train"][n] for n in exp._h8_got}   # only what the training's backward reaches
    rec = {"run_dir": os.path.relpath(rd, ROOT), "D": D, "heterosc_mu_only": bool(cfg.training.get("heterosc_mu_only", False)),
           "mse_1": s1["mse"], "nll_1": s1["nll"], "lr_1": [g["lr"] for g in exp.optimizer.param_groups], "dirs": {}}
    # the exact check (design-review FIX 2026-12-22): the step-1 gradient as trained, after clipping, recovered from the
    # moments of ck1 and ck2 (Muon buf2 = mu buf1 + g1; AdamW m2 = b1 m1 + (1 - b1) g1), replayed; d_1 must follow
    opt = exp.optimizer
    pid = {id(p): n for n, p in params.items()}

    def moments(ck):
        opt.load_state_dict(ck["optimizer"])
        out = {}
        for g in opt.param_groups[:opt._n_muon]:
            for p in g["params"]:
                if "momentum_buffer" in opt.state[p]:
                    out[pid[id(p)]] = ("muon", g["momentum"], opt.state[p]["momentum_buffer"].double().clone())
        for g in opt._adamw.param_groups:
            for p in g["params"]:
                if "exp_avg" in opt._adamw.state[p]:
                    out[pid[id(p)]] = ("adamw", g["betas"][0], opt._adamw.state[p]["exp_avg"].double().clone())
        return out
    m1, m2 = moments(ck1), moments(ck2)
    assert m2, "no moments in the step-2 checkpoint"
    g1 = {}
    for n, (kind, c, b2) in m2.items():
        b1 = m1[n][2] if n in m1 else torch.zeros_like(b2)
        g1[n] = (b2 - c * b1) if kind == "muon" else (b2 - c * b1) / (1 - c)
    d = replay(g1)
    ex = {}
    for k, m in kinds.items():
        diff = {n: d[n] - d1[n] for n in m}
        ex[f"rel_err_{k}"] = (dot(diff, diff, m) / max(dot(d1, d1, m), 1e-300)) ** 0.5
        gm = {n: g1.get(n, torch.zeros_like(d1[n])) for n in m}
        gf = {n: gfull.get(n, torch.zeros_like(d1[n])) for n in m}
        ex[f"cos_g1_gfull_{k}"] = dot(gm, gf, m) / max((dot(gm, gm, m) * dot(gf, gf, m)) ** 0.5, 1e-300)
        dg = {n: gm[n] - gf[n] for n in m}
        ex[f"rel_g1_gfull_{k}"] = (dot(dg, dg, m) / max(dot(gf, gf, m), 1e-300)) ** 0.5
    rec["exact"] = ex
    if max(ex["rel_err_muon"], ex["rel_err_adamw"]) > EXACT_TOL:   # the replay does not reproduce training: stop
        rec["error"] = f"exact replay off: {ex}"
        shutil.rmtree(work, ignore_errors=True)
        return rec
    rec["dirs"]["d1"] = read(d1, ALPHAS19)
    d = replay(gfull)
    rec["dirs"]["full"] = read(d, ALPHAS19); rec["dirs"]["full_scaled"] = read(scaled(d), ALPHAS19)
    d, moved = replay_both(gfull)
    rec["moved_at_lr0"] = moved
    rec["dirs"]["full_both"] = read(d, ALPHAS19); rec["dirs"]["full_both_scaled"] = read(scaled(d), ALPHAS19)
    rec["dirs"]["neg_g_scaled"] = read(scaled({n: -gfull.get(n, torch.zeros_like(d1[n])) for n in params}), ALPHAS19)
    torch.manual_seed(19)
    it = iter(exp.train_loader)
    for i in range(K_MINI):
        restore()
        loss, _, _ = exp._batch_loss(next(it))
        gr = torch.autograd.grad(loss, list(params.values()), allow_unused=True)
        g = {n: x.double() for n, x in zip(params, gr) if x is not None}
        d = replay(g)
        rec["dirs"][f"mini{i}"] = read(d, ALPHAS19); rec["dirs"][f"mini{i}_scaled"] = read(scaled(d), ALPHAS19)
    gen = torch.Generator(device="cpu").manual_seed(19)
    for i in range(R_RAND):
        rnd = {n: torch.randn(p.shape, generator=gen, dtype=torch.float64).to(dev) for n, p in params.items()}
        rec["dirs"][f"rand{i}_scaled"] = read(scaled(rnd), ALPHAS19)
    shutil.rmtree(work, ignore_errors=True)
    return rec


HESS_EPS = (0.25, 0.5)           # source: step 20 design review 2026-12-22: finite-difference step as a fraction of |d_1|, the second the check
LANCZOS_IT = 60                  # source: step 20 design review 2026-12-22 (60 iterations, residual estimate as the convergence read)
TOP_K = 5                        # source: step 20 design


def lanczos(hv, n, dev, it_max=LANCZOS_IT, k=TOP_K, seed=20):
    """top-k eigenpairs of the symmetric operator hv (flat float64 vectors of length n) by Lanczos with full
    reorthogonalization from a seeded random start: (eigenvalues descending, Ritz vectors, top-k after each iteration,
    the residual estimates beta_m |s_m,i| / |theta_i|); the basis stays on dev in float64"""
    unit = lambda v: v / v.norm()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    Q, al, be, hist = [unit(torch.randn(n, generator=gen, dtype=torch.float64).to(dev))], [], [], []
    b = 0.0
    for it in range(it_max):
        z = hv(Q[-1])
        al.append(float(Q[-1] @ z))
        for _ in range(2):
            for qq in Q:
                z = z - (qq @ z) * qq
        T = np.diag(al) + np.diag(be, 1) + np.diag(be, -1)
        hist.append(sorted(np.linalg.eigvalsh(T).tolist(), reverse=True)[:k])
        b = float(z.norm())
        if b < 1e-12 or it == it_max - 1:
            break
        be.append(b); Q.append(z / b)
    T = np.diag(al) + np.diag(be[:len(al) - 1], 1) + np.diag(be[:len(al) - 1], -1)
    ev, V = np.linalg.eigh(T)
    order = np.argsort(ev)[::-1][:k]
    Qm = torch.stack(Q[:len(al)], 1)
    res = [float(b * abs(V[-1, j]) / max(abs(ev[j]), 1e-300)) for j in order]
    return [float(ev[j]) for j in order], [Qm @ torch.from_numpy(V[:, j]).to(dev) for j in order], hist, res


def hess(rd):
    """step 20 (analysis/ft_edge/step20_design.txt, revision 2): at the step-1 checkpoint, the full-batch training
    L_MSE (mean r^2, standardized, as step 19's mse; the L2 penalty's 2 lambda I, lambda 1e-8, left out) and two
    operators: H by central differences of the full-batch gradient, Hv = (g(theta + e v) - g(theta - e v)) / 2e, and
    the Gauss-Newton G v = (2/D) J^T (J v), J v by central differences of the per-event outputs, then one backward.
    Each operator: Lanczos top-k, Ritz residual estimates and true residuals, each Ritz vector's squared share per group
    (blocks, embedding, head mean/sigma rows, muon/adamw), the top-k span's shares of g, d_1, u (u = step 19's -g
    rescaled per optimizer kind to |d_1|), the Rayleigh quotients of g, d_1, u. Checks: v^T H v against the loss's
    central second difference along v at the same e, H at e = HESS_EPS[1] |d_1|, and the gradient's noise floor (two
    evaluations at theta)."""
    import shutil
    work = os.path.join(os.path.dirname(rd), "zz_h8_" + os.path.basename(rd))
    shutil.rmtree(work, ignore_errors=True)
    exp, cfg, D = build(rd, work)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    assert not any((isinstance(m, torch.nn.Dropout) and m.p > 0) or (getattr(m, "_dropout_prob", 0) or 0) > 0
                   for m in exp.model.modules()), "a dropout layer"
    model = exp.model
    M = masks(model)
    g1 = glob.glob(os.path.join(rd, "models", "model_run*_step1.pt*")); g2 = glob.glob(os.path.join(rd, "models", "model_run*_step2.pt*"))
    assert len(g1) == 1 and len(g2) == 1, (g1, g2)
    ck1, ck2 = load(g1[0]), load(g2[0])
    dev = next(model.parameters()).device
    base = {k: v.to(dev) for k, v in ck1.get("model_live", ck1["model"]).items()}
    nxt = ck2.get("model_live", ck2["model"])
    model.load_state_dict(base)
    params = dict(model.named_parameters())
    names = list(params)
    sizes = [params[n].numel() for n in names]
    flat = lambda t: torch.cat([t[n].reshape(-1).double().to(dev) for n in names])

    def unflat(v):
        out, i = {}, 0
        for n, k in zip(names, sizes):
            out[n] = v[i:i + k].view(params[n].shape); i += k
        return out
    mvec = {g: flat({n: (m[n] if n in m else torch.zeros(params[n].shape, dtype=torch.bool)).to(dev) for n in names}).bool()
            for g, m in M.items()}
    theta = flat({n: base[n] for n in names})
    y_ref = []

    def put(v):
        with torch.no_grad():
            for n, x in unflat(theta + v).items():
                params[n].copy_(x.to(params[n].dtype))

    def passes(v, w=None, grad=True):
        """at theta + v: (L_MSE, per-event outputs, gradient); the gradient of sum(f * w) with w (per-event weights),
        else of sum r^2 / D: one backward per batch, the MSE only (design review: not evaluate's five); grad=False a
        forward only (no backward, gradient None)"""
        if not grad:
            put(v)
            f_all, L, n_ev, b = [], 0.0, 0, 0
            with torch.no_grad():
                for data in exp.train_eval_loader:
                    y_pred, y, _, _, _ = exp._forward_lloca(data)
                    f = y_pred.flatten(1).mean(1); r = f - y.flatten(1).mean(1)
                    assert torch.equal(y_ref[b], y), "the training loader's event order changed between passes"
                    L += float((r ** 2).double().sum()); f_all.append(f.double()); n_ev += len(r); b += 1
            assert n_ev == D, (n_ev, D)
            return L / n_ev, torch.cat(f_all), None
        put(v)
        acc = torch.zeros_like(theta); f_all, L, n_ev, b = [], 0.0, 0, 0
        for data in exp.train_eval_loader:
            y_pred, y, _, _, _ = exp._forward_lloca(data)
            f = y_pred.flatten(1).mean(1); r = f - y.flatten(1).mean(1)
            if len(y_ref) <= b:
                y_ref.append(y.detach().clone())
            assert torch.equal(y_ref[b], y.detach()), "the training loader's event order changed between passes"
            L += float((r.detach() ** 2).double().sum()); f_all.append(f.detach().double()); n_ev += len(r)
            obj = (r ** 2).sum() if w is None else (f * w[n_ev - len(r):n_ev].to(f.dtype)).sum()
            gr = torch.autograd.grad(obj, [params[n] for n in names], allow_unused=True)
            acc += torch.cat([(x if x is not None else torch.zeros_like(params[n])).reshape(-1).double() for n, x in zip(names, gr)])
            b += 1
        assert n_ev == D, (n_ev, D)
        return L / n_ev, torch.cat(f_all), acc / (n_ev if w is None else 1.0)

    zero = torch.zeros_like(theta)
    L0, f0, g = passes(zero)
    _, _, g_again = passes(zero)
    d1 = flat({n: nxt[n].to(dev).double() - base[n].double() for n in names})
    e0 = HESS_EPS[0] * float(d1.norm())
    unit = lambda v: v / v.norm()

    def hv(v, e=e0):   # v a unit vector
        return (passes(e * v)[2] - passes(-e * v)[2]) / (2 * e)

    def gv(v, e=e0):   # (2/D) J^T J v
        jv = (passes(e * v, grad=False)[1] - passes(-e * v, grad=False)[1]) / (2 * e)
        return 2.0 / D * passes(zero, jv)[2]
    u = torch.zeros_like(theta)
    for k in ("muon", "adamw"):
        mk = mvec[k]
        u[mk] = -g[mk] * (d1[mk].norm() / g[mk].norm().clamp_min(1e-300))
    dirs = {"g": unit(g), "d1": unit(d1), "u": unit(u)}
    rec = {"run_dir": os.path.relpath(rd, ROOT), "D": D, "heterosc_mu_only": bool(cfg.training.get("heterosc_mu_only", False)),
           "n_params": int(theta.numel()), "mse_1": L0, "grad_norm": float(g.norm()), "d1_norm": float(d1.norm()), "eps": e0,
           "grad_noise": float((g - g_again).norm() / g.norm()),
           "hv_floor": float((g - g_again).norm() / (HESS_EPS[0] * float(d1.norm()))),   # |Hv| below this is the gradient's noise
           "grad_norm_kind": {k: float(g[mvec[k]].norm()) for k in ("muon", "adamw")}}
    chk = {}
    for k, v in dirs.items():
        hvv = hv(v)
        second = (passes(e0 * v, grad=False)[0] - 2 * L0 + passes(-e0 * v, grad=False)[0]) / e0 ** 2
        chk[k] = {"rq_H": float(v @ hvv), "second_diff": second, "rq_H_eps2": float(v @ hv(v, HESS_EPS[1] * float(d1.norm()))),
                  "rq_G": float(v @ gv(v))}
    rec["rq"] = chk
    for name, op in (("H", hv), ("G", gv)):
        ev, ritz, hist, res = lanczos(op, theta.numel(), dev)
        P = torch.stack(ritz, 1)
        rec[name] = {"lambda": ev, "lambda_hist": hist, "res_est": res,
                     "resid": [float((op(r) - e * r).norm() / max(abs(e), 1e-300)) for r, e in zip(ritz, ev)],
                     "groups": [{gn: float((r[mk] ** 2).sum()) for gn, mk in mvec.items() if gn != "all"} for r in ritz],
                     "top_share": {k: float(((P.T @ v) ** 2).sum()) for k, v in dirs.items()},
                     "top1_cos": {k: float(ritz[0] @ v) for k, v in dirs.items()}}
    put(zero)
    shutil.rmtree(work, ignore_errors=True)
    return rec


if __name__ == "__main__":
    if sys.argv[1:2] == ["--hess"]:   # step 20's Hessian read (analysis/ft_edge/step20_design.txt)
        for arg in sys.argv[2:]:
            try:
                print("H20 " + json.dumps(hess(os.path.join(ROOT, arg))), flush=True)
            except Exception as ex:
                print("H20 " + json.dumps({"run_dir": arg, "error": f"{type(ex).__name__}: {ex}"}), flush=True)
        sys.exit()
    if sys.argv[1:2] == ["--step1"]:   # step 19's replay read (analysis/ft_edge/step19_design.txt, revision 2)
        for arg in sys.argv[2:]:
            try:
                print("H19 " + json.dumps(step1(os.path.join(ROOT, arg))), flush=True)
            except Exception as ex:
                print("H19 " + json.dumps({"run_dir": arg, "error": f"{type(ex).__name__}: {ex}"}), flush=True)
        sys.exit()
    for arg in sys.argv[1:]:
        rd = os.path.join(ROOT, arg)
        try:
            print("H8 " + json.dumps(run_one(rd)), flush=True)
        except Exception as ex:      # one run's failure is listed, never stops the others
            print("H8 " + json.dumps({"run_dir": arg, "error": f"{type(ex).__name__}: {ex}"}), flush=True)
