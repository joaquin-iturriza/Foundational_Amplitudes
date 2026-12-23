"""ft_edge step 22 Part C (design analysis/ft_edge/step22_design.txt revisions 4-5): one step-21 run continued from its
kept step-23320 checkpoint (model, optimizer, scheduler) to step 34000 in a new run dir, with checkpoints every 1068
steps and the adjacent pairs (24388, 24389), (28660, 28661), (33000, 33001); then the trajectory read of those steps.
    python analysis/ft_edge/cont_run.py <step-21 run dir> <new run dir> [--lr-mult M] [--head-scale H] [--dtype float64] [--start 3540]
    (job_cont.sh, a GPU job on the site). --start 3540 (step 27, step27_design.txt): from that kept checkpoint in place of 23320, which every "23320" below then stands for. The options are step 24's (step24_design.txt), kept in <new>/cont_opts.json: M times
    every group's lr for the rest of the schedule, written into the copied checkpoint; H the lr factor of the output layer's
    mean row (fine_tune.head_lr_scale); the continuation, and its read, in float64.
1. prepare: <new>/config.yaml, data_stats.json, particle_tokenizer.json, lap_pe_basis.npz copied from the step-21 run,
   <new>/models/model_run0.pt the step-23320 checkpoint (warm_start_idx 0 reads it); the step-21 dir is only read.
2. gate (revision 5, before any step; exit 3 on a failure): the experiment built as run.py builds the resumed run, save
   off: (a) seed, data.train_draw, data.train_subsample, data.processes_file as the original's (experiment._train_rows
   draws the rows from these alone); (b) every model tensor bit-identical to the checkpoint's after setup (no
   fine-tune start applied again: init_model would load fine_tune.pretrained_path over the warm start, _init_ewc refit
   the linear probe); (c) the end and the save steps at absolute 34000 and GRID; (d) the scheduler's last_epoch 23320
   and the optimizer's lr the stored one, the next step's lr within 1e-3 of it (no warmup or cycle restart);
   (e) the new dir a ftedge_s22_cont_* dir, not the original; and the val median of the loaded model within 1e-3 of the
   original's trajectory.json at 23320 (data, statistics and tokenizer as the original's: Part A's proxy rule).
3. run.py on the new dir: 10680 more steps, its HETEROSC sigma stage and val_loss_no_reg selection as every run's
   (training.resume_seed_best: the selection starts from the step-23320 checkpoint's validation).
4. the step checkpoints renamed to absolute steps and kept gzipped in <new>/read/models (with the 23320 start), and
   trajectory.py on <new>/read (the original's config.yaml: theta_0, the parent and the CKA reference as the original's)
   -> <new>/trajectory.json."""
import argparse, glob, gzip, json, os, re, shutil, subprocess, sys

START, END = 23320, 34000
GRID = sorted({START + 1068 * j for j in range(1, 11)} | {24389, 28661, 33000, 33001})   # source: the design (rev. 4)
GRIDS = {23320: GRID, 3540: sorted({5164, 7528, 10972, 15996, 23320} | set(GRID))}   # step27_design.txt: step 21's kept steps, then the same grid
COPY = ("config.yaml", "data_stats.json", "particle_tokenizer.json", "lap_pe_basis.npz")
NEW_DIR = re.compile(r"/ftedge_s2[247]_cont_")
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def set_start(k):
    """the checkpoint the continuation starts from, and the steps it saves"""
    global START, GRID
    START, GRID = k, GRIDS[k]


def opts(new):
    """step 24's options of this continuation; a directory without the file is a plain one (step 22)"""
    p = os.path.join(new, "cont_opts.json")
    return json.load(open(p)) if os.path.exists(p) else {"lr_mult": 1.0, "head_scale": 1.0, "dtype": "float32"}


def scale_lr(ck, m):
    """every group's lr times m, its weight decay over m, in a checkpoint dict: the schedule multiplies base_lrs, the first step takes _last_lr"""
    for g in ck["optimizer"]["param_groups"]:
        for k in ("lr", "initial_lr"):
            if k in g:
                g[k] *= m
        if "weight_decay" in g:   # Muon and AdamW decay by lr x wd a step: that product stays the control's
            g["weight_decay"] /= m
    for k in ("base_lrs", "_last_lr"):
        ck["scheduler"][k] = [x * m for x in ck["scheduler"][k]]
    return ck


def overrides(new, stepdir):
    """the dotlist that makes the copied config the continuation; each key's reason in its comment"""
    o = opts(new)
    return [f"run_dir={new}", f"run_name={os.path.basename(new)}", f"exp_name={os.path.basename(os.path.dirname(new))}",
            "warm_start_idx=0",                           # model, optimizer, scheduler from models/model_run0.pt
            f"training.iterations={END - START}",         # the loop counts from 0: END - START more steps end at 34000
            f"training.increment_steps={END}",            # the cosine's T_max and warmup as the original's (34000, 3400)
            "training.is_dyhpo_run=false",                # a DyHPO resume starts a fresh cycle (_init_scheduler skips the load)
            "training.resume_seed_best=true",             # the selection starts from the resumed checkpoint's validation
            "training.save_model_at_steps=[" + ",".join(str(k - START) for k in GRID) + "]",   # loop steps; renamed after
            f"training.save_model_at_steps_dir={stepdir}",
            f"training.result_path={new}/result.json",    # never the step-21 trial's sweep result file
            "fine_tune.pretrained_path=null",             # init_model loads it over the warm start (gate b)
            "fine_tune.linear_probe=false",               # _init_ewc refits the mu row on a fine-tune (gate b)
            *([f"fine_tune.head_lr_scale={o['head_scale']!r}"] if o["head_scale"] != 1 else []),
            *([f"training.dtype={o['dtype']}"] if o["dtype"] != "float32" else [])]


def prepare(orig, new, o=None):
    assert os.path.abspath(new) != os.path.abspath(orig) and NEW_DIR.search(new), (orig, new)
    assert not os.path.exists(new), f"{new} exists: a rerun takes a new trial index"
    os.makedirs(os.path.join(new, "models"))
    for f in COPY:
        if os.path.exists(os.path.join(orig, f)):
            shutil.copyfile(os.path.join(orig, f), os.path.join(new, f))
    with gzip.open(os.path.join(orig, "models", f"model_run0_step{START}.pt.gz"), "rb") as fi, \
            open(os.path.join(new, "models", "model_run0.pt"), "wb") as fo:
        shutil.copyfileobj(fi, fo)
    if o:
        json.dump(o, open(os.path.join(new, "cont_opts.json"), "w"))
        if o["lr_mult"] != 1:
            import torch
            p = os.path.join(new, "models", "model_run0.pt")
            torch.save(scale_lr(torch.load(p, map_location="cpu", weights_only=False), o["lr_mult"]), p)


def resumed_cfg(new, stepdir, save=True):
    from omegaconf import OmegaConf
    cfg = OmegaConf.merge(OmegaConf.load(os.path.join(new, "config.yaml")), OmegaConf.from_dotlist(overrides(new, stepdir)))
    OmegaConf.set_struct(cfg, False)
    cfg.save, cfg.use_mlflow, cfg.plot = save, False, False
    return cfg


def gate_cfg(orig_cfg, cfg):
    """(a), (c), (e) on the configs: a list of failures"""
    bad = []
    for k in ("seed", "data.train_draw", "data.train_subsample", "data.processes_file"):
        a, b = (_get(c, k) for c in (orig_cfg, cfg))
        if a != b:
            bad.append(f"(a) {k}: {a} -> {b}")
    t = cfg.training
    if START + int(t.iterations) != END or int(t.increment_steps) != END:
        bad.append(f"(c) end {START} + {t.iterations}, T_max {t.increment_steps}")
    if sorted(START + int(k) for k in t.save_model_at_steps) != GRID:
        bad.append(f"(c) save steps {list(t.save_model_at_steps)}")
    if not NEW_DIR.search(str(cfg.run_dir)) or str(cfg.run_dir) == str(orig_cfg.run_dir):
        bad.append(f"(e) run_dir {cfg.run_dir}")
    return bad


def _get(c, k):
    for p in k.split("."):
        c = c.get(p) if c is not None else None
    return c


def gate_decay(exp, ck0, m):
    """step 24: lr x weight decay of every group as in the original checkpoint, and its lr m times the original's"""
    g0, g1 = ck0["optimizer"]["param_groups"], exp.optimizer.param_groups
    bad = [i for i, (a, b) in enumerate(zip(g0, g1))
           if abs(b["lr"] - m * a["lr"]) > 1e-9 * m * a["lr"] or abs(b["lr"] * b["weight_decay"] - a["lr"] * a["weight_decay"]) > 1e-9 * a["lr"] * a["weight_decay"]]
    return [f"(f) groups {bad} of {len(g0)}/{len(g1)}: lr or lr x weight decay not as set"] if bad or len(g0) != len(g1) else []


def gate_state(exp, ck):
    """(b), (d) on the built experiment against the checkpoint dict: a list of failures"""
    import torch
    bad = []
    live = ck.get("model_live", ck["model"])
    st = exp.model.state_dict()
    diff = [k for k in live if k not in st or not torch.equal(st[k].cpu(), live[k].cpu().to(st[k].dtype))]
    if diff or set(st) != set(live):
        bad.append(f"(b) {len(diff)} tensors differ from the checkpoint, e.g. {diff[:3]}")
    s = exp.scheduler
    lr_ck = [float(x) for x in ck["scheduler"]["_last_lr"]]
    lr = [float(g["lr"]) for g in exp.optimizer.param_groups]
    if s.last_epoch != ck["scheduler"]["last_epoch"] or s.last_epoch != START:
        bad.append(f"(d) last_epoch {s.last_epoch}, stored {ck['scheduler']['last_epoch']}")
    if lr != lr_ck:
        bad.append(f"(d) lr {lr}, stored {lr_ck}")
    nxt = [b * f(START + 1) for b, f in zip(s.base_lrs, s.lr_lambdas)]
    if any(abs(n / l - 1) > 1e-3 for n, l in zip(nxt, lr_ck) if l):
        bad.append(f"(d) next lr {nxt} against {lr_ck}: the schedule restarted")
    return bad


def gate(orig, new, stepdir):
    import numpy as np, torch
    from omegaconf import OmegaConf
    sys.path.insert(0, R); sys.path.insert(0, os.path.join(R, "analysis", "ft_edge"))
    import trajectory as TJ
    from experiment import AmplitudeExperiment
    cfg = resumed_cfg(new, stepdir, save=False)    # save off: the gate's build writes nothing
    bad = gate_cfg(OmegaConf.load(os.path.join(orig, "config.yaml")), cfg)
    torch.set_default_dtype(getattr(torch, opts(new)["dtype"]))
    exp = AmplitudeExperiment(cfg)
    exp._init(); exp.init_physics(); exp.init_geometric_algebra(); exp.init_data(); exp._init_dataloader()
    exp.init_model(); exp._init_loss(); exp._init_regularization(); exp._init_ewc(); exp._init_optimizer(); exp._init_scheduler()
    ck = TJ.load(os.path.join(new, "models", "model_run0.pt"))
    bad += gate_state(exp, ck)
    bad += gate_decay(exp, TJ.load(os.path.join(orig, "models", f"model_run0_step{START}.pt.gz")), opts(new)["lr_mult"])
    exp.model.eval()
    z, y, _, _ = TJ.forward(exp, exp.val_loader, TJ.N_VAL, False)
    med = float(np.median(np.abs((z - y) * float(np.asarray(exp.prepd_std[0]).ravel()[0]))))
    ref = {r["step"]: r["val"]["med_r"] for r in json.load(open(os.path.join(orig, "trajectory.json")))["steps"] if "val" in r}.get(START)
    if ref is None or abs(med / ref - 1) > 1e-3:
        bad.append(f"val median {med} against the original's {ref} at {START}")
    print("CONT_GATE " + json.dumps({"orig": orig, "new": new, "val_med_r": med, "orig_val_med_r": ref, "failures": bad}), flush=True)
    return bad


def keep_and_read(orig, new, stepdir):
    rd = os.path.join(new, "read"); os.makedirs(os.path.join(rd, "models"))
    if opts(new)["dtype"] == "float32":
        shutil.copyfile(os.path.join(orig, "config.yaml"), os.path.join(rd, "config.yaml"))
    else:   # trajectory.build follows the config's dtype
        from omegaconf import OmegaConf
        cfg = OmegaConf.load(os.path.join(orig, "config.yaml"))
        OmegaConf.update(cfg, "training.dtype", opts(new)["dtype"], force_add=True)
        OmegaConf.save(cfg, os.path.join(rd, "config.yaml"))
    shutil.copyfile(os.path.join(orig, "models", f"model_run0_step{START}.pt.gz"),
                    os.path.join(rd, "models", f"model_run0_step{START}.pt.gz"))
    for f in glob.glob(os.path.join(stepdir, "model_run1_step*.pt")):
        k = START + int(re.search(r"_step(\d+)\.pt", f).group(1))
        with open(f, "rb") as fi, gzip.open(os.path.join(rd, "models", f"model_run1_step{k}.pt.gz"), "wb", compresslevel=9) as fo:
            shutil.copyfileobj(fi, fo)
    # the reader's best read and interp line end at it; the continuation saves model_run0_best (its run_idx), not run1
    # (FA-ccin2p3-b921ee43: the run1 glob copied nothing for all 18 continuations)
    best = glob.glob(os.path.join(new, "models", "model_run*_best.pt*"))
    assert len(best) <= 1, f"{new}/models: best checkpoints {best}"
    if best:
        shutil.copyfile(best[0], os.path.join(rd, "models", os.path.basename(best[0])))
    else:   # a continuation that never beat its seeded 23320 validation (resume_seed_best) saves none: read it anyway
        print(f"KEEP_NO_BEST {new}: the read has no best and no interp line", flush=True)
    return subprocess.run([sys.executable, os.path.join(R, "analysis/ft_edge/trajectory.py"), rd,
                           "--out", os.path.join(new, "trajectory.json")]).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("orig"); ap.add_argument("new")
    ap.add_argument("--lr-mult", type=float, default=1.0)
    ap.add_argument("--head-scale", type=float, default=1.0)
    ap.add_argument("--start", type=int, choices=sorted(GRIDS), default=START)
    ap.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    a = ap.parse_args()
    gate_only, orig, new = a.gate, os.path.abspath(a.orig), os.path.abspath(a.new)
    set_start(opts(new).get("start", START) if gate_only else a.start)   # the gate's own process reads it from cont_opts.json
    stepdir = os.environ.get("CONT_STEPDIR") or os.path.join(new, "zz_steps")
    if gate_only:
        sys.exit(3 if gate(orig, new, stepdir) else 0)
    prepare(orig, new, {"lr_mult": a.lr_mult, "head_scale": a.head_scale, "dtype": a.dtype, "start": a.start})
    # the gate in its own process: its build (pools, model) is freed before run.py builds the same again
    if subprocess.run([sys.executable, os.path.abspath(__file__), "--gate", orig, new]).returncode:
        sys.exit(3)
    cmd = [sys.executable, os.path.join(R, "run.py"), "--config-path", new, "--config-name", "config",
           "hydra.output_subdir=null", "hydra.run.dir=.", "hydra/job_logging=none", "hydra/hydra_logging=none"]
    cmd += ["++" + o for o in overrides(new, stepdir)]
    print("CONT_CMD " + " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd=R).returncode
    trc = keep_and_read(orig, new, stepdir)   # a run that blew up is still read on what it saved
    sys.exit(rc or trc)


if __name__ == "__main__":
    main()
