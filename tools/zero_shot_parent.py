"""Real zero-shot of a pretraining on a process it has no data of, built from the PRETRAINING's own config (model,
data flags, particle order, causal mask), with only the recipe swapped for the probe's. tools/zero_shot_ft.py takes
the probe's config from a ladder fine-tune, whose model block is the plain one, so it cannot score a pretraining
with model.net.causal_mask (and needs a fine-tune cell per probe; the multiplicity probes W+4g, Z+4g, Z+5g have none
from rung 9).

The parent's prediction in log|M|^2: mu_c + sigma_c h, with h its standardized output and (mu_c, sigma_c) from its
data_stats.json: data.affine_multiplicity_std, mu_N = a + b N at the probe's particle count N (the paper draft's
mu_n = a + n b, Sec. "Extrapolating to more legs"); data.shared_standardization, the pooled (mu, sigma); a
per-process parent has no prediction for a new process (only val_loss_affine). The truth: the probe's log|M|^2,
mu_p + sigma_p z, with the probe's own statistics fitted on its train split (fine_tune.target_stats=own; a
representation only, inverted exactly). Scored on the probe's validation split (--split test: its test split, a pool no
run selected a checkpoint on; the first --eval-subsample rows of either). Prints one ZERO_SHOT JSON line
and one ZERO_SHOT_HIST line per probe. Needs a GPU.
--twins: a JSON {probe: training process} for a per-process parent: a probe that relabels a training process is scored
in log|M|^2 with that process's statistics (prepd_mean/std at its index in the parent's recipe), parent_stats "twin".
--save-dir: per probe <probe>.npz with the truth t, the affine-mapped prediction q_aff, q_own (the output in the probe's
own standardized units) and, when there is one, the prediction q, all in log|M|^2 on the scored split (--split; the Delta plots and per-process MSEs are built from these).
Physics check (tools/pool_physics.py): before a probe is scored, its pool's physics block (model with restriction, MB,
ymb, MT, ymt, WT, WZ, WW, WH as its backend read them, coupling-order clause, order vector, alpha_s rule) and the b's
particle-table row are compared with the parent's training catalog (data.processes_file): its entry for the same
process, else the catalog-wide values. A difference refuses the probe (a ZERO_SHOT line with error "physics mismatch:
...", one PHYSICS_CHECK line with the details) unless --allow-physics-mismatch "<reason>" (or the environment variable
ZS_ALLOW_PHYSICS_MISMATCH) is given; the reason goes into the ZERO_SHOT record and the probe's .npz (physics_check).
The parent's checkpoint is read from disk once per call: both loads of every probe's build (init_model's
fine-tune load and load_best_weights) take a copy of that one read's containers, its tensors shared (cached_parent_loads), so every probe
starts from the same tensors as before; s_stages in each ZERO_SHOT record gives the seconds of each stage.
The model's backbone is built once per call (--build once): later probes build their data and the model's
probe-dependent parts around it and skip init_model's checkpoint load, which load_best_weights overwrites anyway.
    python tools/zero_shot_parent.py --parent <pretraining run dir> [--twins J] [--save-dir D]
        [--allow-physics-mismatch "<reason>"] <probe recipe.yaml> [...]
"""
import argparse, copy, json, os, sys, tempfile, time
import atexit, shutil

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import siteconf  # noqa: E402
from base_experiment import clear_start_only  # noqa: E402
import pool_physics  # noqa: E402
from rebuild_run import _build, cached_parent_loads, load_best_weights, scored_split  # noqa: E402
from multiplicity_extrap import parent_target_standardization  # noqa: E402
from preprocessing import unresolved_amp_trafos  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--parent", required=True, help="pretraining run dir (config.yaml, data_stats.json, models/)")
ap.add_argument("--train-subsample", type=int, default=10000,
                help="probe train events read for its own target statistics (a representation, inverted exactly)")
ap.add_argument("--twins", default=None, help="JSON {probe: training process it relabels} (per-process parent)")
ap.add_argument("--save-dir", default=None, help="write <probe>.npz (t, q_aff, q) here")
ap.add_argument("--eval-subsample", type=int, default=2000, help="held-out events per probe (the first rows of --split)")
ap.add_argument("--split", choices=("val", "test"), default="val",
                help="the probe pool's role scored: val (default, every read so far) or test (for a process the parent "
                     "trained on, its val pool was the parent's checkpoint-selection pool)")
ap.add_argument("--window-names", action="store_true",
                help="save <probe>_<lo>-<hi>GeV.npz (the recipe's sqrt(s) window), for a probe set with several windows of one process")
ap.add_argument("--signed-magnitude", action="store_true",
                help="a probe whose target changes sign is scored on log|M| (data.signed_abslog: the 'abslog' transform), "
                     "the magnitude a log|M|^2 model predicts; its sign, which such a model has no output for, is not scored")
ap.add_argument("--allow-physics-mismatch", default=os.environ.get(pool_physics.ALLOW_ENV) or None, metavar="REASON",
                help="score a probe whose pool's physics differs from the parent's training catalog; the reason is saved")
ap.add_argument("--build", choices=("once", "cached", "load"), default=os.environ.get("ZS_BUILD", "once"),
                help="once (default): the parent's config parsed once and its model's backbone built once, each probe "
                     "building only its data and the probe-dependent parts of the model around it (rebuild_run._adopt_net); "
                     "cached: config parsed once, the whole experiment and the parent's checkpoint load per probe; load: "
                     "the config re-read per probe too (the original path). cached and load kept for A/B")
ap.add_argument("--workers", type=int, default=int(os.environ.get("ZS_WORKERS", "1")),
                help="probes scored in parallel by this many processes, sharing the GPU (0: one per two CPUs of the "
                     "job, at most 8 and at most one per probe). Default 1: in the A/B FA-ccin2p3-bfec5501 (V100, 62 H1 "
                     "probes) 4 spawned workers took 155 s against 44 s for one, each worker paying its own start-up")
ap.add_argument("--lap-pe", default=None, metavar="FILES",
                help="comma-separated Laplacian PE tables of the parent's training node kind (evaluate_daniels_catalog/"
                     "lap_pe_table.py), for a parent trained before runs recorded their basis (lap_pe_basis.npz): its "
                     "degenerate eigenspaces then take that basis on any CPU (extrap_explain step 5). A parent with "
                     "a recorded basis needs none; a legacy diagram parent without it is refused")
ap.add_argument("--layer-means", choices=("events", "process"), default=None,
                help="also save emb: each event's mean token of the transformer input and of every block output, "
                     "(n, blocks+1, C) per event or its mean over the events (blocks+1, C) (extrap_explain)")
ap.add_argument("--own-stats", action="store_true",
                help="--layer-means process on a list other than the parent's training list (its frozen per-process "
                     "transforms do not apply): the list's own target statistics, head not mapped (tokens only)")
ap.add_argument("--reshift-mass-scheme", action="store_true",
                help="score against the target a parent trained before tools/unshift_pools.py learned (data.reshift_mass_scheme)")
ap.add_argument("--diagrams-of", default=os.environ.get("ZS_DIAGRAMS_OF") or None, metavar="JSON",
                help="JSON {probe: process}: each probe read with that process's diagram sidecar (order features, "
                     "off-shellness masks, target monomial: mg5_pipeline_final.PROCESSES diagrams_of), pools unchanged "
                     "(plan catalog_case step 4: Daniel's pools read with the catalog_v4 twin's diagrams)")
ap.add_argument("recipes", nargs="+")
a = ap.parse_args()
if a.diagrams_of:
    import mg5_pipeline_final as _mgd
    for _p, _q in json.load(open(a.diagrams_of)).items():
        assert _p in _mgd.PROCESSES and _q in _mgd.PROCESSES, f"--diagrams-of: {_p} or {_q} not in the registry"
        _mgd.PROCESSES[_p]["diagrams_of"] = _q
assert a.layer_means is None or a.save_dir, "--layer-means needs --save-dir"
assert not a.own_stats or a.layer_means == "process", "--own-stats is for --layer-means process"
# --lap-pe goes into each probe's config (experiment._lap_pe_basis loads and checks it)


def _workers():
    if a.workers > 0:
        return min(a.workers, len(a.recipes))
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return max(1, min(8, cpus // 2, len(a.recipes)))


# the probes are independent: W processes, each this script with --workers 1 on every W-th recipe, share the GPU
# (spawned, not forked: a CUDA context does not survive a fork). Each record is one flushed line, so the children's
# lines do not interleave within a line; their order across probes is not kept. Exit 1 if any child failed.
W = _workers()
print(f"ZS_WORKERS {W} probes={len(a.recipes)} build={a.build}", flush=True)
if W > 1:
    import subprocess
    _rset = set(a.recipes)
    _opts = [x for x in sys.argv[1:] if x not in _rset]
    kids = [subprocess.Popen([sys.executable, os.path.abspath(__file__), *_opts, "--workers", "1", *a.recipes[w::W]])
            for w in range(W)]
    bad = [w for w, k in enumerate(kids) if k.wait() != 0]
    if bad:
        print(f"ZS_WORKERS failed workers {bad} of {W}", flush=True)
    sys.exit(1 if bad else 0)

parent = os.path.abspath(a.parent)
pstats = json.load(open(os.path.join(parent, "data_stats.json")))
ckpt = os.path.join(parent, "models", "model_run0_best.pt")
twins = json.load(open(a.twins)) if a.twins else {}
if twins:
    import yaml
    _pc = OmegaConf.load(os.path.join(parent, "config.yaml"))
    _pr = yaml.safe_load(open(siteconf._expand_str(str(_pc.data.processes_file))))
    _pr = _pr.get("processes", _pr) if isinstance(_pr, dict) else _pr
    parent_index = {p["name"]: i for i, p in enumerate(_pr)}   # the order prepd_mean/std follow (experiment recipe load)
    assert len(parent_index) == len(pstats["prepd_mean"]), "parent recipe and its data_stats disagree in length"
if a.save_dir:
    os.makedirs(a.save_dir, exist_ok=True)

_ckpt_cache = cached_parent_loads(os.path.join(parent, "models"))
# the parent's coupling-monomial source (its first log's commit placed with git, a subprocess), asked by every probe's
# frozen-stats check: one answer per run directory for the whole job
import functools  # noqa: E402
from experiment import AmplitudeExperiment as _AE  # noqa: E402
if os.environ.get("ZS_PARENT_COPY") != "deep":       # deep: the earlier path (asked per probe), kept for A/B
    _AE._infer_orders_source = classmethod(functools.lru_cache(maxsize=None)(_AE._infer_orders_source.__func__))
# the parent's training catalog, the reference of every probe's physics check (built once, from the entries' backends)
_pcfg = OmegaConf.load(os.path.join(parent, "config.yaml"))
_train_recipe = _pcfg.data.get("processes_file", None)
# the coupling monomials the parent was trained with (its frozen stats' record, else read off the run): a probe takes
# the same source, or its standardization is refused (_check_frozen_orders_source) and the order inputs could differ
_orders_src = (json.load(open(os.path.join(parent, "data_stats.json"))).get("target_physics_orders_source")
               or _AE._infer_orders_source(parent)[0])
# the parent's training pools are read where they are kept, not from a probe's AMP_FROZEN_DIR (a pool relabelled
# elsewhere: extrap_explain's N@H reads, whose reference otherwise held only the 8 entries linked there)
_fz = os.environ.pop("AMP_FROZEN_DIR", None)
physics_ref = (pool_physics.TrainingReference(siteconf._expand_str(str(_train_recipe)))
               if _train_recipe and str(_train_recipe) != "None" else None)
if _fz is not None:
    os.environ["AMP_FROZEN_DIR"] = _fz

# a role a probe has no pool of is read from one it has (rebuild_run.stand_in_split_set; EE4: the test pool only); the
# role its own target statistics came from is recorded (own_stats_role): q_own and val_loss_affine are in its units,
# t, q and mse_logm2_real do not depend on it
import datagen  # noqa: E402
from rebuild_run import recipe_role_counts, stand_in_role, stand_in_split_set  # noqa: E402
_ensure_split_set = datagen.ensure_split_set
# The parent's config parsed once: every probe swaps in its own recipe (data.source recipes), and the recipe path
# rewrites data.dataset and data.amp_orders from it (experiment._resolve_recipe_config, the first step of
# init_physics), so the parent's 1153-entry lists are dropped here instead of being re-wrapped per probe. Re-reading
# the YAML per probe was most of the 1.39 s build (cProfile FA-ccin2p3-6f8f6e98: OmegaConf.load 25.3 s of 55.9 s
# over 10 probes).
_parent_cfg_base = OmegaConf.to_container(_pcfg, resolve=False)
_parent_cfg_base["data"]["dataset"] = []
_parent_cfg_base["data"]["amp_orders"] = []

_shared = {}   # --build once: {"net": the parent's backbone, from the first probe built}


def _read(recipe):
    """Score one probe recipe (prints its ZERO_SHOT lines, writes its .npz)."""
    _t0 = time.perf_counter(); stages = {}
    recipe = os.path.abspath(siteconf._expand_str(recipe))
    _counts = recipe_role_counts(recipe)
    datagen.ensure_split_set = stand_in_split_set(_ensure_split_set, _counts, a.split)
    _roles = sorted({stand_in_role(_counts, n, "train", a.split)[0] for n in _counts})
    own_stats_role = _roles[0] if len(_roles) == 1 else _roles
    # the parent's config, from the one parse at start-up (--build cached) or re-read per probe (--build load, the
    # original path kept for A/B)
    cfg = (OmegaConf.load(os.path.join(parent, "config.yaml")) if a.build == "load"
           else OmegaConf.create(copy.deepcopy(_parent_cfg_base)))
    with open_dict(cfg):
        cfg.train = False; cfg.evaluate = False; cfg.plot = False; cfg.save = False
        cfg.use_mlflow = False; cfg.count_flops = False; cfg.ema = False
        cfg.log_module_names = False                  # base_experiment.init_model: no module-name listing per probe
        cfg.warm_start_idx = None
        cfg.training.validate_frac = 0; cfg.training.validate_every_n_steps = 1
        cfg.run_dir = tempfile.mkdtemp(prefix="zeroshot_", dir=os.environ["SCRATCH"])
        atexit.register(shutil.rmtree, cfg.run_dir, True)  # a scratch run dir: nothing reads it after the process
        cfg.data.source = "recipes"
        cfg.data.processes_file = recipe
        cfg.data.orders_from_diagrams = str(_orders_src) == "diagrams_highest_alphas"
        cfg.data.train_subsample = a.train_subsample
        cfg.data.memmap = False                      # one probe fits in memory; a memmap would build a cache per probe
        # the held-out val events per probe: 2000 unless --eval-subsample says otherwise, whatever the parent's own cap (hp58's
        # was 2000, the scale every held-out number so far was read at; a short design run validates on 200)
        cfg.data.eval_subsample = a.eval_subsample
        if a.signed_magnitude:
            cfg.data.signed_abslog = True
        if os.environ.get("ZS_ORDER_FEATURES"):   # JSON {probe: order vector}: the order features only (experiment._order_row)
            cfg.data.order_feature_override = json.loads(os.environ["ZS_ORDER_FEATURES"])
        if a.reshift_mass_scheme:
            cfg.data.reshift_mass_scheme = True
        if a.lap_pe:   # a legacy diagram parent read in the basis of its training node kind
            cfg.model.lap_pe_tables = [os.path.expandvars(f) for f in a.lap_pe.split(",")]
            cfg.model.lap_pe_legacy_parent = True
        # a het run's sigma_stage/config.yaml written before run.py kept the unresolved base carries the main run's
        # resolved representative ('signedlog:<s>'), which resolve_amp_trafos would pass through to every probe
        cfg.data.amp_trafos = unresolved_amp_trafos(cfg.data.amp_trafos)
        # the probe's own target statistics (one process: no pooled or affine fit)
        cfg.data.shared_standardization = False
        cfg.data.affine_multiplicity_std = False
        cfg.fine_tune.pretrained_path = ckpt
        # --layer-means process reads tokens only (many processes: no one own standardization to map the head to)
        cfg.fine_tune.target_stats = "parent" if a.layer_means == "process" and not a.own_stats else "own"
        if a.own_stats:   # tokens only: the head is never read, and its map needs one standardization per side
            cfg.fine_tune.map_head = False
        if not torch.cuda.is_available():   # the dense CPU attention mask is (tokens)^2: keep a batch small
            cfg.evaluation.batchsize = min(int(cfg.evaluation.batchsize), 256)
        cfg.fine_tune.offshell_stats = "parent"
        clear_start_only(cfg.fine_tune)   # the parent's own scored model, as it was read
    # --build once: the backbone of the first probe built is reused (a LoRA parent's injected modules: full build)
    net = _shared.get("net") if a.build == "once" and not cfg.fine_tune.get("lora", {}).get("enabled", False) else None
    try:
        exp = _build(cfg, None, None, None, net=net)  # init_model loads the parent's weights, as a fine-tune does
    except Exception as e:                            # a missing pool or sidecar on this site: listed, not dropped
        import traceback   # an OSError's repr drops its filename: name it and the raising frame
        where = traceback.extract_tb(e.__traceback__)[-1]
        print("ZERO_SHOT " + json.dumps({"recipe": recipe, "parent": parent, "error": repr(e)[:4000],
                                         "filename": getattr(e, "filename", None),
                                         "at": f"{where.filename}:{where.lineno} {where.name}"}), flush=True)
        return
    stages["build"] = time.perf_counter() - _t0; _t = time.perf_counter()
    if a.layer_means == "process":
        return _process_means(exp, recipe)
    assert len(exp.cfg.data.dataset) == 1, f"{recipe}: one probe process per recipe"
    # the physics check, before anything is scored
    _spec = exp._recipe_specs[0]
    loader, _pool, split_idx = scored_split(exp, a.split, _spec["name"])
    import mg5_pipeline_final as _mg
    physics_chk = pool_physics.check_probe(_spec["name"], _spec.get("physics"), _pool, physics_ref,
                                           cfg=_mg.PROCESSES.get(_spec["name"]) or _mg.PROCESSES[_spec["base"]])
    _ok = pool_physics.apply_allowance(physics_chk, a.allow_physics_mismatch)
    print("PHYSICS_CHECK " + json.dumps(physics_chk, default=str), flush=True)
    if not _ok:
        print("ZERO_SHOT " + json.dumps({"recipe": recipe, "parent": parent, "probe": _spec["name"],
                                         "error": "physics mismatch: " + pool_physics.summary(physics_chk)}), flush=True)
        return
    # the parent's recorded loss is its EMA weights' (docs/results.tex sec:ema-ckpt), so that is what is scored here,
    # as fine-tunes start from it since D63 (base_experiment._ckpt_scored_state)
    stages["physics_check"] = time.perf_counter() - _t; _t = time.perf_counter()
    ema_applied = load_best_weights(exp.model, parent)
    _shared.setdefault("net", exp.model.net)
    probe = str(exp.cfg.data.dataset[0])
    N = int(exp._proc_npart[0])
    exp.model.to(exp.device, dtype=exp.dtype).eval()
    exp.ema, exp.train_sampler = None, None
    exp.val_loss, exp.val_loss_no_reg, exp.val_mse = [], [], []
    exp.proc_val_losses, exp.proc_val_losses_no_reg = {}, {}
    exp._init_regularization()
    stages["weights"] = time.perf_counter() - _t; _t = time.perf_counter()
    emb, _hooks = [], []
    if a.layer_means:
        # per event, the mean over its tokens of the transformer's input (linear_in) and of each block's output; the
        # events' token ranges are the ptr the transformer is called with
        from models.transformer_lloca_mup import MuPTransformer
        tr_net = next(m for m in exp.model.modules() if isinstance(m, MuPTransformer))
        _cur = {}
        def _pre(mod, args, kwargs):
            _cur["ptr"], _cur["h"] = kwargs.get("ptr"), []
        def _out(mod, args, out):
            _cur["h"].append(out.reshape(-1, out.shape[-1]))
        _hooks = [tr_net.register_forward_pre_hook(_pre, with_kwargs=True), tr_net.linear_in.register_forward_hook(_out)]
        _hooks += [b.register_forward_hook(_out) for b in tr_net.blocks]
    with torch.no_grad():
        hs, zs, ss, lgs, sgs = [], [], [], [], []
        for data in loader:
            y_pred, y, _, sig, _ = exp._forward_lloca(data)
            hs.append(y_pred.reshape(-1).double().cpu()); zs.append(y.reshape(-1).double().cpu())
            if a.layer_means:
                ptr = _cur["ptr"].long().cpu()
                seg = torch.repeat_interleave(torch.arange(len(ptr) - 1), ptr[1:] - ptr[:-1])
                H = torch.stack(_cur["h"], 1).float().cpu()                      # (tokens, blocks+1, C)
                m = torch.zeros(len(ptr) - 1, *H.shape[1:]).index_add_(0, seg, H)
                emb.append(m / (ptr[1:] - ptr[:-1]).float()[:, None, None])
            if sig is not None:                       # HETEROSC: the per-event sigma, in the parent's standardized units
                ss.append(sig.reshape(-1).double().cpu())
            if getattr(exp, "_last_sign", None) is not None:   # a parent with a sign head: its logit, the true sign
                lg, sg = exp._last_sign
                lgs.append(lg.reshape(-1).double().cpu()); sgs.append(sg.reshape(-1).double().cpu())
    for _h in _hooks:
        _h.remove()
    h, z = torch.cat(hs).numpy(), torch.cat(zs).numpy()
    if a.layer_means:
        emb = torch.cat(emb).numpy()
        assert len(emb) == len(h), f"layer means of {len(emb)} events for {len(h)} predictions"
        emb = emb.astype(np.float16) if a.layer_means == "events" else emb.mean(0).astype(np.float32)
    stages["forward"] = time.perf_counter() - _t; _t = time.perf_counter()
    sig = torch.cat(ss).numpy() if ss else np.zeros(0)
    A = np.stack([np.ones_like(h), h], 1)
    coef = np.linalg.lstsq(A, z, rcond=None)[0]
    affine = float(np.mean((A @ coef - z) ** 2))
    tr = (exp._amp_trafos_pp or [exp.cfg.data.amp_trafos])[0]
    if not (str(tr[0]).startswith("log") or (a.signed_magnitude and str(tr[0]).startswith("abslog"))):
        # a signed probe (a one-loop finite part that changes sign) has no log|M|^2 target: listed, not dropped, and
        # the other probes of the call still scored
        print("ZERO_SHOT " + json.dumps({"recipe": recipe, "parent": parent, "probe": probe,
                                         "error": f"signed probe: transform {list(map(str, tr))}, no log|M|^2 target"}), flush=True)
        return
    mu_p, sd_p = float(exp.prepd_mean[0]), float(exp.prepd_std[0])
    t = mu_p + sd_p * z                                                   # the probe's log|M|^2 (abslog: log max(|M|^2, s))
    if pstats.get("affine_multiplicity") or pstats.get("shared_standardization"):
        # the statistics a fine-tune with fine_tune.target_stats=parent_shared standardizes the probe with
        (mu_c,), (sd_c,), kind = parent_target_standardization(pstats, [N])
    elif probe in twins:
        i = parent_index[twins[probe]]
        mu_c, sd_c, kind = float(pstats["prepd_mean"][i]), float(pstats["prepd_std"][i]), "twin"
    else:
        mu_c = sd_c = None; kind = "per_process"
    rec = {"probe": probe, "split": a.split, "n_particles": N, "recipe": recipe, "parent": parent, "ema_applied": ema_applied, "parent_stats": kind,
           "own_stats_role": own_stats_role,
           "n_val": int(len(z)),   # the events scored, of --split (key kept for the readers)
           "var_logm2": float(np.var(t)), "val_loss_affine": affine,
           "affine_ab": [float(c) for c in coef], "twin": twins.get(probe), "transform": str(tr[0]),
           "physics": pool_physics.record(physics_chk)}
    fb = exp._fg_fallback()
    if fb is not None:   # data.target_physics_fg: why this probe's target keeps F_R (None: its target is F_g)
        rec["target_physics_fg_fallback"] = fb.get(probe)
    # abslog: the truth is clipped at log s (s the probe's 1% quantile of |x| on its train split, data.signedlog_quantile),
    # the prediction is not; the share of val events at that floor is part of what the MSE means
    floor = np.log(float(str(tr[0]).split(":", 1)[1])) if str(tr[0]).startswith("abslog:") else None
    at_floor = (t <= floor + 1e-4 * max(1.0, abs(floor))) if floor is not None else np.zeros(len(t), bool)
    if floor is not None:
        rec.update({"abslog_floor": float(floor), "frac_at_floor": float(np.mean(at_floor))})
    # a sign-head parent on a sign-changing probe: the wrong-sign share, overall and on the events within a factor 10 of
    # zero (|x| below a tenth of the probe's median |x|, the truth clipped at the floor), as tools/signed_ab_score.py
    # metrics() defines them; on the scored split (--split), so a test-only pool (HD5) is read too
    sgn_p = sgn_t = np.zeros(0, np.int8)
    if floor is not None and lgs:
        sgn_p = np.where(torch.cat(lgs).numpy() > 0, 1, -1).astype(np.int8)
        sgn_t = np.where(torch.cat(sgs).numpy() > 0.5, 1, -1).astype(np.int8)
        near = t < np.log(np.median(np.exp(t)) / 10)
        wrong = sgn_p != sgn_t
        rec.update({"wrong_sign": float(np.mean(wrong)), "near_share": float(np.mean(near)),
                    "wrong_sign_near": float(np.mean(wrong[near])) if near.any() else None,
                    "neg_share": float(np.mean(sgn_t < 0))})
    if mu_c is not None:
        q = mu_c + sd_c * h                                               # the zero-shot log|M|^2
        mse = float(np.mean((q - t) ** 2))
        rec.update({"mu_c": mu_c, "sigma_c": sd_c, "mse_logm2_real": mse, "mse_over_var": mse / float(np.var(t)),
                    "bias": float(np.mean(q - t)), "mse_after_offset": float(np.var(q - t)),
                    "corr": float(np.corrcoef(q, t)[0, 1]), "spread_ratio": float(np.std(q) / np.std(t))})
        if len(sig) == len(q):                        # the sigma head's calibration on this probe: pulls in log|M|^2
            pull = (q - t) / (sd_c * sig)
            rec.update({"pull_std": float(np.std(pull)), "pull_mean": float(np.mean(pull)),
                        "cover68": float(np.mean(np.abs(pull) < 1)), "cover95": float(np.mean(np.abs(pull) < 1.96))})
        lo, hi = float(min(t.min(), q.min())), float(max(t.max(), q.max()))
        e = np.linspace(lo, hi, 61)
        print("ZERO_SHOT_HIST " + json.dumps({
            "probe": probe, "parent": parent, "edges": e.tolist(), "truth": np.histogram(t, e)[0].tolist(),
            "pred": np.histogram(q, e)[0].tolist(), "h2_range": [lo, hi],
            "h2": np.histogram2d(t, q, bins=40, range=[[lo, hi], [lo, hi]])[0].astype(int).tolist()}), flush=True)
    # the per-event target factor (data.target_propagators / target_physics_factor): t and q are log(|M|^2 F), so
    # t - logF is log|M|^2 (abslog: log|M|^2 only off the floor, at_floor below; the floor is on |M|^2 F); their
    # difference, hence every MSE and Delta here, does not depend on it
    F = getattr(exp, "all_amp_factor", None)
    logF = np.zeros(0, np.float32)
    if F is not None:
        Fv = np.asarray(F)[split_idx].reshape(-1)
        if len(Fv) == len(z):
            logF = np.log(Fv).astype(np.float32)
    if a.save_dir:
        # q_own: the raw output read in the probe's own standardized units (its train split's mean and std of
        # log|M|^2, two numbers from its data, no fit to the predictions)
        stem = probe
        if a.window_names:
            import yaml
            lo, hi = yaml.safe_load(open(recipe))["processes"][0]["sqrts"]
            stem = f"{probe}_{lo}-{hi}GeV"
        np.savez_compressed(os.path.join(a.save_dir, stem + ".npz"), t=t.astype(np.float32),
                            q_aff=(mu_p + sd_p * (A @ coef)).astype(np.float32),
                            q_own=(mu_p + sd_p * h).astype(np.float32), h=h.astype(np.float32),
                            mu_sd=np.array([mu_p, sd_p]), logF=logF, at_floor=at_floor, split=np.array(a.split),
                            sig=sig.astype(np.float32),     # raw, the parent's standardized units
                            sign_pred=sgn_p, sign_true=sgn_t,   # +-1 per scored event (a sign-head parent, signed probe)
                            s=(sd_c * sig if (mu_c is not None and len(sig) == len(h)) else np.zeros(0)).astype(np.float32),
                            q=(q if mu_c is not None else np.zeros(0)).astype(np.float32),
                            # the physics check of this probe (tools/pool_physics.py); a mismatch read on purpose
                            # carries its reason here and in physics_reason
                            physics_check=np.array(json.dumps(physics_chk, default=str)),
                            physics_reason=np.array(physics_chk.get("reason") or ""),
                            # the scored events' positions in the experiment's split (idx) and their rows in the split's pool (pool_row), in scoring order, and that pool's path:
                            # a per-event read from the pool's momenta (v3_prep_explore, the dipole residual) aligns on
                            # these, never by matching log|M|^2 (the sampling-sensitivity dead ends)
                            idx=(np.asarray(split_idx).reshape(-1) if len(np.asarray(split_idx).reshape(-1)) == len(t)
                                 else np.zeros(0, np.int64)),
                            # idx are positions in the experiment's role-contiguous array, not pool rows: the pool
                            # row of each scored event is the role's shuffle (_role_perm) at its position in the role
                            pool_row=(np.asarray((getattr(exp, "_role_perm", None) or {}).get(a.split, []))[
                                np.asarray(split_idx).reshape(-1) - int(np.min(split_idx))]
                                if len(np.asarray(split_idx).reshape(-1)) == len(t)
                                and len((getattr(exp, "_role_perm", None) or {}).get(a.split, [])) == len(t)
                                else np.zeros(0, np.int64)),
                            pool=np.array(str(_pool or "")),
                            emb=emb if a.layer_means else np.zeros(0, np.float32))
    stages["score_and_save"] = time.perf_counter() - _t
    rec["s_stages"] = {k: round(v, 4) for k, v in stages.items()}   # seconds per stage of this probe (timing only)
    print("ZERO_SHOT " + json.dumps(rec), flush=True)


def _process_means(exp, recipe):
    """--layer-means process: one build of a recipe of many processes (the parent's training list), its val split read
    once; each process's mean over its events of the per-event mean token, per layer, written as <process>.npz (emb)."""
    from models.transformer_lloca_mup import MuPTransformer
    load_best_weights(exp.model, parent)
    exp.model.to(exp.device, dtype=exp.dtype).eval()
    tr_net = next(m for m in exp.model.modules() if isinstance(m, MuPTransformer))
    cur = {}
    hooks = [tr_net.register_forward_pre_hook(lambda m, ar, kw: cur.update(ptr=kw.get("ptr"), h=[]), with_kwargs=True),
             tr_net.linear_in.register_forward_hook(lambda m, ar, o: cur["h"].append(o.reshape(-1, o.shape[-1])))]
    hooks += [b.register_forward_hook(lambda m, ar, o: cur["h"].append(o.reshape(-1, o.shape[-1]))) for b in tr_net.blocks]
    names = [str(x) for x in exp.cfg.data.dataset]
    tot, cnt = None, torch.zeros(len(names))
    with torch.no_grad():
        for data in a_loader(exp):
            exp._forward_lloca(data)
            ptr = cur["ptr"].long().cpu(); nev = len(ptr) - 1
            seg = torch.repeat_interleave(torch.arange(nev), ptr[1:] - ptr[:-1])
            H = torch.stack(cur["h"], 1).float().cpu()
            ev = torch.zeros(nev, *H.shape[1:]).index_add_(0, seg, H) / (ptr[1:] - ptr[:-1]).float()[:, None, None]
            pid = torch.as_tensor(data[5]).long().reshape(-1).cpu()
            assert len(pid) == nev, f"{len(pid)} process ids for {nev} events"
            tot = torch.zeros(len(names), *ev.shape[1:]) if tot is None else tot
            tot.index_add_(0, pid, ev); cnt += torch.bincount(pid, minlength=len(names)).float()
    for h_ in hooks:
        h_.remove()
    for i, n in enumerate(names):
        if cnt[i] > 0:
            np.savez_compressed(os.path.join(a.save_dir, n + ".npz"), emb=(tot[i] / cnt[i]).numpy().astype(np.float32),
                                n=np.array(int(cnt[i])))
    print("PROCESS_MEANS " + json.dumps({"recipe": recipe, "processes": len(names), "read": int((cnt > 0).sum()),
                                         "events": int(cnt.sum())}), flush=True)


def a_loader(exp):
    return scored_split(exp, a.split, None)[0]


for _r in a.recipes:
    _read(_r)
