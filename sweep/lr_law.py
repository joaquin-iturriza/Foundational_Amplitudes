"""The lr search window of a sweep from the hp_defaults lr law (Joaquin, 2026-12-01: D686, D687 "center the window and
keep search"): centre c = AdamW law at the sweep's steps t and training events per process D, times Muon's measured
factor for a MuonAdamW sweep; the window is [c/3, 3c] (HPO rule 2).

A sweep config opts in with a block
    lr_law: {setting: pretraining | scratch | fine-tune, d_train: <training events per process>,
             n_processes: <required for scratch>, optimizer: <optional>}
and its search_space entry for training.lr (or, in a fine-tune, fine_tune.lr_scale) gets its low/high from it.
The fine-tune law is for the effective lr, training.lr x fine_tune.lr_scale: whichever of the two is searched takes the
window divided by the other, which must be in fixed_params.

Laws: analysis/hp_defaults/lr_batch.py, analysis/hp_defaults/data/lr_rules.json "rules", setup "AdamW, MSE, random",
configured batch 16384: log10 lr = const + a log10 t + b (log10 t - 3.5)^2 + g log10 D + h log10 B_eff, B_eff =
min(training.batchsize, n_processes x D / 2) the batch the loader runs (experiment.py _init_dataloader), the terms BIC
picked.
Muon factors: lr_rules.json "muon_on_adamw_law" summary median_ratio (Muon best lr over the AdamW law, interior
bests); pretraining takes the AdamW law unchanged (D686).
"""
import math
import os

LAWS = {   # log10 lr coefficients (lr_rules.json at b93bea319), steps range of the AdamW fit, Muon factor
    "pretraining": dict(const=-0.7873, t=-0.4346, t2=0.0, D=0.0, B=0.0, steps=(500, 129590), muon=1.0),
    "scratch": dict(const=-2.6704, t=-0.3312, t2=-0.2348, D=0.0, B=0.3895, steps=(4, 72480), muon=6.12),
    "fine-tune": dict(const=-2.0131, t=-0.2298, t2=-0.1257, D=0.1199, B=0.0, steps=(4, 72480), muon=1.65),
}
MUON_STEPS = (533, 8500)   # steps of the Muon searches the factors rest on


def lr_centre(setting, t_steps, d_train=None, optimizer="MuonAdamW", batchsize=16384, n_processes=None):
    """Centre of the lr window (fine-tune: of training.lr x fine_tune.lr_scale)."""
    if setting not in LAWS:
        raise ValueError(f"lr_law: setting {setting!r} is not one of {sorted(LAWS)}")
    k = LAWS[setting]
    lo, hi = k["steps"]
    if not lo <= t_steps <= hi:
        raise ValueError(f"lr_law: {t_steps} steps is outside the {setting} law's steps [{lo}, {hi}]: set the lr window "
                         "by hand and drop lr_law")
    if (k["D"] or k["B"]) and not d_train:
        raise ValueError(f"lr_law: the {setting} law needs d_train (training events per process)")
    lt = math.log10(t_steps)
    lD = math.log10(d_train) if d_train else 0.0
    if k["B"] and not n_processes:
        raise ValueError(f"lr_law: the {setting} law has a B_eff term: set n_processes (processes the run trains on)")
    lB = math.log10(min(batchsize, n_processes * d_train / 2)) if k["B"] else 0.0
    c = 10 ** (k["const"] + k["t"] * lt + k["t2"] * (lt - 3.5) ** 2 + k["D"] * lD + k["B"] * lB)
    if optimizer == "MuonAdamW":
        if k["muon"] != 1.0 and not MUON_STEPS[0] <= t_steps <= MUON_STEPS[1]:
            print(f"lr_law: warning: Muon's factor {k['muon']} was measured over {MUON_STEPS} steps; {t_steps} "
                  "extrapolates it")
        c *= k["muon"]
    return c


def require_explicit_defaults(cfg, where=""):
    """Refuse a sweep config without base_config that leaves training.optimizer (and, with a parent, fine_tune.layer_decay)
    to config/default.yaml: it became MuonAdamW / 0.9 (D685/D687/D722), so an older AdamW sweep would silently change.
    Also refuse a base_config that is a HETEROSC run's sigma_stage dir without training.heterosc_sigma_only set: that
    config.yaml carries the stage's heterosc_sigma_only true, so every trial would train only the sigma rows (fg_preproc
    fgft_*, 2026-12-14: 22 fine-tune searches ran with mu frozen)."""
    if cfg and os.path.basename(str(cfg.get("base_config") or "").rstrip("/")) == "sigma_stage" \
            and "training.heterosc_sigma_only" not in (cfg.get("fixed_params") or {}):
        raise SystemExit("%sbase_config is a sigma_stage dir, whose config.yaml trains only sigma (heterosc_sigma_only "
                         "true): set training.heterosc_sigma_only (false for a fine-tune) and plotting.sigma_only in "
                         "fixed_params, or base it on the run's own dir" % (where + ": " if where else ""))
    if not cfg or cfg.get("base_config"):
        return cfg
    fixed = cfg.get("fixed_params") or {}
    names = {e.get("name") for e in cfg.get("search_space") or []}
    need = ["training.optimizer"]
    if str(fixed.get("fine_tune.pretrained_path", "null")) not in ("null", "None", ""):
        need.append("fine_tune.layer_decay")
    miss = [k for k in need if k not in fixed and k not in names]
    if miss:
        raise SystemExit("%ssweep config has no base_config and leaves %s to config/default.yaml (now MuonAdamW / layer_decay 0.9,"
                         " D685/D687/D722): set %s explicitly in fixed_params to what the sweep's trials run (AdamW and 1.0 for"
                         " an older one)" % (where + ": " if where else "", ", ".join(miss), "/".join(miss)))
    return cfg


SETTLED = {"training.muon_weight_decay", "training.cosanneal_eta_min"}   # D738: fixed for every run, never searched


def require_audit(cfg, where=""):
    """At submission (also: a new sweep config may not search a SETTLED default, D738) (generate_sweep.py, drive.py; never at a trial's start, so queued trials are untouched): a
    pretraining sweep config (lr_law setting pretraining; every new sweep config carries lr_law, HPO rule 2) must set
    data.require_audit true, so its trials read only pools tools/audit_pools.py passed at their current bytes (experiment.init_data checks;
    catalog_case 2026-12-02: three data defects in a few days)."""
    if not cfg:
        return cfg
    fixed = cfg.get("fixed_params") or {}
    import os
    import yaml
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sweep_dir = (cfg.get("paths") or {}).get("sweep_dir") or ""
    if any(os.path.isdir(os.path.join(d, str(cfg.get("sweep_name")))) for d in (os.path.join(root, "sweeps_local"), sweep_dir) if d):
        return cfg   # a sweep started before this rule (driven, or on a site: --extend) goes on as it was
    import sys
    sys.path.insert(0, os.path.join(root, "tools"))
    from decided import sweep_departures   # config/decided.yaml: Joaquin's decided settings (guardrails C2)
    bad = sweep_departures(cfg)
    if bad:
        raise SystemExit("%sdeparts from decided settings (config/decided.yaml): %s. Set the decided value, or name the "
                         "decision allowing it in decided_exempt {key: D<n>}" % (where + ": " if where else "", "; ".join(bad)))
    settled = sorted({e.get("name") for e in cfg.get("search_space") or []} & SETTLED)
    if settled:
        raise SystemExit("%s%s are settled defaults (D738: muon_weight_decay 0.01, cosanneal_eta_min 1e-8, "
                         "config/default.yaml), not searched: drop them from search_space" % (where + ": " if where else "", ", ".join(settled)))
    pre = (cfg.get("lr_law") or {}).get("setting") == "pretraining"
    if pre and str(fixed.get("data.require_audit", "")).lower() != "true":
        raise SystemExit("%sa pretraining sweep config must set data.require_audit: 'true' (run tools/audit_pools.py on "
                         "its recipe first)" % (where + ": " if where else ""))
    return cfg


def apply_lr_law(cfg):
    """Set the searched lr entry's window from cfg['lr_law'] at the sweep's single fidelity; returns cfg. Applied once:
    the window is recorded as lr_law.applied, so a later widening (sweep/extend_sweep.py) is kept."""
    law = (cfg or {}).get("lr_law")
    if not law or law.get("applied") or "fidelity_schedule" not in cfg:
        return cfg
    (t,) = cfg["fidelity_schedule"]["t_steps"]
    fixed = cfg.get("fixed_params") or {}
    opt = law.get("optimizer") or fixed.get("training.optimizer") or "MuonAdamW"
    space = {e["name"]: e for e in cfg["search_space"]}
    if LAWS.get(law["setting"], {}).get("B"):
        # the batch enters the law: it must be the one the trials run at
        if "training.batchsize" in space:
            raise ValueError("lr_law: the batch is searched, but this law depends on B_eff: set the lr window by hand")
        if "training.batchsize" not in fixed and cfg.get("base_config"):
            raise ValueError("lr_law: set training.batchsize in fixed_params (the base_config run's may differ)")
    c = lr_centre(law["setting"], t, law.get("d_train"), opt, int(fixed.get("training.batchsize", 16384)),
                  law.get("n_processes"))
    if "training.lr" in space:
        name, other = "training.lr", "fine_tune.lr_scale"
    elif "fine_tune.lr_scale" in space:
        name, other = "fine_tune.lr_scale", "training.lr"
    else:
        raise ValueError("lr_law: the search space has neither training.lr nor fine_tune.lr_scale")
    if law["setting"] == "fine-tune":
        if other in space:
            raise ValueError("lr_law: training.lr and fine_tune.lr_scale are both searched; the law sets their product")
        if other not in fixed:
            raise ValueError(f"lr_law: a fine-tune searching {name} needs {other} in fixed_params")
        c /= float(fixed[other])
    space[name].update(type="float_log", low=float(f"{c / 3:.4g}"), high=float(f"{3 * c:.4g}"))
    law["applied"] = [space[name]["low"], space[name]["high"]]
    print(f"lr_law: {law['setting']}, {t} steps, D_train {law.get('d_train')}, {opt}: {name} in {law['applied']}")
    return cfg
