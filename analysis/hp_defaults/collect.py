#!/usr/bin/env python3
"""The inventory of every hyperparameter search we have (plan entry hp_defaults): one record per DyHPO sweep with its
trials, its best trial (lowest val_loss_no_reg, the DyHPO objective) and the context its optimum depends on.

Sources, merged by sweep name (later ones fill what earlier ones lack):
  1. analysis/hp_defaults/data/scan_<site>.txt: the stdout of site_scan.py on each site (sweep_config.yaml,
     dyhpo_state observations, results/*.json, the best trial's resolved config.yaml);
  2. sweeps_local/<name>/driver_state.json: drive.py sweeps (trial hp, t_steps, val_loss);
  3. analysis/hpo_optima/hpo_optima.json: the 2026-09 harvest of 771 CC sweeps (best only), for sweeps since
     archived or deleted (its best_t_steps is the config value).
The config of a sweep is its site sweep_config.yaml, else sweep/sweep_config_<name>.yaml in the checkout; the best
trial's resolved config.yaml overrides both for the keys it holds. A key none of them holds is left None, except
optimizer (config default AdamW all along) and scheduler (default CosineAnnealingLR until 8d120a3d7, 2026-11-13,
WSD after), which take the default of the sweep's date and are marked inferred.

    python analysis/hp_defaults/collect.py      ->  data/inventory.json (per sweep, trials included), inventory.csv
"""
import base64, csv, glob, gzip, json, math, os, re, sys
from datetime import datetime, timezone

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(HERE, "data")
WSD_DEFAULT = datetime(2026, 11, 13, tzinfo=timezone.utc).timestamp()
HET_DEFAULT = datetime(2026, 10, 31, tzinfo=timezone.utc).timestamp()   # HETEROSC the default loss (9575cdb2, D226)
GUIDED = datetime(2026, 10, 10, tzinfo=timezone.utc).timestamp()        # DyHPO surrogate fixed (4606315, sec:lrlaw)
LR_KEYS = ("training.lr", "fine_tune.lr_scale")
EDGE = 0.15   # best within 15 % of the log range from an end of the window = at the edge (sweep/aggregate_hpo_optima.py)
MIRROR = os.path.expanduser("~/.local/share/ccorch/artifacts/FA")   # site fetch's tier-0 mirror, <run id>/.../config.yaml
INHERIT = ("training.optimizer", "training.scheduler", "training.loss")


def num(x):
    try:
        x = float(x)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def truthy(v):
    return str(v).strip().lower() in ("true", "1", "yes")


def read_scan(path):
    lines = open(path).read().splitlines()
    ch = {int(l.split(" ", 2)[1]): l.split(" ", 2)[2] for l in lines if l.startswith("HPSCAN ")}
    end = next((l for l in lines if l.startswith("HPSCAN_END ")), None)
    assert end and int(end.split()[1]) == len(ch), f"{path}: incomplete scan ({len(ch)} chunks, end line {end})"
    return json.loads(gzip.decompress(base64.b64decode("".join(ch[i] for i in range(len(ch))))))


def repo_config(name):
    f = os.path.join(ROOT, "sweep", f"sweep_config_{name}.yaml")
    if os.path.exists(f):
        try:
            cfg = yaml.safe_load(open(f))
        except Exception:
            return None
        sys.path.insert(0, ROOT)
        from sweep.lr_law import apply_lr_law   # a config whose lr window the law sets (drive.py keeps no copy)
        return apply_lr_law(cfg)
    return None


def trials_from_scan(r, cfg):
    tl = ((cfg or {}).get("fidelity_schedule") or {}).get("t_steps") or [None]
    tl = tl if isinstance(tl, list) else [tl]
    out = {}
    for o in r.get("obs", []):
        if o["val_loss"] is None:
            continue
        f = o["fid"]
        t = tl[f] if isinstance(f, int) and 0 <= f < len(tl) else tl[-1]
        out[(o["hp_idx"], t)] = {"hp_idx": o["hp_idx"], "t_steps": t, "val_loss": o["val_loss"], "hp": o["hp"],
                                 "val_from": "objective"}   # DyHPO's observed objective, until a results record replaces it
    for x in r.get("results", []):
        v = num(x.get("val_loss"))
        if v is None or x.get("hp_idx") is None:
            continue
        k = (x["hp_idx"], x.get("t_steps"))
        rec = out.setdefault(k, {"hp_idx": x["hp_idx"], "t_steps": x.get("t_steps"), "hp": None})
        rec["val_loss"], rec["val_from"] = v, "val_loss_no_reg"
        rec["proc_val_losses"] = x.get("proc_val_losses")
        rec["run_dir"] = x.get("run_dir")
    return list(out.values())


def mirror_cfg(rids):
    """The resolved config.yaml (site_scan.KEEP keys) of the first of these trial runs the tier-0 mirror holds: a
    drive.py trial's config is its sweep's base_config run merged with the sweep's fixed_params and its own hp."""
    sys.path.insert(0, HERE)
    from site_scan import flat, KEEP
    for rid in rids:
        for f in sorted(glob.glob(os.path.join(MIRROR, str(rid), "**", "config.yaml"), recursive=True), key=len):
            try:
                fl = flat(yaml.safe_load(open(f)))
            except Exception:
                continue
            return {"run_dir": os.path.dirname(f), "cfg": {k: v for k, v in fl.items() if k.startswith(KEEP)}}
    return None


def trials_from_driver(d):
    s = json.load(open(os.path.join(d, "driver_state.json")))
    out = []
    for t in s.get("trials", {}).values():
        v = num(t.get("val_loss"))
        if v is None:
            continue
        out.append({"hp_idx": t.get("hp_idx"), "t_steps": t.get("t_steps"), "val_loss": v, "hp": t.get("hp"),
                    "val_from": "val_loss_no_reg",
                    "site": t.get("site"), "rid": t.get("rid"), "finished": t.get("finished")})
    return out


def recipe(path):
    if not path or not isinstance(path, str):
        return None
    f = path.replace("${PROJECT_DIR}", ROOT).replace("${oc.env:PROJECT_DIR}", ROOT)
    f = f if os.path.isabs(f) else os.path.join(ROOT, f)
    if not os.path.exists(f):
        f = os.path.join(ROOT, "recipes", os.path.basename(f))
    try:
        return yaml.safe_load(open(f))
    except Exception:
        return None


def processes(ctx, site_recipe=None):
    """(names, per-process train events from the recipe or None) of what the run trained on (recipe first, fa-data):
    the recipe as read on the site by site_scan.py, else the checkout's copy, else data.dataset."""
    rp = site_recipe if (site_recipe or {}).get("processes") else recipe(ctx.get("data.processes_file"))
    if rp and isinstance(rp.get("processes"), list):
        names = [p.get("name") for p in rp["processes"] if isinstance(p, dict)]
        ntr = [num(p.get("n_train")) for p in rp["processes"] if isinstance(p, dict)]
        ntr = [n for n in ntr if n]
        return names, (sorted(ntr)[len(ntr) // 2] if ntr else None)
    if ctx.get("data.processes_file"):   # an unreadable recipe: data.dataset is the stale default (fa-data)
        return None, None
    ds = ctx.get("data.dataset")
    if isinstance(ds, str):
        ds = [s.strip(" '\"") for s in ds.strip("[]").split(",") if s.strip()]
    return (ds if isinstance(ds, list) and ds else None), None


def edge_frac(space, key, val):
    e = next((e for e in space or [] if e.get("name") == key), None)
    if not e or val is None:
        return None
    lo, hi = num(e.get("low")), num(e.get("high"))
    if lo is None or hi is None or hi <= lo:
        return None
    if "log" in str(e.get("type")):
        if lo <= 0 or val <= 0:
            return None
        lo, hi, val = math.log(lo), math.log(hi), math.log(val)
    p = (val - lo) / (hi - lo)
    return p


def describe(name, cfg, trials, best_cfg, mtime, sites, source, site_recipe=None, parent=None):
    fp = dict((cfg or {}).get("fixed_params") or {})
    space = (cfg or {}).get("search_space") or []
    ctx = dict(parent or {})   # the base_config run's own keys, read from another sweep of the same base (main)
    ctx.update(fp)
    resolved = (best_cfg or {}).get("cfg") or {}
    ctx.update(resolved)
    real = [t for t in trials if t.get("val_from") == "val_loss_no_reg"]   # never a penalty or a ratio when we can
    best = min(real or trials, key=lambda t: t["val_loss"]) if trials else None
    hp = dict((best or {}).get("hp") or {})
    ctx.update(hp)   # the best trial's own values of the swept keys (a shared runs/<sweep>/config.yaml is another trial's)
    inferred = []
    opt = ctx.get("training.optimizer")
    if opt is None:
        opt, _ = "AdamW", inferred.append("optimizer")
    sch = ctx.get("training.scheduler")
    if sch is None:
        sch = "WSD" if (mtime or 0) >= WSD_DEFAULT else "CosineAnnealingLR"
        inferred.append("scheduler")
    loss = ctx.get("training.loss")
    if loss is None and source == "hpo_optima.json":   # the 2026-09 harvest predates HETEROSC (2026-10-31)
        loss = "MSE"
        inferred.append("loss")
    if loss is None and mtime:
        loss = "HETEROSC" if mtime >= HET_DEFAULT else "MSE"
        inferred.append("loss")
    era = ("2026-09 harvest" if source == "hpo_optima.json" else
           "random search" if (mtime or 0) < GUIDED else "guided search")
    names, ntr = processes(ctx, site_recipe)
    pre = ctx.get("fine_tune.pretrained_path")
    n_proc = len(names) if names else None
    lr_key = next((k for k in LR_KEYS if any(e.get("name") == k for e in space)), None)
    setting = ("fine-tune" if pre not in (None, "", "null", "None") or lr_key == "fine_tune.lr_scale" else
               "pretraining" if (n_proc or 0) > 1 else "scratch" if n_proc == 1 else None)
    tsub = num(ctx.get("data.train_subsample"))
    D = min(x for x in (tsub, ntr) if x) if (tsub or ntr) else None
    if D is None and num(ctx.get("data.subsample")):
        ttv = ctx.get("data.train_test_val")
        frac = num(ttv[0]) if isinstance(ttv, list) else num(str(ttv).strip("[]").split(",")[0]) if ttv else None
        D = num(ctx["data.subsample"]) * (frac or 0.7)
    lr_best = num(hp.get(lr_key)) if lr_key else None
    p = edge_frac(space, lr_key, lr_best)
    return {
        "sweep": name, "sites": sorted(sites), "source": source, "family": re.sub(r"_?\d.*$", "", name)[:40],
        "date": datetime.fromtimestamp(mtime, timezone.utc).strftime("%Y-%m-%d") if mtime else None,
        "setting": setting, "processes": names if n_proc and n_proc <= 3 else None,
        "process": names[0] if n_proc == 1 else (os.path.basename(str(ctx.get("data.processes_file"))).replace(".yaml", "")
                                                 if ctx.get("data.processes_file") else None),
        "n_proc": n_proc, "D_per_proc": D, "D_total": D * n_proc if D and n_proc else None,
        "t_steps": num(best.get("t_steps")) if best else None,
        "batchsize": num(ctx.get("training.batchsize")), "optimizer": opt, "scheduler": sch, "inferred": inferred,
        "loss": loss, "era": era, "setup": f"{opt}, {sch}, {loss}", "num_heads": num(ctx.get("model.net.num_heads")),
        "parent": pre if setting == "fine-tune" else None,
        "swept": [e.get("name") for e in space], "space": space, "lr_key": lr_key, "lr_best": lr_best,
        "lr_edge_pos": p, "lr_at_edge": None if p is None else (p < EDGE or p > 1 - EDGE),
        "n_trials": len(trials), "best_val": best["val_loss"] if best else None,
        "best_val_from": (best or {}).get("val_from"), "best_hp": hp,
        "best_run_dir": (best_cfg or {}).get("run_dir") or (best or {}).get("run_dir"),
        "best_proc_val": (best or {}).get("proc_val_losses"),
        "ema": ctx.get("ema"), "ema_decay": num(ctx.get("training.ema_decay")),
        "warmup_frac": num(ctx.get("training.cosanneal_warmup_frac")),
        "reg_lambda": num(ctx.get("training.regularization_lambda")),
        "muon_wd": num(ctx.get("training.muon_weight_decay")),
        "lr_scale": num(ctx.get("fine_tune.lr_scale")), "layer_decay": num(ctx.get("fine_tune.layer_decay")),
        "lr": num(ctx.get("training.lr")), "trials": trials,
    }


def main():
    recs = {}
    for f in sorted(glob.glob(os.path.join(DATA, "scan_*.txt"))):
        site = os.path.basename(f)[5:-4]
        for r in read_scan(f)["sweeps"]:
            cfg = r.get("cfg") or repo_config(r["name"])
            tr = trials_from_scan(r, cfg)
            old = recs.get(r["name"])
            if old and len(old["trials"]) >= len(tr):
                old["sites"].add(site)
                continue
            recs[r["name"]] = {"cfg": cfg, "trials": tr, "best_cfg": r.get("best_cfg"), "mtime": r.get("mtime"),
                               "sites": {site} | (old["sites"] if old else set()), "source": "scan",
                               "recipe": r.get("recipe"), "objective": r.get("objective")}
            if r.get("objective") == "val_loss":   # DyHPO observed val_loss_no_reg itself (run_trial.py, no ratio)
                # but a failed trial's observation is the imputed penalty, margin x the largest value observed before it
                # (run_trial._failure_penalty): penalties chain, each margin^k x an earlier value (some of the chain's
                # links are observations at another fidelity, not kept here), so a value at margin^k x another stays one
                lm = math.log(float(((cfg or {}).get("dyhpo") or {}).get("failure_penalty_margin", 1.5)))
                vals = [t["val_loss"] for t in tr if t["val_loss"] > 0]
                for t in tr:
                    if t.get("val_from") == "objective":
                        k = [math.log(t["val_loss"] / u) / lm for u in vals if 0 < u < t["val_loss"]]
                        # 10.0: the fixed penalty of older run_trial.py versions, chained from like any other
                        pen = t["val_loss"] == 10.0 or any(round(q) >= 1 and abs(q - round(q)) < 1e-6 for q in k)
                        t["val_from"] = "penalty" if pen else "val_loss_no_reg"
    for d in sorted(glob.glob(os.path.join(ROOT, "sweeps_local", "*", "driver_state.json"))):
        d = os.path.dirname(d)
        name = os.path.basename(d)
        tr = trials_from_driver(d)
        mc = mirror_cfg([t["rid"] for t in sorted(tr, key=lambda t: t["val_loss"]) if t.get("rid")])
        old = recs.get(name)
        if old:   # the site copy holds no hp values for driven trials: take them from the driver
            byk = {(t["hp_idx"], t["t_steps"]): t for t in old["trials"]}
            for t in tr:
                o = byk.get((t["hp_idx"], t["t_steps"]))
                if o:
                    t["proc_val_losses"], t["run_dir"] = o.get("proc_val_losses"), o.get("run_dir")
            old["trials"], old["source"] = tr or old["trials"], "drive"
            old["cfg"] = old["cfg"] or repo_config(name)
            if not (old.get("best_cfg") or {}).get("cfg"):
                old["best_cfg"] = mc
        else:
            recs[name] = {"cfg": repo_config(name), "trials": tr, "best_cfg": mc,
                          "mtime": os.path.getmtime(os.path.join(d, "driver_state.json")),
                          "sites": {t.get("site") for t in tr if t.get("site")}, "source": "drive"}
    hj = json.load(open(os.path.join(ROOT, "analysis", "hpo_optima", "hpo_optima.json")))
    n_old = 0
    for h in hj:
        if h["sweep"] in recs or h.get("best_val_loss") is None:
            continue
        n_old += 1
        cfg = repo_config(h["sweep"]) or {}
        cfg.setdefault("search_space", [{"name": k, **{kk: v[kk] for kk in ("low", "high", "type")}}
                                        for k, v in (h.get("hp_best") or {}).items()])
        fp = cfg["fixed_params"] = dict(cfg.get("fixed_params") or {})
        fp.setdefault("data.dataset", h.get("datasets"))
        fp.setdefault("training.batchsize", h.get("batchsize_cfg"))
        fp.setdefault("model.net.num_heads", h.get("num_heads"))
        if h.get("n_train") and h.get("n_datasets"):
            fp.setdefault("data.train_subsample", h["n_train"] / h["n_datasets"])
        recs[h["sweep"]] = {"cfg": cfg, "trials": [{"hp_idx": None, "t_steps": h.get("best_t_steps"),
                                                     "val_loss": h["best_val_loss"], "hp": h.get("best_config"),
                                                     "val_from": "objective"}],
                            "best_cfg": None, "mtime": None, "sites": {"ccin2p3 (2026-09 harvest)"},
                            "source": "hpo_optima.json", "n_obs": h.get("n_obs"),
                            "recipe": {"processes": [{"name": n, "n_train": (h.get("n_train") or 0) / max(1, len(h.get("datasets") or [1])) or None}
                                                     for n in h.get("datasets") or []]}}
    parents = {}   # base_config -> the keys of INHERIT its run holds, from sweeps of that base that do not set them
    for r in recs.values():
        base, got = (r["cfg"] or {}).get("base_config"), ((r.get("best_cfg") or {}).get("cfg") or {})
        fp = (r["cfg"] or {}).get("fixed_params") or {}
        searched = {d.get("name") for d in (r["cfg"] or {}).get("search_space") or []}   # a searched key's winner is no default
        for k in INHERIT if base else ():
            if k in got and k not in fp and k not in searched:
                parents.setdefault(base, {}).setdefault(k, got[k])
    out = []
    for name, r in sorted(recs.items()):
        if not r["trials"]:
            continue
        x = describe(name, r["cfg"], r["trials"], r["best_cfg"], r["mtime"], r["sites"], r["source"], r.get("recipe"),
                     parents.get((r["cfg"] or {}).get("base_config")))
        if r.get("n_obs"):
            x["n_trials"] = r["n_obs"]
        out.append(x)
    json.dump(out, open(os.path.join(DATA, "inventory.json"), "w"), default=str)
    cols = [k for k in out[0] if k not in ("trials", "space", "best_hp", "best_proc_val", "swept", "processes")]
    with open(os.path.join(DATA, "inventory.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    from collections import Counter
    print(f"{len(out)} sweeps ({n_old} only in the 2026-09 harvest), {sum(len(x['trials']) for x in out)} trials")
    print("setting:", Counter(x["setting"] for x in out))
    print("optimizer:", Counter(x["optimizer"] for x in out), " scheduler:", Counter(x["scheduler"] for x in out))
    # muon_weight_decay acts only under Muon (optim/muon.py): a search sweeping it under another optimizer is mislabelled
    bad = [x["sweep"] for x in out if x["optimizer"] != "MuonAdamW" and "training.muon_weight_decay" in x["swept"]]
    print(f"{len(bad)} searches sweep muon_weight_decay with optimizer not MuonAdamW:", bad[:10])


if __name__ == "__main__":
    main()
