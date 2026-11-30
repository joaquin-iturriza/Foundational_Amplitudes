#!/usr/bin/env python3
"""Read-only scan of every DyHPO sweep directory on this site (SWEEP_DIR and RESULTS_DIR): its sweep_config.yaml,
every observation in dyhpo_state.pkl (hp config, fidelity, the objective DyHPO observed: val_loss_no_reg, a transfer
ratio, another configured key or a failure penalty; "obs.val_loss" names that value, "objective" says which) and every results/*.json record
(per-process validation losses, run dir). Prints the gzipped JSON as base64 chunks on lines "HPSCAN <i> <chunk>",
then "HPSCAN_END <n_chunks> <n_sweeps>"; analysis/hp_defaults/collect.py reassembles them.

    site run --job --timeout 1800 <site> FA -- python analysis/hp_defaults/site_scan.py
"""
import base64, glob, gzip, json, math, os, pickle, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import siteconf
import yaml


def num(x):
    try:
        x = float(x)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def plain(v):
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    try:
        return v.item()
    except Exception:
        return str(v)


def scan(d):
    rec = {"name": os.path.basename(d), "dir": d, "cfg": None, "obs": [], "results": [], "mtime": None}
    cf = os.path.join(d, "sweep_config.yaml")
    if os.path.exists(cf):
        try:
            rec["cfg"] = yaml.safe_load(open(cf))
        except Exception as e:
            rec["cfg_err"] = str(e)
    sp = os.path.join(d, "dyhpo_state.pkl")
    if os.path.exists(sp):
        rec["mtime"] = os.path.getmtime(sp)
        try:
            st = pickle.load(open(sp, "rb"))
            cands = st.get("candidates_raw", [])
            for hp_idx, obs in (st.get("val_loss_history") or {}).items():
                for combo, vl in obs.items():
                    fid = combo[0] if isinstance(combo, (tuple, list)) and combo else combo
                    hp = cands[hp_idx] if hp_idx < len(cands) else {}
                    rec["obs"].append({"hp_idx": int(hp_idx), "fid": plain(fid), "val_loss": num(vl),
                                       "hp": {k: plain(v) for k, v in dict(hp).items()}})
            rec["hp_space"] = [{k: plain(v) if not isinstance(v, list) else [plain(c) for c in v]
                                for k, v in e.items()} for e in st.get("hp_space", [])]
        except Exception as e:
            rec["state_err"] = str(e)
    for f in sorted(glob.glob(os.path.join(d, "results", "*.json"))):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        rec["results"].append({k: r.get(k) for k in ("hp_idx", "t_steps", "val_loss", "proc_val_losses", "run_dir",
                                                      "hpo_obj", "status")})
        rec["mtime"] = max(rec["mtime"] or 0, os.path.getmtime(f))
    rec["objective"] = ("hpo_obj (transfer ratio)" if (rec["cfg"] or {}).get("scaling_law") else
                        (rec["cfg"] or {}).get("objective", "val_loss") if rec["cfg"] else None)
    rec["best_cfg"] = best_run_config(d, rec)
    rec["recipe"] = read_recipe(rec)
    return rec


def read_recipe(rec):
    """The processes (name, n_train) of the recipe the sweep trained on (data.processes_file of the best trial's
    resolved config, else of the sweep config or the checkout's sweep/sweep_config_<name>.yaml)."""
    cfg = rec["cfg"]
    if cfg is None:
        f = os.path.join(siteconf.PROJECT_DIR, "sweep", f"sweep_config_{rec['name']}.yaml")
        try:
            cfg = yaml.safe_load(open(f)) if os.path.exists(f) else None
        except Exception:
            cfg = None
    pf = ((rec.get("best_cfg") or {}).get("cfg") or {}).get("data.processes_file")
    pf = pf or ((cfg or {}).get("fixed_params") or {}).get("data.processes_file")
    if not pf or not isinstance(pf, str):
        return None
    for k in ("${PROJECT_DIR}", "${oc.env:PROJECT_DIR}"):
        pf = pf.replace(k, siteconf.PROJECT_DIR)
    if not os.path.isabs(pf):
        pf = os.path.join(siteconf.PROJECT_DIR, pf)
    try:
        r = yaml.safe_load(open(pf))
        return {"path": pf, "processes": [{"name": p.get("name"), "n_train": p.get("n_train")}
                                          for p in r.get("processes", []) if isinstance(p, dict)]}
    except Exception as e:
        return {"path": pf, "err": str(e)[:200]}


KEEP = ("training.", "fine_tune.", "data.train_subsample", "data.subsample", "data.processes_file",
        "data.train_test_val", "data.dataset", "model.net.num_heads", "model.net.num_blocks", "model._target_",
        "model.net._target_", "data.target", "data.amp_trafos", "seed")


def flat(d, pre=""):
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(flat(v, pre + str(k) + "."))
        else:
            out[pre + str(k)] = plain(v) if not isinstance(v, list) else [plain(c) for c in v]
    return out


def best_run_config(d, rec):
    """The resolved config.yaml (selected keys) of the sweep's lowest-loss trial: its run dir from the results
    record of that hp_idx, else <PROJECT_DIR>/runs/<sweep>/trial_<hp_idx>."""
    # the observations hold DyHPO's objective (a transfer ratio, another key or a failure penalty, run_trial.py), so
    # the best trial is chosen on the results' val_loss (val_loss_no_reg) whenever the sweep has any
    pts = [(num(r.get("val_loss")), r.get("hp_idx")) for r in rec["results"]
           if num(r.get("val_loss")) is not None and isinstance(r.get("hp_idx"), int)]
    pts = pts or [(o["val_loss"], o["hp_idx"]) for o in rec["obs"] if o["val_loss"] is not None]
    if not pts:
        return None
    _, hp_idx = min(pts, key=lambda p: p[0])
    cands = [r.get("run_dir") for r in rec["results"] if r.get("hp_idx") == hp_idx and r.get("run_dir")]
    cands.append(os.path.join(siteconf.PROJECT_DIR, "runs", rec["name"], f"trial_{hp_idx:04d}"))
    # drive.py trials share runs/<sweep>/ (the last trial's config.yaml): its fixed keys hold for every trial, its
    # swept values do not (collect.py takes those from the trial's own hp)
    cands.append(os.path.join(siteconf.PROJECT_DIR, "runs", rec["name"]))
    for rd in cands:
        f = os.path.join(rd, "config.yaml")
        if os.path.exists(f):
            try:
                fl = flat(yaml.safe_load(open(f)))
            except Exception:
                continue
            return {"run_dir": rd, "hp_idx": hp_idx, "shared": rd == cands[-1], "cfg": {k: v for k, v in fl.items() if k.startswith(KEEP)}}
    return {"run_dir": None, "hp_idx": hp_idx, "cfg": None}


def safe_scan(d):
    try:
        return scan(d)
    except Exception as e:   # one unreadable dir is recorded, never the end of the scan
        return {"name": os.path.basename(d), "dir": d, "scan_err": repr(e)[:300], "obs": [], "results": [{}]}




if __name__ == "__main__":   # collect.py imports flat and KEEP
    roots = sorted({siteconf.SWEEP_DIR, siteconf.RESULTS_DIR})
    dirs = set()
    for root in roots:
        for p in glob.glob(os.path.join(root, "*", "dyhpo_state.pkl")) + glob.glob(os.path.join(root, "*", "results")):
            dirs.add(os.path.dirname(p))
    recs = [safe_scan(d) for d in sorted(dirs)]
    recs = [r for r in recs if r["obs"] or r["results"]]
    blob = base64.b64encode(gzip.compress(json.dumps({"site": siteconf.CLUSTER, "roots": roots, "sweeps": recs},
                                                     default=str).encode())).decode()
    n = 60000
    chunks = [blob[i:i + n] for i in range(0, len(blob), n)]
    for i, c in enumerate(chunks):
        print(f"HPSCAN {i} {c}")
    print(f"HPSCAN_END {len(chunks)} {len(recs)}")
