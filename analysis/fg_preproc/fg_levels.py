"""fg_preproc step 2: the target levels of the catalog_v4 F_g / F_R pair, through the run's own code, and the processes
where F_g is not defined (their target keeps F_R).

    python analysis/fg_preproc/fg_levels.py fetch [CONFIG]   CPU job on CC (call again once it has ended)
    python analysis/fg_preproc/fg_levels.py ext30 [CONFIG]   CPU job on CC: the 30 processes F_g's extension (D919)
                                                              covers, on their training events, to data/fg_ext30.json
    python analysis/fg_preproc/fg_levels.py summary          the fallback list by family
    python analysis/fg_preproc/fg_levels.py moved            per class, how many processes' median T_g the D919
                                                              extension moved (data/fg_levels_before_ext.json against
                                                              data/fg_levels.json), training and held out apart
    python analysis/fg_preproc/fg_levels.py fallback [CONFIG] CPU job on CC: the fallback list alone, from the sidecars
                                                              (_fg_fallback's rule; no events), to data/fg_fallback.json

CONFIG: a run's config.yaml with data.target_physics_fg on (default: the launch smoke's, FA-ccin2p3-6ca79273, the
F_g arm's setup on 8 processes). For the training recipe and every held-out recipe of the catcase_read
(scripts/job_catalog_v3_short.sh AXES and CROSS), an experiment is built from CONFIG with data.processes_file set to
that recipe (init_physics: names, recipe bases, orders as the run and its read resolve them); per process, on the first
NEV events of its val pool (held-out: test, else val), T_R = ln|M|^2 - ln F_R and T_g = ln|M|^2 - ln F_g from
_physics_logF, their 2/16/50/84/98% quantiles, and fallback: the NoFg reason where F_g keeps F_R at run time (with the
sidecar-only _fg_fallback beside it, which data_stats.json records; the two must agree). Written to data/fg_levels.json.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "data", "fg_levels.json")
SMOKE = "runs/zz_smoke/zz_smoke_sweep_config_catcase_v4_qn_66387072/config.yaml"
TRAIN = "recipes/catalog_v4_train.yaml"
# the catcase_read axes (H1 H2 H2p5 H3 H5 H6 H7E H7c, CROSS HD5 DAN) as axis_recipe() maps them
HELD = {**{a: f"recipes/catalog_v4_heldout_{a}.yaml" for a in ("H1", "H2", "H2p5", "H3", "H5", "H6", "H7E", "H7c")},
        "HD5": "recipes/catalog_v4_heldout_default_H5_test.yaml", "DAN": "recipes/catalog_daniel_heldout.yaml"}

REMOTE = r'''
import json, os, sys, logging
import numpy as np
from omegaconf import OmegaConf, open_dict
logging.disable(logging.WARNING)
import experiment as X
from analysis.common.readers import find_pool, split_pool
from data_mmap import load_alphas

cfg0, NEV, sets = OmegaConf.load(sys.argv[1]), int(sys.argv[2]), json.loads(sys.argv[3])
only = set(json.loads(sys.argv[4])) if len(sys.argv) > 4 and sys.argv[4] != "all" else None
train_roles = json.loads(sys.argv[5]) if len(sys.argv) > 5 else ["val", "test"]
assert cfg0.data.get("target_physics_fg", False), "CONFIG must be an F_g run's"
Q = [0.02, 0.16, 0.5, 0.84, 0.98]

def build(recipe):
    cfg = cfg0.copy()
    with open_dict(cfg):
        cfg.data.processes_file = os.path.abspath(recipe)
        cfg.data.source = "recipes"
    e = X.AmplitudeExperiment(cfg)
    X.resolve_target_keys(e.cfg)
    X.resolve_model_block(e.cfg)
    e._resolve_recipe_config()
    e._slot_pdgs_by_name = {}
    return e

def one(e, name, spec, roles):
    sq = tuple(spec["sqrts"]) if spec.get("sqrts") else None
    pool = next((p for r in roles for p in [find_pool(name, sqrts=sq, role=r, any_window=True)] if p), None)
    if pool is None:
        return {"error": "no pool"}
    rows = np.load(pool, mmap_mode="r")
    n = (rows.shape[1] - 1) // 5
    mom, pid, amp = split_pool(np.asarray(rows[:NEV]), n)
    a = np.asarray(load_alphas(pool), dtype=np.float64)[:len(amp)]
    e._slot_pdgs_by_name[name] = [int(x) for x in pid[0]]
    lm = np.log(np.abs(amp.astype(np.float64)))
    e._fg_inner = True
    try:
        TR = lm + np.asarray(e._physics_logF(name, mom, alphas=a), dtype=np.float64)
    finally:
        e._fg_inner = False
    TG = lm + np.asarray(e._physics_logF(name, mom, alphas=a), dtype=np.float64)
    return {"pool": os.path.basename(pool), "n": int(len(lm)), "pdgs": [int(x) for x in pid[0]],
            "fallback": e.__dict__.get("_fg_fallback", {}).get(name),
            "finite": bool(np.isfinite(TG).all()), "same": bool(np.allclose(TR, TG)),
            "T_R": [float(x) for x in np.quantile(TR, Q)], "T_g": [float(x) for x in np.quantile(TG, Q)]}

import yaml
res, train = {}, None
for tag, recipe in sets:
    e = build(recipe)
    specs = {s["name"]: s for s in e._recipe_specs}
    side = e._fg_fallback()
    for name in e.cfg.data.dataset:
        if (tag != "train" and name in train) or (only is not None and name not in only):
            continue
        try:
            r = one(e, name, specs[name], train_roles if tag == "train" else ["test", "val"])
        except Exception as err:
            r = {"error": f"{type(err).__name__}: {str(err)[:300]}"}
        r["fallback_sidecar"] = side.get(name)
        prev = res.get(name)
        if prev:
            prev["sets"].append(tag)
            continue
        r["sets"] = [tag]
        res[name] = r
    if tag == "train":
        train = set(e.cfg.data.dataset)
print("FGLEV " + json.dumps(res))
'''


FALLBACK = r'''
import json, os, sys, logging
from omegaconf import OmegaConf, open_dict
logging.disable(logging.WARNING)
import experiment as X
sys.path.insert(0, "tools")
import target_fg

cfg0, sets = OmegaConf.load(sys.argv[1]), json.loads(sys.argv[2])
out = {}
for tag, recipe in sets:
    cfg = cfg0.copy()
    with open_dict(cfg):
        cfg.data.processes_file = os.path.abspath(recipe)
        cfg.data.source = "recipes"
    e = X.AmplitudeExperiment(cfg)
    X.resolve_target_keys(e.cfg)
    X.resolve_model_block(e.cfg)
    e._resolve_recipe_config()
    for name in e.cfg.data.dataset:
        try:
            pdgs, path = e._fg_legs_path(name)
            if path is None:
                raise target_fg.NoFg(f"{name}: no diagram sidecar")
            target_fg.load_process(name, registry_pdgs=tuple(pdgs), path=path)
            why = None
        except target_fg.NoFg as err:
            why = str(err)
        except Exception as err:
            why = f"ERROR {type(err).__name__}: {str(err)[:200]}"
        out.setdefault(name, {"sets": [], "why": why})["sets"].append(tag)
print("FGFB " + json.dumps(out))
'''


def fallback(config=SMOKE):
    sys.path.insert(0, ROOT)
    from analysis.common.readers import site_python
    sets = [["train", TRAIN]] + [[k, v] for k, v in HELD.items()]
    res = site_python(FALLBACK, [config, "'" + json.dumps(sets) + "'"], "FGFB", job=True, timeout=600,
                      job_timeout=1800)
    json.dump({"config": config, "processes": res}, open(os.path.join(HERE, "data", "fg_fallback.json"), "w"), indent=0)
    from collections import defaultdict
    for role, keep in (("train", lambda r: "train" in r["sets"]), ("held-out", lambda r: "train" not in r["sets"])):
        r = {k: v for k, v in res.items() if keep(v)}
        by = defaultdict(list)
        for k, v in sorted(r.items()):
            if v["why"]:
                by[family(v["why"])].append(k)
        print(f"{role}: {len(r)} processes, {sum(map(len, by.values()))} keep F_R")
        for f, ks in by.items():
            print(f"  {f}: {len(ks)}: {' '.join(ks)}")


def fetch(config=SMOKE, only=None, out=OUT, roles=("val", "test")):
    """only: the process names to read (None: all); roles: the pools a training process is read from, in order"""
    sys.path.insert(0, ROOT)
    import subprocess
    from analysis.common.readers import site_python
    head = subprocess.run(["git", "-C", ROOT, "log", "-1", "--format=%h", "--", "tools/target_fg.py", "tools/target_fg_ufo.json", "experiment.py", "mg5_pipeline_final.py", "data_mmap.py", "analysis/fg_preproc/fg_levels.py"], capture_output=True, text=True).stdout.strip()
    sets = [["train", TRAIN]] + [[k, v] for k, v in HELD.items()]
    # the last commit of the code read rides along (an unread argument) so a later checkout's read is a new job, not an earlier one's result
    res = site_python(REMOTE, [config, "5000", "'" + json.dumps(sets) + "'",
                               "'" + json.dumps(sorted(only)) + "'" if only else "all", "'" + json.dumps(list(roles)) + "'",
                               head], "FGLEV", job=True, timeout=600, job_timeout=10800)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"config": config, "nev": 5000, "roles": list(roles), "commit": head, "processes": res},
              open(out, "w"), indent=0)
    summary(out)


EXT = os.path.join(HERE, "data", "fg_ext30.json")


def ext30(config=SMOKE):
    """D919's check: the 30 processes F_g did not define before its extension (data/fg_fallback.json: 16 loop-induced,
    6 Z', 6 2HDM training processes and 2 held-out probes), T_R and T_g on their training events (held-out: test)"""
    fb = json.load(open(os.path.join(HERE, "data", "fg_fallback.json")))["processes"]
    fetch(config, only=[k for k, v in fb.items() if v["why"]], out=EXT, roles=("train", "val"))


def family(reason):
    """the fallback reason's class: the NoFg message without the process name and its particulars"""
    r = reason.split(": ", 1)[1]
    return r.split(" [")[0].split(" with ")[0] if r else r


def summary(path=OUT):
    from collections import Counter, defaultdict
    d = json.load(open(path))["processes"]
    for role, keep in (("train", lambda r: "train" in r["sets"]), ("held-out", lambda r: "train" not in r["sets"])):
        r = {k: v for k, v in d.items() if keep(v)}
        err = {k: v["error"] for k, v in r.items() if "error" in v}
        fb = {k: v["fallback"] for k, v in r.items() if v.get("fallback")}
        mism = [k for k, v in r.items() if "error" not in v and v.get("fallback") != v.get("fallback_sidecar")]
        print(f"{role}: {len(r)} processes, {len(err)} errors, {len(fb)} keep F_R, {len(mism)} run/sidecar mismatches "
              f"{mism[:10]}, {sum(not v.get('finite', True) for v in r.values())} non-finite")
        for e, c in Counter(err.values()).most_common(8):
            print(f"  error {c} x {e[:150]}")
        by = defaultdict(list)
        for k, v in sorted(fb.items()):
            by[family(v)].append(k)
        for f, ks in by.items():
            print(f"  F_R kept, {f}: {len(ks)}: {' '.join(ks)}")


def moved(before=os.path.join(HERE, "data", "fg_levels_before_ext.json"), after=OUT, tol=1e-6):
    """the processes whose median T_g the extension moved, by what it changed for them: F_g newly defined (loop-induced,
    Z', 2HDM: F_R before), a top among the legs (card: m_t 172.5, the heavy-quark masses and widths), a b among the
    legs but no top (card: massless b, no b Yukawa), neither; each with how many moved by more than tol and the
    median |shift| of those"""
    import numpy as np
    a, b = (json.load(open(f))["processes"] for f in (before, after))
    out = {}
    for n, v in b.items():
        u, p = a[n], {abs(i) for i in v["pdgs"]}
        k = ("F_g newly defined" if u.get("fallback") else "top among the legs" if 6 in p else
             "b among the legs, no top" if 5 in p else "neither")
        role = "train" if "train" in v["sets"] else "held out"
        d = abs(v["T_g"][2] - u["T_g"][2])
        out.setdefault((role, k), []).append(d)
    slug = {"F_g newly defined": "new", "top among the legs": "top", "b among the legs, no top": "b", "neither": "neither"}
    last = {}
    for (role, k), d in sorted(out.items()):
        d = np.array(d)
        m = d[d > tol]
        r = {"n": len(d), "moved": int(len(m)), "med_abs_shift": round(float(np.median(m)), 3) if len(m) else 0.0,
             "max_abs_shift": round(float(m.max()), 3) if len(m) else 0.0}
        print(json.dumps({"role": role, "class": k, **r}))
        last.setdefault(role.replace(" ", "_"), {})[slug[k]] = r
    tr = [n for n, v in b.items() if "train" in v["sets"]]
    last["train"]["kinds"] = {"loop_induced": sum(n.endswith("_loop") for n in tr), "zp": sum(n.startswith("v4_zp_") for n in tr),
                              "thdm": sum(n.startswith("v4_thdm_") for n in tr), "one_loop": sum(n.endswith("_nlo") for n in tr),
                              "heavy_quark": sum("__mt" in n for n in tr), "all": len(tr)}
    print(json.dumps(last))   # the last {...} line: what docs/results.tex quotes (tools/verify_claims.py)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["fetch"] and len(a) <= 2:
        fetch(*a[1:])
    elif a[:1] == ["ext30"] and len(a) <= 2:
        ext30(*a[1:])
    elif a[:1] == ["fallback"] and len(a) <= 2:
        fallback(*a[1:])
    elif a == ["summary"]:
        summary()
    elif a == ["moved"]:
        moved()
    else:
        sys.exit(__doc__)
