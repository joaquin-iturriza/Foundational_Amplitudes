"""Runs that read a stale per-event alpha_s (extrap_explain step 8): 278 catalog_v4 train _smix pools carried a 10000-row
<pool>.alphas.npy left from an earlier pool (analysis/extrap_explain/data/stale_alphas_train.json). A run read it when
data.target_physics_orders or data.alphas_input was on, its recipe read that plain pool (an entry with a default share,
sampling.f_default > 0, is composed at load with alpha_s recomputed from its rows: mix_compose.alphas_of_rows), and at
most 10000 rows of it were loaded (more failed on the length check). One line per such run config.
    python tools/stale_alphas_runs.py [root ...]    (default: the local artifact mirror and this site's runs, results and sweeps)
"""
import glob, json, os, sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STALE = {f.rsplit("_", 4)[0]: f for f in json.load(open(os.path.join(ROOT, "analysis/extrap_explain/data/stale_alphas_train.json")))}
SIDE_ROWS = 10000


def _int(x):
    return None if x in (None, "null", "none", "None") else int(x)


def affected(cfg_path):
    """[(process, rows read)] of the stale pools this run config read at their stale alpha_s"""
    try:
        d = (yaml.safe_load(open(cfg_path)) or {}).get("data") or {}
    except (OSError, yaml.YAMLError):
        return []
    if not (d.get("target_physics_orders") or d.get("alphas_input")) or not d.get("processes_file"):
        return []
    rp = str(d["processes_file"]).replace("${oc.env:PROJECT_DIR}", ROOT).replace("${PROJECT_DIR}", ROOT)
    rp = rp if os.path.isabs(rp) and os.path.exists(rp) else os.path.join(ROOT, "recipes", os.path.basename(rp))
    try:
        procs = (yaml.safe_load(open(rp)) or {}).get("processes") or []
    except (OSError, yaml.YAMLError):
        return [("recipe unreadable: " + rp, None)]
    cap = _int(d.get("train_subsample"))
    out = []
    for e in procs:
        if e.get("name") not in STALE or float((e.get("sampling") or {}).get("f_default") or 0) > 0:
            continue
        n = min(x for x in (_int(e.get("n_train")), cap, 10 ** 9) if x is not None)
        if n and n <= SIDE_ROWS:
            out.append((e["name"], n))
    return out


if __name__ == "__main__":
    roots = sys.argv[1:]
    if not roots:
        import siteconf
        from tools.cache_guard import ARTIFACTS
        roots = sorted({ARTIFACTS, siteconf.RESULTS_DIR, siteconf.SWEEP_DIR, os.path.join(siteconf.PROJECT_DIR, "runs")})
    n = 0
    for r in roots:
        for c in glob.iglob(os.path.join(r, "**", "config.yaml"), recursive=True, include_hidden=True)  # a trial's .hydra/config.yaml:
            n += 1
            a = affected(c)
            if a:
                print("STALE_ALPHAS " + json.dumps({"config": c, "pools": a}), flush=True)
    print(f"read {n} run configs under {roots}")
