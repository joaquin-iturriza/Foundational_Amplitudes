"""Is this site's data ready for a recipe run? Read-only, a few seconds.

For every process of each recipe: the train/val/test pools are prebuilt (the check a
`data.require_cache=true` run makes before it touches a GPU), and the diagram sidecar
exists (data/diagrams/<process>.diagrams.json, resolved through the recipe's `base` for a
scan variant, as the off-shellness masks and the target propagators resolve it; without it
those features are silently off for that process). Also that the env has the packages
a run and a sweep trial import. Prints one line per recipe and exits non-zero if anything is missing.
    python tools/check_site_data.py [--list] [recipes/<spec>.yaml ...]     (default: the catalog recipe)
--list prints every pool not prebuilt, one `MISSING <process>/<role>` line each, after the recipe's line.
Each pool whose recipe says per_event_alphas true, or whose entry's alpha_s power is not 0, must carry <pool>.alphas.npy
(what a run with data.target_physics_orders reads); --list lists the ones without (`NOALPHAS <process>/<role>`).
--paths prints every pool's files instead (the .npy, its .recipe.json and its .alphas.npy where present, `POOL <path>`, prebuilt or not), and
every sidecar found (`SIDECAR <path>`), deduplicated over the recipes, for sizing and `site copy`; then the bytes present
in all and per part (`PRESENT_train|val|test|diagrams`).
Used by sites/setup.sh --verify, so `site pick` only picks a site that can run the catalog."""
import importlib.util, os, sys
import yaml
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DEFAULT = ["recipes/catalog_v4_train.yaml"]   # the catalog in use (catalog_v4, D130); catalog_v3 deleted by the user's decision, catalog_v2 (D110), Daniel's (D131)
SEED = 42                      # data.seed of every catalog run

ok = True
LIST = "--list" in sys.argv[1:]
# every pool a data.target_physics_orders run reads needs <pool>.alphas.npy unless its alpha_s power is 0 (experiment.py's
# waiver); always checked (--alphas kept as a no-op): rebuilt pools lost theirs unseen (E-extrap_explain, 2026-11-29)
def needs_alphas(name, rec):
    import mg5_pipeline_final as mg
    if rec.get("per_event_alphas") is True:
        return True
    try:
        return int(mg.order_vector(mg.PROCESSES[name])[2]) != 0
    except Exception:
        return False
PATHS = "--paths" in sys.argv[1:]
ARGS = [a for a in sys.argv[1:] if a not in ("--list", "--paths", "--alphas")]
seen = {}   # file -> the part it belongs to (train, val, test, diagrams)


def pool_files(path):
    """a pool's files a run reads: the .npy, its .recipe.json, and its per-event alpha_s sidecar where there is one"""
    al = path[:-len(".npy")] + ".alphas.npy"
    return [path, path + ".recipe.json"] + ([al] if os.path.exists(al) else [])
# what a training run imports, and what every DyHPO sweep's run_trial imports on top; lloca.mup exists only
# in the mup-parametrization build (requirements.txt), not in the PyPI release
env_missing = [m for m in ("torch", "lloca", "lloca.mup", "lgatr.layers.slim_layers", "xformers", "gpytorch", "sklearn", "scipy")
               if importlib.util.find_spec(m) is None]
if env_missing:
    print(f"env: missing {' '.join(env_missing)}"); ok = False
import datagen
import mg5_pipeline_final as mg
import copy
import numpy as np
from keyed_aug import pool_stub
_registry = copy.deepcopy(mg.PROCESSES)
for spec in ARGS or DEFAULT:
    # each recipe from the same registry: register_recipe_processes writes a recipe's sampling onto the shared
    # entries, which would otherwise carry into the next recipe and change its pools' recipe ids
    mg.PROCESSES.clear(); mg.PROCESSES.update(copy.deepcopy(_registry))
    doc = yaml.safe_load(open(os.path.join(ROOT, spec)))
    procs = doc["processes"] if isinstance(doc, dict) else doc
    # as training does: scan variants into the registry, the recipe's sampling onto every
    # entry (both are part of a pool's recipe id)
    mg.register_recipe_processes(procs, default_sampling=doc.get("sampling") if isinstance(doc, dict) else None)
    n_key = {"train": "n_train", "val": "n_val", "test": "n_test"}
    uncached, nosidecar, noalphas = [], [], []
    for p in procs:
        for role in ("train", "val", "test"):
            if int(p[n_key[role]]) == 0:   # a role the recipe gives no events (HD4/HD5, EE4: test only) has no pool
                continue
            rec = mg.variable_energy_recipe(p["name"], float(p["sqrts"][0]), float(p["sqrts"][1]),
                                            int(p[n_key[role]]), role=role, seed=SEED)
            path = mg.recipe_output_path(rec, datagen.dest_for_role(role))
            if float((rec.get("sampling") or {}).get("f_default", 0)) > 0 and not datagen._is_cached(path, mg.recipe_id(rec)):
                # a default-share mixture is composed at load (mix_compose.py): its catalog_v4 pool and the default
                # source's lhe pools must be here instead
                import mix_compose
                with mix_compose._Swap(p["name"], mix_compose.control_config(p["name"])):
                    rec = mg.variable_energy_recipe(p["name"], float(p["sqrts"][0]), float(p["sqrts"][1]),
                                                    int(p[n_key[role]]), role=role, seed=SEED)
                    path = mg.recipe_output_path(rec, datagen.dest_for_role(role))
                src = mg.sampling_policy(mg.PROCESSES[p["name"]], role)["default_source"]
                for nm, r2, p2 in mg.default_share_pools(src, role, SEED):
                    if PATHS:   # the composed mixture reads these, so sizing and site copy need them too
                        for f in pool_files(p2):
                            if f not in seen:
                                seen[f] = role; print(f"POOL {f}")
                    if not datagen._is_cached(p2, mg.recipe_id(r2)):
                        uncached.append(f"{nm}/{role} (default share of {p['name']})")
            if PATHS:
                for f in pool_files(path):
                    if f not in seen:
                        seen[f] = role; print(f"POOL {f}")
            if not datagen._is_cached(path, mg.recipe_id(rec)):
                uncached.append(f"{p['name']}/{role}")
            elif needs_alphas(p["name"], rec) and not os.path.exists(path[:-len(".npy")] + ".alphas.npy"):
                noalphas.append(f"{p['name']}/{role}")
            elif needs_alphas(p["name"], rec) and (len(np.load(path[:-len(".npy")] + ".alphas.npy", mmap_mode="r"))
                                                   != ((pool_stub(path) or {}).get("shape") or np.load(path, mmap_mode="r").shape)[0]):
                noalphas.append(f"{p['name']}/{role} (alpha_s sidecar of another length than its pool)")
        cars = [f for f in (os.path.join(ROOT, "data", "diagrams", f"{c}.diagrams.json")
                            for c in ((mg.PROCESSES.get(p["name"]) or {}).get("diagrams_of"), p["name"], p.get("base"))
                            if c) if os.path.exists(f)]
        if PATHS:
            for f in cars:
                if f not in seen:
                    seen[f] = "diagrams"; print(f"SIDECAR {f}")
        if not cars:
            nosidecar.append(p["name"])
    line = f"{os.path.basename(spec)}: {len(procs)} processes"
    if uncached:
        line += f", {len(uncached)} pools not prebuilt (e.g. {', '.join(uncached[:3])})"; ok = False
    if noalphas:
        line += f", {len(noalphas)} pools without per-event alpha_s (e.g. {', '.join(noalphas[:3])})"; ok = False
    if nosidecar:
        line += f", {len(nosidecar)} without a diagram sidecar (e.g. {', '.join(nosidecar[:3])})"; ok = False
    print(line + ("" if (uncached or nosidecar or noalphas) else ", pools prebuilt, sidecars present"))
    if LIST:
        for u in uncached:
            print(f"MISSING {u}")
        for u in noalphas:
            print(f"NOALPHAS {u}")
if PATHS:   # what is on this site of the listed files: count and bytes
    have = [f for f in seen if os.path.exists(f)]
    print(f"PRESENT {len(have)} of {len(seen)} files, {sum(os.path.getsize(f) for f in have) / 1e9:.2f} GB")
    for part in ("train", "val", "test", "diagrams"):
        fs = [f for f in have if seen[f] == part]
        print(f"PRESENT_{part} {len(fs)} files, {sum(os.path.getsize(f) for f in fs) / 1e9:.3f} GB")
sys.exit(0 if ok else 1)
