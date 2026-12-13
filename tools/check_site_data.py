"""Is this site's data ready for a recipe run? Read-only; seconds once its check plan is cached (below).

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
--warm only builds and caches the check plan (a CPU job `site sync` submits: projects.toml post_sync_job).
--paths prints every pool's files instead (the .npy, its .recipe.json and its .alphas.npy where present, `POOL <path>`, prebuilt or not), and
every sidecar found (`SIDECAR <path>`), deduplicated over the recipes, for sizing and `site copy`; then the bytes present
in all and per part (`PRESENT_train|val|test|diagrams`).
Used by sites/setup.sh --verify, so `site pick` only picks a site that can run the catalog."""
import importlib.util, json, os, sys, sysconfig
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DEFAULT = ["recipes/catalog_v4_train.yaml"]   # the catalog in use (catalog_v4, D130); catalog_v3 deleted by the user's decision, catalog_v2 (D110), Daniel's (D131)
SEED = 42                      # data.seed of every catalog run
# what checks to make (each pool's path, recipe id, whether it needs alpha_s) is a function of the code, the recipes and
# the path variables only, ~40 s of CPU (catalog loads, recipe ids); it is cached keyed on the (size, mtime) of every
# file it read and those variables, and the filesystem checks themselves always run (verify: >180 s on CC, 2026-12-13)
CACHE = os.environ.get("AMP_SITE_DATA_CACHE") or os.path.join(ROOT, ".check_site_data_cache.json")
ENV_KEYS = ("DATA_DIR", "SCRATCH", "WORK", "SWEEP_DIR", "CCORCH_SITE")

LIST = "--list" in sys.argv[1:]
PATHS = "--paths" in sys.argv[1:]
WARM = "--warm" in sys.argv[1:]   # build and cache the plan only (site sync, so the next verify is warm)
ARGS = [a for a in sys.argv[1:] if a not in ("--list", "--paths", "--alphas", "--warm")]
SPECS = [s if os.path.isabs(s) else os.path.join(ROOT, s) for s in (ARGS or DEFAULT)]


def env_key():
    # JOBSCRATCH (per job) places train pools only where SCRATCH is unset (datagen.train_cache_dir)
    keys = ENV_KEYS + (() if os.environ.get("SCRATCH") else ("JOBSCRATCH",))
    return {k: v for k, v in sorted(os.environ.items()) if k in keys or k.startswith("AMP_")}


def stamp(f):
    try:
        st = os.stat(f)
        return [st.st_size, st.st_mtime_ns]
    except OSError:
        return None


def cached_plan():
    try:
        for e in json.load(open(CACHE)):
            if e["specs"] == SPECS and e["env"] == env_key() and all(stamp(f) == s for f, s in e["files"].items()):
                return e["plan"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def save_plan(plan, opened):
    # the interpreter's and the env's packages are left out (the env is checked live); a file it tried and did not
    # find is keyed too (stamp None), so its appearing rebuilds the plan
    lib = tuple(os.path.join(p, "") for p in {sys.prefix, sys.base_prefix, *sysconfig.get_paths().values()} if p)
    files = {os.path.abspath(f) for f in opened} | {getattr(m, "__file__", None) or "" for m in list(sys.modules.values())}
    files = {f for f in files if f.startswith("/") and "__pycache__" not in f
             and not f.startswith(lib + ("/proc/", "/dev/", "/sys/"))} | set(SPECS)
    entry = {"specs": SPECS, "env": env_key(), "files": {f: stamp(f) for f in sorted(files)}, "plan": plan}
    try:
        old = [e for e in json.load(open(CACHE)) if e.get("specs") != SPECS or e.get("env") != env_key()]
    except (OSError, ValueError):
        old = []
    tmp = f"{CACHE}.{os.getpid()}.tmp"
    try:
        json.dump(([entry] + old)[:8], open(tmp, "w"))
        os.replace(tmp, CACHE)
    except OSError:   # a read-only checkout only loses the cache
        pass


def build_plan():
    """[{spec, n, checks: [...]}] for every recipe; each check is a pool (path, recipe id, alpha_s need), its
    default-share variant where it has one, or a process's diagram sidecar candidates"""
    opened = []
    # the files it opens and the directories it lists (mg5_pipeline_final globs recipes/ for catalogs)
    sys.addaudithook(lambda ev, a: ev in ("open", "os.listdir", "os.scandir") and a and isinstance(a[0], str)
                     and opened.append(a[0]))
    import yaml, copy
    import datagen
    import mg5_pipeline_final as mg

    # every pool a data.target_physics_orders run reads needs <pool>.alphas.npy unless its alpha_s power is 0
    # (experiment.py's waiver); always checked: rebuilt pools lost theirs unseen (E-extrap_explain, 2026-11-29)
    def needs_alphas(name, rec):
        if rec.get("per_event_alphas") is True:
            return True
        try:
            return int(mg.order_vector(mg.PROCESSES[name])[2]) != 0
        except Exception:
            return False

    _registry = copy.deepcopy(mg.PROCESSES)
    plan = []
    for spec in SPECS:
        # each recipe from the same registry: register_recipe_processes writes a recipe's sampling onto the shared
        # entries, which would otherwise carry into the next recipe and change its pools' recipe ids
        mg.PROCESSES.clear(); mg.PROCESSES.update(copy.deepcopy(_registry))
        doc = yaml.load(open(spec), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
        procs = doc["processes"] if isinstance(doc, dict) else doc
        # as training does: scan variants into the registry, the recipe's sampling onto every
        # entry (both are part of a pool's recipe id)
        mg.register_recipe_processes(procs, default_sampling=doc.get("sampling") if isinstance(doc, dict) else None)
        n_key = {"train": "n_train", "val": "n_val", "test": "n_test"}
        checks = []
        for p in procs:
            for role in ("train", "val", "test"):
                if int(p[n_key[role]]) == 0:   # a role the recipe gives no events (HD4/HD5, EE4: test only) has no pool
                    continue
                rec = mg.variable_energy_recipe(p["name"], float(p["sqrts"][0]), float(p["sqrts"][1]),
                                                int(p[n_key[role]]), role=role, seed=SEED)
                c = {"label": f"{p['name']}/{role}", "role": role, "path": mg.recipe_output_path(rec, datagen.dest_for_role(role)),
                     "rid": mg.recipe_id(rec), "alphas": needs_alphas(p["name"], rec)}
                if float((rec.get("sampling") or {}).get("f_default", 0)) > 0:
                    # a default-share mixture is composed at load (mix_compose.py) when its pool is not stored: its
                    # catalog_v4 pool and the default source's lhe pools must be here instead
                    import mix_compose
                    with mix_compose._Swap(p["name"], mix_compose.control_config(p["name"])):
                        r1 = mg.variable_energy_recipe(p["name"], float(p["sqrts"][0]), float(p["sqrts"][1]),
                                                       int(p[n_key[role]]), role=role, seed=SEED)
                        c["composed"] = {"path": mg.recipe_output_path(r1, datagen.dest_for_role(role)),
                                         "rid": mg.recipe_id(r1), "alphas": needs_alphas(p["name"], r1)}
                    src = mg.sampling_policy(mg.PROCESSES[p["name"]], role)["default_source"]
                    c["shares"] = [{"label": f"{nm}/{role} (default share of {p['name']})", "path": p2, "rid": mg.recipe_id(r2)}
                                   for nm, r2, p2 in mg.default_share_pools(src, role, SEED)]
                checks.append(c)
            checks.append({"name": p["name"], "cars": [os.path.join(ROOT, "data", "diagrams", f"{c}.diagrams.json")
                           for c in ((mg.PROCESSES.get(p["name"]) or {}).get("diagrams_of"), p["name"], p.get("base")) if c]})
        plan.append({"spec": spec, "n": len(procs), "checks": checks})
    return plan, opened


def is_cached(path, rid):   # datagen._is_cached, without importing datagen (its catalog loads are the slow part)
    if not os.path.exists(path):
        return False
    try:
        with open(path + ".recipe.json") as f:
            return json.load(f).get("recipe_id") == rid
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def pool_files(path):
    """a pool's files a run reads: the .npy, its .recipe.json, and its per-event alpha_s sidecar where there is one"""
    al = path[:-len(".npy")] + ".alphas.npy"
    return [path, path + ".recipe.json"] + ([al] if os.path.exists(al) else [])


def npy_rows(f):
    """the first dimension of a .npy, read from its header (a memmap of a large pool costs far more on network storage)"""
    with open(f, "rb") as fh:
        v = np.lib.format.read_magic(fh)
        if v in ((1, 0), (2, 0)):
            return (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(fh)[0][0]
    return np.load(f, mmap_mode="r").shape[0]


def check(c):
    """(uncached, noalphas, nosidecar, [(file, part)]) of one check, read from the filesystem"""
    if "cars" in c:
        cars = [f for f in c["cars"] if os.path.exists(f)]
        return [], [], ([] if cars else [c["name"]]), [(f, "diagrams") for f in cars] if PATHS else []
    uncached, noalphas, files = [], [], []
    pool = c
    if "composed" in c and not is_cached(c["path"], c["rid"]):
        pool = dict(c["composed"], label=c["label"])
        for s in c["shares"]:
            files += [(f, c["role"]) for f in pool_files(s["path"])] if PATHS else []
            if not is_cached(s["path"], s["rid"]):
                uncached.append(s["label"])
    path = pool["path"]
    files += [(f, c["role"]) for f in pool_files(path)] if PATHS else []
    al = path[:-len(".npy")] + ".alphas.npy"
    if not is_cached(path, pool["rid"]):
        uncached.append(pool["label"])
    elif pool["alphas"] and not os.path.exists(al):
        noalphas.append(pool["label"])
    elif pool["alphas"] and npy_rows(al) != ((pool_stub(path) or {}).get("shape") or [npy_rows(path)])[0]:
        noalphas.append(f"{pool['label']} (alpha_s sidecar of another length than its pool)")
    return uncached, noalphas, [], files


def main():
    ok = True
    global np, pool_stub
    import numpy as np
    from keyed_aug import pool_stub
    plan = cached_plan()
    if plan is None:
        plan, opened = build_plan()
        save_plan(plan, opened)
    if WARM:
        print(f"plan cached: {sum(len(r['checks']) for r in plan)} checks")
        return 0
    ex = ThreadPoolExecutor(64)   # stat/open on network storage (sps, lustre, EOS): latency-bound, in parallel
    # what a training run imports, and what every DyHPO sweep's run_trial imports on top; lloca.mup exists only
    # in the mup-parametrization build (requirements.txt), not in the PyPI release. Its parents' imports (torch:
    # 24 s on JZ's lustre) overlap the pool checks; after the plan, whose build imports torch itself (no two threads
    # importing it)
    env = ex.submit(lambda: [m for m in ("torch", "lloca", "lloca.mup", "lgatr.layers.slim_layers", "xformers", "gpytorch",
                                         "sklearn", "scipy") if importlib.util.find_spec(m) is None])
    results = [list(ex.map(check, r["checks"])) for r in plan]
    env_missing = env.result()
    ex.shutdown()
    if env_missing:
        print(f"env: missing {' '.join(env_missing)}"); ok = False
    seen = {}   # file -> the part it belongs to (train, val, test, diagrams)
    for r, res in zip(plan, results):
        uncached, noalphas, nosidecar = [], [], []
        for u, a, s, files in res:
            uncached += u; noalphas += a; nosidecar += s
            for f, part in files:
                if f not in seen:
                    seen[f] = part; print(f"{'SIDECAR' if part == 'diagrams' else 'POOL'} {f}")
        line = f"{os.path.basename(r['spec'])}: {r['n']} processes"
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
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
