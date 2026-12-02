"""extrap_explain step 1, the CC side of scripts/job_extrap_copy.sh: the arms read, their one-process recipes, and the
collect step (CPU, in the job).
    copy_collect.py arms | parent <arm> | mismatch <arm>      the job's loop
    copy_collect.py recipes <out>                             <out>/recipes/<name>.yaml and <arm>.{own,at,train}
    copy_collect.py collect <out>                             COLLECT {json} and the compact arrays after __B64__
collect, per arm: (1) reproduction: each own read of a held-out H against the stored GPU read of the same model
(t equal per event, then the rms of q new - q stored; the CPU path is trusted only below 1e-3); (2) per layer the
linear CKA of the per-event mean token between H on its events and N on the same events (paired by pool row), and
between N on H's events and N on its own events is not paired, so not read; (3) per layer the cosine of the centred
process-mean token of H (and of N on H's events) against every training process's (train_emb, 200 events each; centred
by the mean over the training processes): the 5 nearest and N's rank; (4) per read t, q, logF, s, pool_row and the
momenta of the scored rows (H's and N's own pools) as float32, base64 npz.
"""
import base64, glob, io, json, os, re, sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "analysis", "extrap_explain"))
from neighbour_pools import PAIRS, SWAP  # noqa: E402
from common.readers import find_pool  # noqa: E402

DC = [p for p in PAIRS if p[0].startswith("dc_") and p not in SWAP]
V4 = [p for p in PAIRS if p[0].startswith("v4_")]
SHORT = "runs/catalog_norm_short/{}/sigma_stage"
# arm: parent run dir, the pairs it reads, its training recipe, the stored GPU reads of its held-out probes
ARMS = {
    "DlessIn": (SHORT.format("DlessIn"), DC, "recipes/catalog_daniel_train.yaml", ["zz_catalog_norm_short_DlessIn_sigstage"]),
    "DlessInNoDiag": (SHORT.format("DlessInNoDiag"), DC, "recipes/catalog_daniel_train.yaml",
                      ["zz_catalog_norm_short_DlessInNoDiag_sigstage"]),
    "DlessInOrd": (SHORT.format("DlessInOrd"), DC, "recipes/catalog_daniel_train.yaml",
                   ["zz_catalog_norm_short_DlessInOrd_sigstage"]),
    "DlessInOrd_notop": (SHORT.format("DlessInOrd_notop"), DC, "recipes/catalog_daniel_train_notop.yaml",
                         ["zz_catalog_norm_short_DlessInOrd_notop_sigstage_top"]),
    # step 4, the reverse copy test: DlessIn trained with g g -> t t~ H in and the five q q~ -> t t~ H out
    "DlessIn_swaptth": (SHORT.format("DlessIn_swaptth"), SWAP, "recipes/catalog_daniel_train_swaptth.yaml", []),
    "v4_trial1262": ("runs/catalog_v4_long/best_cov_v4_long_hpo8_cc_68224_trial_1262/sigma_stage", V4,
                     "recipes/catalog_v4_default25_train.yaml",
                     [f"zz_v4_long_best_cov_v4_long_hpo8_cc_68224_trial_1262/{a}" for a in ("H3", "H1")]),
    # the particle-ID / quantum-number pair of catalog_v4 (fig:pidqn), same recipe and steps, the embedding the only change
    "v4_pid": ("runs/catalog_v4_long/v4_het_default25_w8_x1_pidqn_pid/sigma_stage", V4, "recipes/catalog_v4_default25_train.yaml",
               [f"zz_v4_long_v4_het_default25_w8_x1_pidqn_pid/{a}" for a in ("H3", "H1")]),
    "v4_qn": ("runs/catalog_v4_long/v4_het_default25_w8_x1_pidqn_qn/sigma_stage", V4, "recipes/catalog_v4_default25_train.yaml",
              [f"zz_v4_long_v4_het_default25_w8_x1_pidqn_qn/{a}" for a in ("H3", "H1")]),
}
CATS = ["recipes/catalog_daniel_all.yaml", "recipes/catalog_v4_default25_train.yaml"] + sorted(
    glob.glob(os.path.join(ROOT, "recipes/catalog_v4_heldout_H*.yaml")))


def entries(path):
    d = yaml.safe_load(open(os.path.join(ROOT, path)))
    return d["processes"] if isinstance(d, dict) else d


def header(path):
    """A recipe's top-level keys but its process list (catalog_v4's default `sampling`, part of each pool's recipe id:
    an entry copied without it names another pool)."""
    d = yaml.safe_load(open(os.path.join(ROOT, path)))
    return {k: v for k, v in d.items() if k != "processes"} if isinstance(d, dict) else {}


def put(path, text):
    """Write atomically: parallel arm jobs rewrite the same recipe files (same content) while others read them."""
    tmp = f"{path}.{os.getpid()}.tmp"
    open(tmp, "w").write(text)
    os.replace(tmp, path)


def no_train(e):
    """A recipe entry read without its train pool (none is kept on CC): the probe's own target statistics come from
    its val pool instead (rebuild_run.stand_in_role), which q and mse_logm2_real do not depend on."""
    return {**e, "n_train": 0}


def at_entry(e):
    """N's entry for its read at H's events: without the default share, so the read loads the relabelled pool, stored
    under N's catalog_v4 pool name (mix_compose.control_config), instead of composing a mixture of it with N's own
    default-source events at load (ee4c23c8: e+e- -> W+ W- at u u~ -> W+ W- read /tmp/amp_mix_compose)."""
    s = {k: v for k, v in (e.get("sampling") or {}).items() if k not in ("f_default", "default_source")}
    return {**e, "sampling": s} if "sampling" in e else e


def train_recipe(out, arm):
    """<arm>_train.yaml: the arm's whole training list, read in one build; refused, naming them, when this site lacks
    a val pool or a per-event alpha_s file of it (a cut list would change the parent's per-dataset preprocessing)."""
    r = os.path.join(out, "recipes"); os.makedirs(r, exist_ok=True)
    es = entries(ARMS[arm][2])
    keep = [e for e in es if find_pool(e["name"], role="val", any_window=True)]
    assert len(keep) == len(es), (f"TRAIN_RECIPE {arm}: no val pool here for "
                                  f"{sorted(e['name'] for e in es if e not in keep)}: restore them first")
    # a target divided by its coupling monomial needs each event's alpha_s (<pool>.alphas.npy) unless the alpha_s power
    # is 0 (experiment._init_data_recipes); checked here so a missing one is named before the long build
    import omegaconf
    if omegaconf.OmegaConf.load(os.path.join(ROOT, ARMS[arm][0], "config.yaml")).data.get("target_physics_orders"):
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        import pool_physics
        import mg5_pipeline_final as mg
        specs, d = pool_physics.load_recipe_specs(os.path.join(ROOT, ARMS[arm][2]))
        mg.register_recipe_processes(specs, default_sampling=pool_physics.recipe_sampling(d))
        ok = [e for e in keep if os.path.exists(find_pool(e["name"], role="val", any_window=True)[:-4] + ".alphas.npy")
              or int(mg.order_vector(mg.PROCESSES[e["name"]])[2]) == 0]
        # refused, never dropped: the parent's per-dataset preprocessing needs its whole list, and a cut list would
        # shift every read on it (repo-reviewer on 7f5135d98)
        assert len(ok) == len(keep), (f"TRAIN_RECIPE {arm}: no per-event alpha_s (.alphas.npy) for the val pools of "
                                      f"{sorted(e['name'] for e in keep if e not in ok)}: restore them first")
    f = os.path.join(r, arm + "_train.yaml")                                          # one build of the whole list
    put(f, yaml.safe_dump({**header(ARMS[arm][2]), "processes": [no_train(e) for e in keep]}))
    put(os.path.join(r, arm + ".train"), f)


def recipes(out):
    r = os.path.join(out, "recipes"); os.makedirs(r, exist_ok=True)
    pool = {}
    for c in CATS:
        hd = header(c)
        for e in entries(c):
            pool.setdefault(e["name"], (hd, e))
    pairs = json.load(open(os.path.join(out, "neighbour_pools.json")))
    ok = {f"{p['N']}_at_{p['H']}" for p in pairs if "data_dir" in p}
    for arm, (_, prs, train, _) in ARMS.items():
        names = sorted({x for p in prs for x in p})
        for hd, e in [pool[n] for n in names]:
            put(os.path.join(r, e["name"] + ".yaml"), yaml.safe_dump({**hd, "processes": [no_train(e)]}))
            put(os.path.join(r, e["name"] + "_at.yaml"), yaml.safe_dump({**hd, "processes": [no_train(at_entry(e))]}))
        put(os.path.join(r, arm + ".own"), " ".join(os.path.join(r, n + ".yaml") for n in names))
        put(os.path.join(r, arm + ".at"), " ".join(f"{n}_at_{h}" for h, n in prs if f"{n}_at_{h}" in ok))
        if os.path.exists(os.path.join(ROOT, ARMS[arm][0], "config.yaml")):   # an arm still training has no config yet
            train_recipe(out, arm)
    print(f"recipes: {len(os.listdir(r))} files; pairs built {sorted(ok)}")


def cka(x, y):
    x = x - x.mean(0); y = y - y.mean(0)
    return float(np.linalg.norm(y.T @ x) ** 2 / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))


def load(f):
    with np.load(f, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def pool_path(z, p, out, arm):
    """The read's pool; a default-share mixture composed at load lives in the read job's node-local TMPDIR, gone by
    collect (d8ae7146), so it is composed again here from the same recipe and data seed (mix_compose, deterministic)."""
    path = str(z["pool"])
    if os.path.exists(path) or os.path.basename(os.path.dirname(path)) != "amp_mix_compose":
        return path
    import omegaconf
    sys.path.insert(0, ROOT)
    import datagen
    import mg5_pipeline_final as mg
    spec = yaml.safe_load(open(os.path.join(out, "recipes", p + ".yaml")))
    mg.register_recipe_processes(spec["processes"], default_sampling=spec.get("sampling"))
    e = {x["name"]: x for x in spec["processes"]}[p]; lo, hi = map(float, e["sqrts"])
    seed = int(omegaconf.OmegaConf.load(os.path.join(ROOT, ARMS[arm][0], "config.yaml")).data.get("seed", 42))
    role = str(z["split"]) if "split" in z and str(z["split"]) else "val"
    new = datagen.ensure_dataset(p, lo, hi, int(e["n_" + role]), role, seed, require_cache=True)
    assert os.path.basename(new) == os.path.basename(path), (new, path)
    return new


def nearest(v, names, T, mu, nbrs):
    """per layer, the 5 training processes whose centred process-mean token (T, (P, L, C); mu their mean) has the
    largest cosine with v - mu (v (L, C)), and the rank of each of nbrs that is a training process"""
    v = v - mu; Tc = T - mu
    cos = np.einsum("lc,plc->pl", v, Tc) / (np.linalg.norm(v, axis=1)[None] * np.linalg.norm(Tc, axis=2) + 1e-30)
    return [{"top5": [[names[i], round(float(cos[i, l]), 3)] for i in np.argsort(-cos[:, l])[:5]],
             "rank_of_N": {n: int(np.sum(cos[:, l] > cos[names.index(n), l])) + 1 for n in sorted(set(nbrs) & set(names))}}
            for l in range(cos.shape[1])]


def train_means(d):
    """an arm's training-process mean tokens (train stage, 200 events each): names, (P, L, C), their mean"""
    tm = {os.path.basename(f)[:-4]: load(f)["emb"] for f in glob.glob(os.path.join(d, "train_emb", "*.npz"))}
    names = sorted(k for k, v in tm.items() if v.ndim == 2)
    T = np.stack([tm[k] for k in names]) if names else None
    return names, T, (T.mean(0) if T is not None else None)


# step 3, extra legs: Daniel's 40 2->4 probes (a trained 2->3 parent plus a gluon or photon; the exact parent at the
# Catani-Seymour-mapped event is analysis/catalog_daniel/data/factorised_2to4/<probe>.npz, its first 2000 val rows) read
# per event with their parents; catalog_v4's multiplicity sets H2, H2p5 and the top set H3 read as process means
LEGS_DC = "recipes/catalog_2to4_heldout_orders.yaml"
LEGS_V4 = [f"recipes/catalog_v4_heldout_{s}.yaml" for s in ("H2", "H2p5", "H3")]


def legs_parent(p):
    """the n-leg process a held-out probe adds one particle to (Daniel's 2->4: 'parent'; catalog_v4: 'why' =
    '<parent>+<x>'), None when none is recorded"""
    sys.path.insert(0, ROOT)
    import mg5_pipeline_final as mg
    c = mg.PROCESSES.get(p, {})
    m = re.fullmatch(r"(v4_\w+)\+[a-z]+", str(c.get("why", "")))
    return c.get("parent") or (m.group(1) if m else None)


LEGS_V4E_K = 6   # step 5: the catalog_v4 per-event probes in K chunks (one pools job, per arm one own and one atmap job each)


def legs_v4_probes():
    """step 5: every catalog_v4 H2 / H2p5 process whose parent ('why' = '<parent>+<x>') is a training process, as
    (probe, parent, extra pdg)"""
    train = {e["name"] for e in entries("recipes/catalog_v4_default25_train.yaml")}
    pdg = {"g": 21, "a": 22, "z": 23, "h": 25}
    sys.path.insert(0, ROOT)
    import mg5_pipeline_final as mg
    out = []
    for f in LEGS_V4[:2]:
        for e in entries(f):
            par = legs_parent(e["name"])
            if par in train:
                out.append((e["name"], par, pdg[str(mg.PROCESSES[e["name"]]["why"]).rsplit("+", 1)[1]]))
    return out


def legs_recipes(out):
    r = os.path.join(out, "recipes"); os.makedirs(r, exist_ok=True)
    pool = {}
    for c in CATS + [LEGS_DC]:
        hd = header(c)
        for e in entries(c):
            pool.setdefault(e["name"], (hd, e))
    probes = [e["name"] for e in entries(LEGS_DC)]
    parents = [legs_parent(p) for p in probes]
    assert all(parents), [p for p, q in zip(probes, parents) if not q]
    for n in probes + parents:
        hd, e = pool[n]
        put(os.path.join(r, n + ".yaml"), yaml.safe_dump({**hd, "processes": [no_train(e)]}))
    put(os.path.join(r, "legs_dc.probes"), " ".join(os.path.join(r, n + ".yaml") for n in probes))
    put(os.path.join(r, "legs_dc.parents"), " ".join(os.path.join(r, n + ".yaml") for n in sorted(set(parents))))
    put(os.path.join(r, "legs_dc.atmap"), " ".join(f"{q}_at_{p}" for p, q in zip(probes, parents)))   # <P>_at_<probe>
    # step 5: catalog_v4 per event, every read on the plain val pool (at_entry: no default mixture composed at load), the
    # one build_legs maps, so probe row i and mapped parent row i are one event
    v4 = legs_v4_probes()
    for n in {x for p, q, _ in v4 for x in (p, q)}:
        hd, e = pool[n]
        put(os.path.join(r, n + ".yaml"), yaml.safe_dump({**hd, "processes": [no_train(at_entry(e))]}))
    # every probe of one parent in one chunk: two jobs never build the same parent's standalone at once
    # (datagen.ensure_backend has no lock); parents dealt to the least-filled chunk, largest families first
    fam = {}
    for x in v4:
        fam.setdefault(x[1], []).append(x)
    chunks = [[] for _ in range(LEGS_V4E_K)]
    for q in sorted(fam, key=lambda q: (-len(fam[q]), q)):
        min(chunks, key=len).extend(fam[q])
    for c in range(LEGS_V4E_K):
        ch = chunks[c]
        put(os.path.join(r, f"legs_v4e.{c}.names"), " ".join(p for p, _, _ in ch))
        put(os.path.join(r, f"legs_v4e.{c}.own"), " ".join(os.path.join(r, n + ".yaml") for n in
                                                          [p for p, _, _ in ch] + sorted({q for _, q, _ in ch})))
        put(os.path.join(r, f"legs_v4e.{c}.atmap"), " ".join(f"{q}_at_{p}" for p, q, _ in ch))
    hds = [header(f) for f in LEGS_V4]
    assert all(h == hds[0] for h in hds), "the held-out recipes' headers differ"
    put(os.path.join(r, "legs_v4.yaml"), yaml.safe_dump({**hds[0], "processes": [no_train(e) for f in LEGS_V4 for e in entries(f)]}))
    print(f"legs recipes: {len(probes)} probes, {len(set(parents))} parents, "
          f"{sum(len(entries(f)) for f in LEGS_V4)} catalog_v4 held-out processes")


def collect_legs(out):
    """per arm: each read's per-layer nearest training processes and its parent's rank; per Daniel read t, q, logF,
    pool_row (the copy-for-legs analysis is local, analysis/extrap_explain/legs_test.py)"""
    res, arr = {"pools": [r for f in sorted(glob.glob(os.path.join(out, "legs_*pools*.json"))) for r in json.load(open(f))]}, {}
    for arm in ARMS:
        d = os.path.join(out, arm)
        names, T, mu = train_means(d)
        a = res.setdefault(arm, {"nearest": {}, "parent": {}})
        # the parent read at its probe's mapped events (legs_at_<probe>/<parent>.npz): the copy reference in target space
        for f in sorted(glob.glob(os.path.join(d, "legs_at_*", "*.npz"))):
            z = load(f); probe = os.path.basename(os.path.dirname(f))[len("legs_at_"):]; P = os.path.basename(f)[:-4]
            assert f"/data_{P}_at_{probe}/" in str(z["pool"]), (f, str(z["pool"]))      # the mapped pool, never P's own
            for k in ("t", "q", "logF", "pool_row"):
                arr[f"{arm}|at_{probe}|{P}|{k}"] = z[k]
        for kind in ("legs_own", "legs_proc"):
            for f in sorted(glob.glob(os.path.join(d, kind, "*.npz"))):
                z = load(f); p = os.path.basename(f)[:-4]; par = legs_parent(p)
                a["parent"][p] = par
                if T is not None and z["emb"].ndim in (2, 3):
                    v = z["emb"].astype(np.float32).mean(0) if z["emb"].ndim == 3 else z["emb"]
                    a["nearest"][p] = nearest(v, names, T, mu, {par} if par else set())
                if kind == "legs_own":
                    for k in ("t", "q", "logF", "pool_row"):
                        arr[f"{arm}|{p}|{k}"] = z[k]
    print("LEGS " + json.dumps(res))
    buf = io.BytesIO(); np.savez_compressed(buf, **arr)
    print("__B64__"); print(base64.b64encode(buf.getvalue()).decode())


def collect(out):
    S = os.environ["SCRATCH"]; res = {"pairs": json.load(open(os.path.join(out, "neighbour_pools.json")))}; arr = {}
    for arm, (_, prs, _, stored) in ARMS.items():
        d = os.path.join(out, arm); a = res.setdefault(arm, {"repro": {}, "cka": {}, "nearest": {}})
        names, T, mu = train_means(d)                                                  # T (P, L, C)
        reads = {("own", os.path.basename(f)[:-4]): f for f in glob.glob(os.path.join(d, "own", "*.npz"))}
        reads.update({(os.path.basename(os.path.dirname(f)), os.path.basename(f)[:-4]): f
                      for f in glob.glob(os.path.join(d, "at_*", "*.npz"))})
        Z = {k: load(f) for k, f in reads.items()}
        for (kind, p), z in Z.items():
            key = f"{arm}|{kind}|{p}"
            # N@H must be read from the relabelled pool, never N's own (AMP_FROZEN_DIR unset read N's own: 5ea1e7f6..b40f1d6d)
            assert kind == "own" or str(z["pool"]).startswith(os.path.join(out, f"data_{p}_{kind}")), (key, str(z["pool"]))
            m = np.zeros(0, np.float32)
            if kind == "own" and z["pool_row"].size and str(z["pool"]):
                rows = np.load(pool_path(z, p, out, arm), mmap_mode="r")[np.asarray(z["pool_row"])]
                n = (rows.shape[1] - 1) // 5
                # the recomposed rows are the scored ones: their label is the read's truth (tree pools, no reshift)
                if "amp_mix_compose" in str(z["pool"]) and z["t"].size:
                    lm = z["t"] - z["logF"] if z["logF"].size else z["t"]       # t - logF is log|M|^2 (zero_shot_parent)
                    d = np.abs(np.log(np.abs(rows[:, -1])) - lm)
                    assert np.max(d) < 1e-3, (key, float(np.max(d)))
                m = np.asarray(rows[:, :4 * n], np.float32).reshape(-1, n, 4)
            for k in ("t", "q", "logF", "s", "pool_row"):
                arr[f"{key}|{k}"] = z[k]
            arr[f"{key}|mom"] = m
            if kind == "own":
                for s in stored:
                    f = os.path.join(S, s, p + ".npz")
                    if os.path.exists(f):
                        o = load(f)
                        same = o["t"].shape == z["t"].shape and np.allclose(o["t"], z["t"], atol=1e-4)
                        a["repro"][p] = {"stored": s, "t_equal": bool(same),
                                         "rms_q": float(np.sqrt(np.mean((o["q"] - z["q"]) ** 2))) if same and o["q"].size else None}
                        break
            if mu is not None and z["emb"].ndim == 3:
                nbrs = {n for h, n in prs if h == p or kind == f"at_{h}"}
                a["nearest"][f"{kind}|{p}"] = nearest(z["emb"].astype(np.float32).mean(0), names, T, mu, nbrs)
        for h, n in prs:
            zh, zn = Z.get(("own", h)), Z.get((f"at_{h}", n))
            if zh is None or zn is None or zh["emb"].ndim != 3:
                continue
            _, ih, jn = np.intersect1d(zh["pool_row"], zn["pool_row"], return_indices=True)
            a["cka"][f"{n}_at_{h}"] = {"n": int(len(ih)), "per_layer": [cka(zh["emb"][ih, l].astype(np.float64),
                                                                            zn["emb"][jn, l].astype(np.float64))
                                                                        for l in range(zh["emb"].shape[1])]}
    print("COLLECT " + json.dumps(res))
    buf = io.BytesIO(); np.savez_compressed(buf, **arr)
    print("__B64__"); print(base64.b64encode(buf.getvalue()).decode())


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "arms":
        print(" ".join(ARMS))
    elif cmd == "parent":   # EXTRAP_PARENT: another checkpoint of the arm's setup (a D395 smoke's sigma stage)
        print(os.environ.get("EXTRAP_PARENT") or os.path.join(ROOT, ARMS[sys.argv[2]][0]))
    elif cmd == "check_parent":   # the parent exists and its training recipe (the held-out roles depend on it)
        import omegaconf
        d = os.path.join(ROOT, ARMS[sys.argv[2]][0])
        c = omegaconf.OmegaConf.load(os.path.join(d, "config.yaml"))
        print(json.dumps({"arm": sys.argv[2], "parent": d, "ckpt": os.path.exists(os.path.join(d, "models")),
                          "processes_file": str(c.data.get("processes_file")), "use_PIDs": bool(c.data.get("use_PIDs")),
                          "use_diagrams": c.model.get("use_diagrams", c.data.get("use_diagrams"))}))
    elif cmd == "train_recipe":
        train_recipe(sys.argv[3], sys.argv[2])
    elif cmd == "recipes":
        recipes(sys.argv[2])
    elif cmd == "collect":
        collect(sys.argv[2])
    elif cmd == "legs_recipes":
        legs_recipes(sys.argv[2])
    elif cmd == "legs_v4_smoke":   # step 5's smoke probes: the first +g with light beams, +Z, and b-beam probe
        v4 = legs_v4_probes(); sys.path.insert(0, ROOT)
        import mg5_pipeline_final as mg
        bb = lambda p: any(abs(int(q)) == 5 for q in mg.PROCESSES[p]["pdg_ids"][:2])
        print(" ".join(next(p for p, _, x in v4 if f(p, x)) for f in (lambda p, x: x == 21 and not bb(p),
                                                                      lambda p, x: x == 23, lambda p, x: bb(p))))
    elif cmd == "collect_legs":
        collect_legs(sys.argv[2])
    elif cmd == "check_at":   # before the v4 pairs rerun: each N@H recipe names the relabelled pool, and a mixture own read rebuilds
        sys.path.insert(0, ROOT)
        import datagen
        import mg5_pipeline_final as mg
        out = sys.argv[2]; r = os.path.join(out, "recipes"); bad = 0
        pool = {}
        for c in CATS:   # only the N@H recipes this check reads (recipes() also builds every arm's 1153-process list: > 15 min)
            hd = header(c)
            for e in entries(c):
                pool.setdefault(e["name"], (hd, e))
        for _, n in V4:
            hd, e = pool[n]
            put(os.path.join(r, n + "_at.yaml"), yaml.safe_dump({**hd, "processes": [no_train(at_entry(e))]}))
        for h, n in V4:
            if not os.path.isdir(os.path.join(out, f"data_{n}_at_{h}")):   # refused by neighbour_pools' self-check
                print("CHECK_AT", json.dumps({"pair": f"{n}_at_{h}", "refused": True})); continue
            spec = yaml.safe_load(open(os.path.join(r, n + "_at.yaml")))
            mg.register_recipe_processes(spec["processes"], default_sampling=spec.get("sampling"))
            e = spec["processes"][0]; lo, hi = map(float, e["sqrts"])
            rec = mg.variable_energy_recipe(n, lo, hi, int(e["n_val"]), role="val", seed=42)
            f = mg.recipe_output_path(rec, os.path.join(out, f"data_{n}_at_{h}"))
            ok = datagen._is_cached(f, mg.recipe_id(rec)) and not float((rec.get("sampling") or {}).get("f_default", 0))
            bad += not ok
            print("CHECK_AT", json.dumps({"pair": f"{n}_at_{h}", "pool": f, "cached": ok}))
        for f in sorted(glob.glob(os.path.join(out, "v4_trial1262", "own", "*.npz"))):
            z = load(f); p = os.path.basename(f)[:-4]
            if "amp_mix_compose" in str(z["pool"]):
                rows = np.load(pool_path(z, p, out, "v4_trial1262"), mmap_mode="r")[np.asarray(z["pool_row"])]
                lm = z["t"] - z["logF"] if z["logF"].size else z["t"]
                d = float(np.max(np.abs(np.log(np.abs(rows[:, -1])) - lm)))
                bad += not d < 1e-3
                print("CHECK_REBUILD", json.dumps({"read": p, "max_abs_dlog": d}))
        sys.exit(1 if bad else 0)
