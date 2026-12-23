"""The memmap cache of a training recipe that shares processes with catalog_v4_train.yaml (some left out, a few added),
made from the cache of catalog_v4_train.yaml that is on the site (its training pools are not: only their identity
stubs), inside the job that trains on it.

    python analysis/fg_preproc/compose_cache.py CHUNK    CHUNK: the job_seed_batch.sh line file of the run

The run's own command (sweep/run_trial.py build_command, as sweep/run_fixed_hp.py builds it) is run as a cache prebuild
with data_mmap's two builders replaced: a process the parent cache holds is copied from it, a new one is built from its
pools by data_mmap's own builder. Keys, locks, canaries and the pools' identities stay data_mmap's. A process counts as
held only if its pools are the parent's by identity; refused unless the parent holds derived inputs made with this
run's target (orders, sidecars, masses and F_g cards compared process by process).
The cache goes to the run's data.memmap_dir (the chunk sets /dev/shm, so nothing is added to the shared disk). A chunk
without one is prebuilt as it is into the shared cache (job_prebuild.sh: the parent's derived inputs under a new target).
"""
import glob
import json
import os
import runpy
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(ROOT, "sweep")]
import data_mmap as D  # noqa: E402

BASE, FEAT = D._build_base, D._build_features
PARENT_RECIPE = os.path.join(ROOT, "recipes", "catalog_v4_train.yaml")   # the processes of the cache on the site
BASE_COLS = ("amp", "rs", "alphas")   # per event; mom and pdg are per particle, evp is the row of each event's first particle


def part(doc, names, all_names):
    """a features key doc's per-process entries cut to `names`, without F_g's hash of all its processes' cards"""
    ix = [all_names.index(n) for n in names]
    out = json.loads(json.dumps(doc))
    if out["phys"] and "fg" in out["phys"]:
        out["phys"][out["phys"].index("fg") + 1] = None
    if out["orders_in"] is not None:
        out["orders_in"] = [out["orders_in"][i] for i in ix]
    if out["offshell"]:
        for k in ("sidecars", "internal_masses"):
            if out["offshell"][k] is not None:
                assert len(out["offshell"][k]) == len(all_names), k
                out["offshell"][k] = [out["offshell"][k][i] for i in ix]
    return out


def card(exp, name):
    sys.path[:0] = [os.path.join(ROOT, "tools")]
    import target_fg
    return target_fg.run_card(exp, name)


def parent_specs():
    from tools.pool_physics import load_recipe_specs
    return load_recipe_specs(PARENT_RECIPE)[0]


def same_factor(exp, fdoc, names, pdoc, pnames, old):
    """whether the parent's derived inputs of the `old` processes are this run's: every entry of the two key docs equal
    on them, and F_g's cards (the parent's hash covers all its processes, so it is recomputed over them)"""
    if part(fdoc, old, names) != part(pdoc, old, pnames):
        return False
    if not (fdoc["phys"] and "fg" in fdoc["phys"]):
        return True
    pexp = SimpleNamespace(_recipe_specs=parent_specs())
    return pdoc["phys"][pdoc["phys"].index("fg") + 1] == D._fg_key(pexp, pnames) \
        and all(card(exp, n) == card(pexp, n) for n in old)


def parent_of(kdoc, root):
    """(dir, meta, the run's processes it holds) of the cache under root holding the most of the run's processes: the
    same pools by identity in every role, and the same format"""
    best = None
    for mp in sorted(glob.glob(os.path.join(root, "*", "*", "meta.json"))):
        meta = json.load(open(mp))
        k = meta["key_doc"]
        if any(k[x] != kdoc[x] for x in ("format", "roles", "particle_order")):
            continue
        ids = lambda d: {n: [[d[x][r][i] for r in d["roles"]] for x in ("pools", "alphas")] for i, n in enumerate(d["names"])}
        a, b = ids(kdoc), ids(k)
        old = [n for n in kdoc["names"] if n in b and a[n] == b[n]]
        if old and (best is None or len(old) > len(best[2])):
            best = (os.path.dirname(mp), meta, old)
    if best is None:
        raise SystemExit(f"compose_cache: no cache under {root} holds any of this recipe's pools")
    return best


def cut(doc, names):
    """a base key doc cut to `names`"""
    ix = [doc["names"].index(n) for n in names]
    f = lambda d: {r: [v[i] for i in ix] for r, v in d.items()}
    return {**doc, "names": list(names), "pools": f(doc["pools"]), "alphas": f(doc["alphas"])}


def install(root):
    found = {}

    def build_base(exp, c, d, need, key_doc):
        par, pmeta, old = parent_of(key_doc, root)
        found.update(par=par, old=old)
        new = [n for n in c["names"] if n not in old]
        print(f"COMPOSE {len(old)} processes from {par}, {len(new)} built from their pools: {new}", flush=True)
        with tempfile.TemporaryDirectory(dir=d) as sub:
            nmeta = BASE(exp, {**c, "names": new}, sub, need, cut(key_doc, new)) if new else {"segs": [], "built": pmeta["built"]}
            src = {**{(s["role"], s["name"]): (par, s) for s in pmeta["segs"]},
                   **{(s["role"], s["name"]): (sub, s) for s in nmeta["segs"]}}
            _, M, N = D._base_bytes(need, c["names"], c["roles"], c["paths"])
            maps = {p: {a: D._open(p, a) for a in ("mom", "pdg", *BASE_COLS)} for p in ([par, sub] if new else [par])}
            out = {a: D._alloc(os.path.join(d, a + ".npy"), v.dtype, ((M if a in ("mom", "pdg") else N), *v.shape[1:]))
                   for a, v in maps[par].items()}
            evp = D._alloc(os.path.join(d, "evp.npy"), np.int64, (N,))
            segs, pb, eb = [], 0, 0
            for r in c["roles"]:
                for n in c["names"]:
                    p, s = src[(r, n)]
                    k, P = need[(r, n)], s["P"]
                    assert s["n"] >= k, f"{r}/{n}: {p} holds {s['n']} events, the run reads {k}"
                    for a, o in out.items():
                        w, x0, y0 = (P, s["p0"], pb) if a in ("mom", "pdg") else (1, s["ev0"], eb)
                        o[y0:y0 + k * w] = maps[p][a][x0:x0 + k * w]
                    evp[eb:eb + k] = pb + np.arange(k, dtype=np.int64) * P
                    segs.append({**s, "ev0": eb, "n": int(k), "p0": pb})
                    pb += k * P
                    eb += k
            for a in (*out.values(), evp):
                a.flush()
            del maps
        assert (pb, eb) == (M, N)
        return {"key_doc": key_doc, "segs": segs, "M": int(M), "N": int(N), "has_alphas": True,
                "canary": D._canary(d, [*out, "evp"]), "built": nmeta["built"], "by": D._job_tag()}

    def build_features(exp, c, d, meta, fd, fkey_doc, want_offshell):
        par, old = found["par"], found["old"]
        pmeta = json.load(open(os.path.join(par, "meta.json")))
        fdir = next((os.path.dirname(f) for f in sorted(glob.glob(os.path.join(par, "feat_*", "meta.json")))
                     if same_factor(exp, fkey_doc, list(c["names"]), json.load(open(f))["key_doc"],
                                    pmeta["key_doc"]["names"], old)), None)
        if fdir is None:
            raise SystemExit(f"compose_cache: {par} has no derived inputs of this run's target for its processes")
        pseg = {(s["role"], s["name"]): s for s in pmeta["segs"]}
        # the new processes by data_mmap's own builder (it allocates every row), then the old ones' rows copied in
        fmeta = FEAT(exp, c, d, {**meta, "segs": [s for s in meta["segs"] if s["name"] not in old]}, fd, fkey_doc, want_offshell)
        for a in fmeta["canary"]:
            o = np.load(os.path.join(fd, a + ".npy"), mmap_mode="r+")
            x = D._open(fdir, a)
            for s in meta["segs"]:
                if s["name"] in old:
                    e = pseg[(s["role"], s["name"])]["ev0"]
                    o[s["ev0"]:s["ev0"] + s["n"]] = x[e:e + s["n"]]
            o.flush()
        print(f"COMPOSE derived inputs of {len(old)} processes from {fdir}", flush=True)
        return {**fmeta, "canary": D._canary(fd, list(fmeta["canary"]))}

    D._build_base, D._build_features = build_base, build_features


def main(chunk):
    import yaml
    import siteconf
    from run_fixed_hp import _val
    from run_trial import build_command
    lines = [x.split() for x in open(chunk) if x.strip()]
    assert len(lines) == 1, f"{chunk}: one run a chunk"
    cfg_path, name, steps, *hp = lines[0]
    cfg = siteconf.resolve(yaml.safe_load(open(cfg_path)))
    cfg["sweep_name"] = "zz_mmap_prebuild"
    cmd = build_command(cfg, {k: _val(v) for k, v in (x.split("=", 1) for x in hp)}, "null", 0, "null", int(steps),
                        increment_steps=int(steps))
    if any(x.startswith("++data.memmap_dir=") for x in hp):      # none: a plain prebuild into the shared cache
        install(os.path.join(os.environ["SCRATCH"], "amp_mmap_cache"))
    # as scripts/job_mmap_prebuild.sh: the run's own overrides as a prebuild, in a run dir of its own
    sys.argv = [cmd[1], *cmd[2:], "++data.memmap_prebuild=true", f"run_name=compose_{os.environ.get('SLURM_JOB_ID', os.getpid())}",
                "training.num_workers=0"]
    runpy.run_path(cmd[1], run_name="__main__")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
