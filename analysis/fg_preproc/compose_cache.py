"""The memmap cache of catalog_v4_train.yaml plus a few processes, made from the cache of catalog_v4_train.yaml that is
on the site (its training pools are not: only their identity stubs), inside the job that trains on it.

    python analysis/fg_preproc/compose_cache.py CHUNK    CHUNK: the job_seed_batch.sh line file of the run

The run's own command (sweep/run_trial.py build_command, as sweep/run_fixed_hp.py builds it) is run as a cache prebuild
with data_mmap's two builders replaced: a process of the parent cache is copied from it, a new one is built from its
pools by data_mmap's own builder. Keys, locks, canaries and the pools' identities stay data_mmap's. Refused unless the
parent holds every old process's pools by identity, and its derived inputs under the very key this configuration gives
the old processes (target, orders, sidecars, masses, F_g cards).
The cache goes to the run's data.memmap_dir (the chunk sets /dev/shm, so nothing is added to the shared disk). A chunk
without one is prebuilt as it is into the shared cache (job_prebuild.sh: the parent's derived inputs under a new target).
"""
import json
import os
import runpy
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(ROOT, "sweep")]
import data_mmap as D  # noqa: E402

BASE, FEAT = D._build_base, D._build_features
BASE_COLS = ("amp", "rs", "alphas")   # per event; mom and pdg are per particle, evp is the row of each event's first particle


def restrict(doc, names):
    """a base key doc cut to `names`: the doc data_mmap.base_key_doc gives a recipe of these processes alone"""
    ix = [doc["names"].index(n) for n in names]
    cut = lambda d: {r: [v[i] for i in ix] for r, v in d.items()}
    return {**doc, "names": list(names), "pools": cut(doc["pools"]), "alphas": cut(doc["alphas"])}


def restrict_features(exp, fdoc, all_names, names):
    """a features key doc cut to `names` (its per-process lists; F_g's part is the hash of the processes' cards)"""
    ix = [all_names.index(n) for n in names]
    out = json.loads(json.dumps(fdoc))
    if out["phys"] and "fg" in out["phys"]:
        out["phys"][out["phys"].index("fg") + 1] = D._fg_key(exp, names)
    if out["orders_in"] is not None:
        out["orders_in"] = [out["orders_in"][i] for i in ix]
    if out["offshell"]:
        for k in ("sidecars", "internal_masses"):
            if out["offshell"][k] is not None:
                assert len(out["offshell"][k]) == len(all_names), k
                out["offshell"][k] = [out["offshell"][k][i] for i in ix]
    return out


def parent_of(kdoc, root):
    """(dir, meta, its process names) of the cache under root whose pools are the old processes' (every name but the
    trailing new ones), found by its key"""
    for n_old in range(len(kdoc["names"]) - 1, 0, -1):
        kd = os.path.join(root, D._hash(restrict(kdoc, kdoc["names"][:n_old])))
        for dn in sorted(os.listdir(kd)) if os.path.isdir(kd) else []:
            mp = os.path.join(kd, dn, "meta.json")
            if not dn.startswith(".") and os.path.exists(mp):
                return os.path.join(kd, dn), json.load(open(mp)), kdoc["names"][:n_old]
    raise SystemExit(f"compose_cache: no cache under {root} of a leading part of this recipe's processes")


def install(root):
    found = {}

    def build_base(exp, c, d, need, key_doc):
        par, pmeta, old = parent_of(key_doc, root)
        found.update(par=par, old=old)
        new = [n for n in c["names"] if n not in old]
        print(f"COMPOSE {len(old)} processes from {par}, {len(new)} built from their pools: {new}", flush=True)
        with tempfile.TemporaryDirectory(dir=d) as sub:
            nmeta = BASE(exp, {**c, "names": new}, sub, need, restrict(key_doc, new))
            src = {**{(s["role"], s["name"]): (par, s) for s in pmeta["segs"]},
                   **{(s["role"], s["name"]): (sub, s) for s in nmeta["segs"]}}
            _, M, N = D._base_bytes(need, c["names"], c["roles"], c["paths"])
            maps = {p: {a: D._open(p, a) for a in ("mom", "pdg", *BASE_COLS)} for p in (par, sub)}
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
        fdir = os.path.join(par, "feat_" + D._hash(restrict_features(exp, fkey_doc, list(c["names"]), old)))
        if not os.path.exists(os.path.join(fdir, "meta.json")):
            raise SystemExit(f"compose_cache: {par} has no derived inputs under this run's key for its processes ({fdir})")
        pseg = {(s["role"], s["name"]): s for s in json.load(open(os.path.join(par, "meta.json")))["segs"]}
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
