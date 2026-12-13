#!/usr/bin/env python3
"""Remove the mass-scheme shift from stored one-loop pools (D111 on every pool; plan ladder_data_check).

Pools generated before the fix store (c0 + delta) x Born [x alpha_s/2pi with a prefactor], delta = C_F(3 ln(s/m^2)+5)
with m = nlo_virtual_pipeline.stored_shift_mass of the entry. The corrected pool stores stored - delta x Born [x the
same factor]: MadLoop's own c0 x Born, what the generator writes now.

    inventory                 every pool on this site (DATA_DIR and the train cache) of an entry that stored the shift:
                              one UNSHIFT_INV JSON line (path, rows, prefactor, sidecar state, corrected or not)
    run --part K --of N       on a site, the K-th of N shares of the inventory's uncorrected pools: build the entry's
                              MadLoop standalone, write the Born sidecar where none matches (born_of_pool with the
                              shift the pool stores: every row must reproduce to 1e-6), correct the pool, re-evaluate
                              N_CHECK rows of the corrected pool with the fixed evaluator (no shift) against it; the
                              original is kept beside as <pool>.shifted until that check passes, then deleted; one
                              manifest line per pool in $SCRATCH/zz_unshift/manifest_<K>.jsonl
"""
import argparse, glob, hashlib, json, os, subprocess, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

N_CHECK, TOL = 200, 1e-6     # TOL: par:v4_loop_born_events, re-evaluation reproduces to 1.4e-11


def _shifted_entries():
    import mg5_pipeline_final as mg
    import nlo_virtual_pipeline as nv
    out = {}
    for name, cfg in mg.PROCESSES.items():
        vb = cfg.get("virt_base")
        # catalog_v2-table entries too: the ladder and star recipes read some (uubar_ZZ_nlo, uubar_Zg_nlo)
        if cfg.get("kind") == "virt" and vb in nv.VIRT_PROCESSES:
            m = nv.stored_shift_mass(nv.VIRT_PROCESSES[vb])
            if m > 0:
                out[name] = (vb, m)
    # MadEvent pools labelled by a one-loop entry (lhe.label_virt, the HD5 probes) store that entry's shift too
    for name, cfg in mg.PROCESSES.items():
        lv = (cfg.get("lhe") or {}).get("label_virt")
        if lv in out:
            assert not mg.PROCESSES[lv].get("alphas_prefactor"), f"{name}: a prefactor label_virt needs its alpha_s rule here"
            out[name] = out[lv]
    return out


def _roots():
    import siteconf, datagen
    return [siteconf.DATA_DIR, datagen.train_cache_dir()]


def _sidecar_ok(pool):
    from keyed_aug import pool_identity
    from nlo_virtual_pipeline import born_path
    b = born_path(pool)
    if not (os.path.exists(b) and os.path.exists(b + ".json")):
        return False
    rec = json.load(open(b + ".json"))
    return rec.get("pool_identity") == pool_identity(pool)


def inventory():
    ent = _shifted_entries()
    rows, seen = [], set()
    for root in _roots():
        for side in glob.glob(os.path.join(root, "**", "*.recipe.json"), recursive=True):
            pool = side[:-len(".recipe.json")]
            if not pool.endswith(".npy") or not os.path.exists(pool) or os.path.realpath(pool) in seen:
                continue
            try:
                r = json.load(open(side))
            except (OSError, ValueError):
                continue
            if r.get("process") not in ent:
                continue
            seen.add(os.path.realpath(pool))
            n = int(np.load(pool, mmap_mode="r").shape[0])
            rows.append({"pool": pool, "process": r["process"], "virt_base": ent[r["process"]][0],
                         "m": ent[r["process"]][1], "rows": n, "role": r.get("role"),
                         "prefactor": bool(r.get("alphas_prefactor")), "alphas_mz": float(r.get("alphas_mz", 0.118)),
                         "derived": bool(r.get("derived_from")), "recipe_id": r.get("recipe_id"), "corrected": r.get("mass_shift") == "none",
                         "sidecar": _sidecar_ok(pool), "bytes": os.path.getsize(pool)})
    return rows


def caches(rows):
    """Each memmap cache (\$SCRATCH/amp_mmap_cache/<key>, data_mmap's key_doc.json) built on a shifted pool: its key, the
    shifted-entry processes whose key_doc identity carries a recipe id no corrected pool here has (`shifted`), how many
    such processes' identities do carry a corrected id (`n_corrected`), its size in GiB. A key built on the corrected
    pools (a later prebuild, or Jean Zay's copies) is not listed: mmap_shifted (tools/delete_debris.py) deletes what is."""
    ent, out = _shifted_entries(), []
    ok = {r["recipe_id"] for r in rows if r["corrected"]}
    for kd in glob.glob(os.path.join(os.environ.get("SCRATCH", ""), "amp_mmap_cache", "*", "key_doc.json")):
        try:
            doc = json.load(open(kd))
        except (OSError, ValueError):
            continue
        names = doc.get("names", [])
        ids = {n: [(doc.get("pools", {}).get(r) or [None] * len(names))[i] for r in doc.get("roles", [])]
               for i, n in enumerate(names) if n in ent}
        hit = sorted(n for n, v in ids.items() if any(not x or x[0] not in ok for x in v))
        if hit:
            d = os.path.dirname(kd)
            gib = sum(os.path.getsize(os.path.join(a, f)) for a, _, fs in os.walk(d) for f in fs) / 2 ** 30
            out.append({"key": os.path.basename(d), "shifted": hit, "n_corrected": len(ids) - len(hit),
                        "n_names": len(names), "gib": round(gib, 2)})
    return out


def readers():
    """The recipes under recipes/ that hold a shifted entry, and per such recipe the run and sweep-trial directories on
    this site whose config.yaml names it (data.processes_file; runs/ and \$SWEEP_DIR, any age): what read the shifted
    pools."""
    import re, yaml
    ent, rec = set(_shifted_entries()), {}
    for f in glob.glob(os.path.join(ROOT, "recipes", "*.yaml")):
        try:
            ps = (yaml.safe_load(open(f)) or {}).get("processes")
        except Exception:
            continue
        hit = [q["name"] for q in ps or [] if isinstance(q, dict) and q.get("name") in ent]
        if hit:
            rec[os.path.basename(f)] = hit
    pf = re.compile(r"^\s*processes_file:\s*(\S+)", re.M)
    roots = [os.path.join(ROOT, "runs")] + ([os.environ["SWEEP_DIR"]] if os.environ.get("SWEEP_DIR") else [])
    runs = {}
    for r in roots:
        for g in ("*/config.yaml", "*/*/config.yaml", "*/*/*/config.yaml"):
            for c in glob.glob(os.path.join(r, g)):
                for m in pf.findall(open(c, errors="replace").read()):
                    b = os.path.basename(m.strip("'\""))
                    if b in rec:
                        runs.setdefault(b, []).append(os.path.relpath(os.path.dirname(c), r))
    return {"recipes": {k: len(v) for k, v in rec.items()}, "runs": runs}


def _factor(sq, pre, amz):
    import mg5_pipeline_final as mg
    return mg.compute_alphas(sq, alphas_mz=amz) / (2 * np.pi) if pre else np.ones_like(sq)


def _born_of(vb, pool, out, **kw):
    a = [sys.executable, os.path.join(HERE, "nlo_virtual_pipeline.py"), vb, "--born-of", pool, "--out", out]
    if kw.get("n"):
        a += ["--n", str(kw["n"]), "--seed", "0"]
    else:
        a += ["--n", str(10 ** 12)]
    if kw.get("stored_shift"):
        a.append("--stored-shift")
    else:
        a.append("--no-mass-shift")   # the check: MadLoop's own finite part, whichever rule scheme_shift_mass has
    if kw.get("pre"):
        a.append("--alphas-prefactor")
    if abs(kw.get("amz", 0.118) - 0.118) > 1e-12:
        a += ["--alphas-mz", str(kw["amz"])]
    r = subprocess.run(a, capture_output=True, text=True)
    line = [l for l in r.stdout.splitlines() if l.startswith("BORN_OF_POOL ")]
    if r.returncode or not line:
        raise RuntimeError(f"born_of rc {r.returncode}: {(r.stderr or r.stdout)[-800:]}")
    return json.loads(line[-1][len("BORN_OF_POOL "):])


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def shift_term(d, born, m, pre, amz):
    """delta x Born x f per row of a pool: what the shifted pools stored on top of MadLoop's c0 x Born."""
    import nlo_conventions as C
    p = d[:, :8].reshape(-1, 2, 4).sum(1)
    s = p[:, 0] ** 2 - (p[:, 1:] ** 2).sum(1)          # nlo_madloop.evaluate's s, from the incoming pair
    return C.CF * (3.0 * np.log(s / m ** 2) + 5.0) * born * _factor(np.sqrt(s), pre, amz)


def unshift(d, born, m, pre, amz):
    """(the pool with its target column corrected, the median share |delta x Born x f / stored| removed)."""
    add = shift_term(d, born, m, pre, amz)
    new = np.array(d, dtype=np.float64, copy=True)
    new[:, -1] = d[:, -1] - add
    return new, float(np.median(np.abs(add / d[:, -1])))


def correct(e, workdir):
    """One pool: sidecar, correction, check; returns its manifest record."""
    import mg5_pipeline_final as mg
    from keyed_aug import pool_identity
    from nlo_virtual_pipeline import born_path
    pool, vb, m = e["pool"], e["virt_base"], e["m"]
    rec = {"pool": pool, "process": e["process"], "m": m, "t0": time.time()}
    tag = os.path.join(workdir, os.path.basename(pool)[:-len(".npy")])
    if not _sidecar_ok(pool):
        s = _born_of(vb, pool, tag + ".full.npz", stored_shift=True, pre=e["prefactor"], amz=e["alphas_mz"])
        rec["reproduce"] = {k: s.get(k) for k in ("n_unusable", "max_rel", "n_rel_above_1e-6")}
        if not s.get("sidecar"):
            rec["status"] = "no_sidecar"      # the stored pool does not reproduce: left as it is, traced by hand
            return rec
    else:
        # a Born sidecar alone does not show the pool stores the shift (a MadEvent pool labelled after the fix carries
        # no mass_shift stamp): N_CHECK rows must reproduce with it before anything is subtracted
        s = _born_of(vb, pool, tag + ".pre.npz", n=N_CHECK, stored_shift=True, pre=e["prefactor"], amz=e["alphas_mz"])
        rec["reproduce"] = {k: s.get(k) for k in ("n_unusable", "max_rel", "n_rel_above_1e-6")}
        if s["n_unusable"] or s["n_rel_above_1e-6"]:
            # labelled after the 11-28 fix: the same rows reproduce unshifted, so only the stamp and id are stale
            u = _born_of(vb, pool, tag + ".pre_unshifted.npz", n=N_CHECK, pre=e["prefactor"], amz=e["alphas_mz"])
            rec["reproduce_unshifted"] = {k: u.get(k) for k in ("n_unusable", "max_rel", "n_rel_above_1e-6")}
            if u["n_unusable"] or u["n_rel_above_1e-6"]:
                rec["status"] = "no_sidecar"
                return rec
            side = pool + ".recipe.json"
            r = json.load(open(side))
            assert mg.recipe_id(r) == r["recipe_id"], f"{side}: recipe_id does not recompute"
            r["mass_shift"] = "none"
            r["recipe_id"] = rec["recipe_id"] = mg.recipe_id(r)
            json.dump(r, open(side + ".tmp", "w"), indent=1)
            os.replace(side + ".tmp", side)
            json.dump({"pool_identity": pool_identity(pool), "n_rows": int(np.load(pool, mmap_mode="r").shape[0])},
                      open(born_path(pool) + ".json", "w"))
            rec["status"] = "already_unshifted"
            rec["wall_s"] = time.time() - rec.pop("t0")
            return rec
    d = np.load(pool)
    born = np.load(born_path(pool))
    assert born.shape == (d.shape[0],), (born.shape, d.shape)
    new, share = unshift(d, born, m, e["prefactor"], e["alphas_mz"])
    rec.update(sha_shifted=_sha(pool), n=int(d.shape[0]), median_shift_share=share)
    side = pool + ".recipe.json"
    r = json.load(open(side))
    # the sidecar's recipe must give its own id back, or the new id written below would not be the generator's
    assert mg.recipe_id(r) == r["recipe_id"], f"{side}: recipe_id does not recompute"
    orig = pool + ".shifted"
    os.replace(pool, orig)
    tmp = pool + ".tmp.npy"
    np.save(tmp, new)
    os.replace(tmp, pool)
    r["mass_shift"] = "none"
    r["recipe_id"] = mg.recipe_id(r)
    if isinstance(r.get("provenance"), dict):
        r["provenance"]["unshifted"] = {"by": "tools/unshift_pools.py", "m": m, "sha256_shifted": rec["sha_shifted"],
                                        "date": time.strftime("%Y-%m-%d")}
    rec["recipe_id"] = r["recipe_id"]
    c = _born_of(vb, pool, tag + ".check.npz", n=N_CHECK, pre=e["prefactor"], amz=e["alphas_mz"])
    rec["check"] = {k: c.get(k) for k in ("n_evaluated", "n_unusable", "max_rel", "n_rel_above_1e-6")}
    if c["n_unusable"] == 0 and c["n_rel_above_1e-6"] == 0:
        # the new id and the Born sidecar's identity go in only after the check: a failed pool never carries them
        json.dump(r, open(side + ".tmp", "w"), indent=1)
        os.replace(side + ".tmp", side)
        json.dump({"pool_identity": pool_identity(pool), "n_rows": int(d.shape[0])}, open(born_path(pool) + ".json", "w"))
        os.remove(orig)
        rec["status"] = "corrected"
    else:
        os.replace(pool, pool + ".unshifted")   # the corrected column kept for tracing; the stored pool back in place
        os.replace(orig, pool)
        rec["status"] = "check_failed"
    rec["wall_s"] = time.time() - rec.pop("t0")
    return rec


def revert_failed(workdir):
    """Pools left check_failed before correct() held the new id back until its check: the corrected file moved to
    <pool>.unshifted, the stored original (.shifted) back in place, its recipe.json and Born identity restored."""
    import mg5_pipeline_final as mg
    from keyed_aug import pool_identity
    from nlo_virtual_pipeline import born_path
    for f in sorted(glob.glob(os.path.join(workdir, "manifest_*.jsonl"))):
        for rec in (json.loads(l) for l in open(f) if l.startswith("{")):
            pool = rec["pool"]
            if rec.get("status") != "check_failed" or not os.path.exists(pool + ".shifted"):
                continue
            assert _sha(pool + ".shifted") == rec["sha_shifted"], pool   # before any move: a mismatch stays untouched
            os.replace(pool, pool + ".unshifted")
            os.replace(pool + ".shifted", pool)
            side = pool + ".recipe.json"
            r = json.load(open(side))
            r.pop("mass_shift", None)
            if isinstance(r.get("provenance"), dict):
                r["provenance"].pop("unshifted", None)
            r["recipe_id"] = mg.recipe_id(r)
            json.dump(r, open(side + ".tmp", "w"), indent=1)
            os.replace(side + ".tmp", side)
            n = int(np.load(pool, mmap_mode="r").shape[0])
            json.dump({"pool_identity": pool_identity(pool), "n_rows": n}, open(born_path(pool) + ".json", "w"))
            print("UNSHIFT_REVERTED " + json.dumps({"pool": pool, "recipe_id": r["recipe_id"]}), flush=True)


def run(part, of, workers, only=None):
    import datagen
    from concurrent.futures import ThreadPoolExecutor
    import fnmatch
    # the inventory is this site's: --of N splits this site's pools, never another site's
    todo = [e for e in inventory() if not e["corrected"] and (not only or fnmatch.fnmatch(e["process"], only))]
    # split by MadLoop base, never by pool: two jobs on one standalone would race on its param card. The split is
    # taken over the bases of the site's saved inventory.json when there is one, so a part resubmitted after others
    # finished gets the same bases (the live uncorrected set shrinks as parts end, and its slices shift)
    inv = os.path.join(os.environ["SCRATCH"], "zz_unshift", "inventory.json")
    pool_bases = json.load(open(inv))["pools"] if os.path.exists(inv) else todo
    bases = sorted({e["virt_base"] for e in pool_bases})[part::of]
    print(f"UNSHIFT bases ({'inventory.json' if os.path.exists(inv) else 'live'}): {bases}", flush=True)
    todo = sorted((e for e in todo if e["virt_base"] in bases), key=lambda e: e["pool"])
    workdir = os.path.join(os.environ["SCRATCH"], "zz_unshift")
    os.makedirs(workdir, exist_ok=True)
    print(f"UNSHIFT part {part}/{of}: {len(todo)} pools", flush=True)
    import mg5_pipeline_final as mg
    # a MadEvent pool's backend here is its labeller's MadLoop standalone, never a tree build of its own entry
    lab = lambda p: (mg.PROCESSES[p].get("lhe") or {}).get("label_virt") or p
    datagen.ensure_backends(sorted({lab(e["process"]) for e in todo}), workers=workers)
    man = os.path.join(workdir, f"manifest_{part}.jsonl")
    by_base = {}
    for e in todo:
        by_base.setdefault(e["virt_base"], []).append(e)

    def one_base(es):
        # one standalone at a time per base (each born_of start rewrites its param card, restore_stale_card)
        out = []
        for e in es:
            try:
                out.append(correct(e, workdir))
            except Exception as x:   # one pool's failure is reported, the others go on
                out.append({"pool": e["pool"], "status": "error", "error": repr(x)[-800:]})
            with open(man, "a") as fh:
                fh.write(json.dumps(out[-1]) + "\n")
            print("UNSHIFT_POOL " + json.dumps(out[-1]), flush=True)
        return out

    with ThreadPoolExecutor(workers) as ex:
        res = [r for rs in ex.map(one_base, by_base.values()) for r in rs]
    print("UNSHIFT_DONE " + json.dumps({k: sum(r["status"] == k for r in res)
                                        for k in ("corrected", "no_sidecar", "check_failed", "error")}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inventory")
    sub.add_parser("revert-failed")
    r = sub.add_parser("run")
    r.add_argument("--part", type=int, default=0)
    r.add_argument("--of", type=int, default=1)
    r.add_argument("--only", default=None, help="a glob of process names (the smoke: ee_bb_nlo)")
    r.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    A = ap.parse_args()
    if A.cmd == "inventory":
        rows = inventory()
        doc = {"pools": rows, "caches": caches(rows), "readers": readers()}
        out = os.path.join(os.environ["SCRATCH"], "zz_unshift", "inventory.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(doc, open(out, "w"), indent=1)
        print(f"UNSHIFT_INV {len(doc['pools'])} pools, {sum(not e['sidecar'] for e in doc['pools'])} without a matching "
              f"sidecar, {len(doc['caches'])} caches -> {out}", flush=True)
        print("UNSHIFT_INV_JSON " + json.dumps(doc), flush=True)
    elif A.cmd == "revert-failed":
        revert_failed(os.path.join(os.environ["SCRATCH"], "zz_unshift"))
    else:
        run(A.part, A.of, A.workers, A.only)
