"""The data audit of every stored pool a recipe run reads (catalog_case 2026-12-02, Joaquin: "make sure the data is
correct"), and the gate that refuses a run whose pools have not passed it at their current bytes.

Pools: each recipe entry's train/val/test pool as training resolves it (mg.variable_energy_recipe at seed 42, the
recipe's sampling registered), or, for a default-share mixture composed at load (mix_compose), its control pool and
the default source's stored pools (mg.default_share_pools), as tools/check_site_data.py lists them. Per pool:
  present     the .npy and its .recipe.json, the recipe id the run asks (datagen._is_cached), rows = the role's count
  finite      every row's momenta and label finite; no label 0; a negative label only in a one-loop pool or where the
              relabel below reproduces it (a signed tree)
  alphas      <pool>.alphas.npy present where the run reads it (check_site_data.needs_alphas), as many rows as the pool,
              equal to the generators' rule (tools/write_own_alphas.alphas_of: running alpha_s(sqrt(s_hat)) for trees and
              loop-induced, alpha_s(M_Z) for a stripped virtual); a MadEvent pool's equal to its .aqcdup.npy, else in (0.05, 0.4)
  card        the sidecar's physics block (masses, widths, model, alpha_s rule and alpha_s(M_Z)) equal to the one the
              process's backend cards give now (tools/pool_physics.safe_block)
  sidecars    an identity stub (.identity.json) and a Born sidecar (.born.npy + .json) where present: of this pool
              (keyed_aug.pool_identity), as many rows as the pool
  labels      --head rows spread evenly over the pool relabelled at the current generator (trees and MadEvent pools: the process's C++
              standalone at each event's alpha_s, as tools/relabel_pools.py; one-loop: the MadLoop evaluator the pool
              was made with, tools/nlo_virtual_pipeline.virt_evaluator, in a subprocess per process), relative
              difference <= 1e-6 (relabel_pools.TOL)
A pool that passes every check gets <pool>.audit.json {identity, mtime, alphas sha256, checks, commit, time}; the gate
(gate(), experiment.init_data under data.require_audit) refuses any pool whose stamp is absent, failed, or written
for other bytes (keyed_aug.pool_identity and mtime, the alpha_s sidecar's sha256). No pool is ever changed here.
    python tools/audit_pools.py recipes/A.yaml ... [--head 100] [--virt-head 10] [--shard K/N] [--log F]   (CPU job)
    python tools/audit_pools.py --gate recipes/A.yaml ...                                          (seconds)
One AUDIT {json} line per pool; AUDIT_SUMMARY {json} at the end; exit 1 when any pool fails.
"""
import argparse, copy, hashlib, json, os, subprocess, sys, time, zlib

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]
SEED = 42
TOL = 1e-6
ROLES = {"train": "n_train", "val": "n_val", "test": "n_test"}


def _path(p):
    proj = os.environ.get("PROJECT_DIR", ROOT)
    p = p.replace("${PROJECT_DIR}", proj).replace("$PROJECT_DIR", proj)
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def needs_alphas(name, rec):
    """tools/check_site_data.py's rule (a script, not importable): a pool the alpha_s-order factor reads"""
    import mg5_pipeline_final as mg
    if rec.get("per_event_alphas") is True:
        return True
    try:
        return int(mg.order_vector(mg.PROCESSES[name])[2]) != 0
    except Exception:   # noqa: BLE001
        return False


def recipe_pools(spec, fn=None):
    """[(process, role, path, recipe, expected rows or None)] of the stored pools a run on `spec` reads; fn(t), when
    given, is called on each while the recipe's entries are registered (its sampling is part of the pools' identity)"""
    import datagen
    import mg5_pipeline_final as mg
    reg = copy.deepcopy(mg.PROCESSES)
    doc = yaml.safe_load(open(_path(spec)))
    procs = doc["processes"] if isinstance(doc, dict) else doc
    mg.register_recipe_processes(procs, default_sampling=doc.get("sampling") if isinstance(doc, dict) else None)
    out = []
    try:
        for p in procs:
            for role, key in ROLES.items():
                n = int(p[key])
                if n == 0:
                    continue
                rec = mg.variable_energy_recipe(p["name"], float(p["sqrts"][0]), float(p["sqrts"][1]), n, role=role, seed=SEED)
                path = mg.recipe_output_path(rec, datagen.dest_for_role(role))
                if float((rec.get("sampling") or {}).get("f_default", 0)) > 0 and not datagen._is_cached(path, mg.recipe_id(rec)):
                    import mix_compose   # composed at load: its control pool and the default source's pools are what is stored
                    with mix_compose._Swap(p["name"], mix_compose.control_config(p["name"])):
                        rec = mg.variable_energy_recipe(p["name"], float(p["sqrts"][0]), float(p["sqrts"][1]), n,
                                                        role=role, seed=SEED)
                        out.append((p["name"], role, mg.recipe_output_path(rec, datagen.dest_for_role(role)), rec, n))
                    src = mg.sampling_policy(mg.PROCESSES[p["name"]], role)["default_source"]
                    out += [(nm, role, p2, r2, None) for nm, r2, p2 in mg.default_share_pools(src, role, SEED)]
                else:
                    out.append((p["name"], role, path, rec, n))
        seen, uniq = set(), []
        for t in out:
            if t[2] not in seen:
                seen.add(t[2]); uniq.append(t)
        return [fn(t) for t in uniq] if fn else uniq
    finally:
        mg.PROCESSES.clear(); mg.PROCESSES.update(reg)


def _stem(path):
    return path[:-len(".npy")]


def _spread(N, k):
    """k row indices spread evenly over the pool, first and last included (a defect confined to a block is seen)"""
    return np.unique(np.linspace(0, N - 1, min(k, N)).round().astype(int))


def stamp_key(path):
    from keyed_aug import pool_identity
    al = _stem(path) + ".alphas.npy"
    st = os.stat(path)   # mtime too: pool_identity hashes only the first and last 64 KiB; a copy to another site re-audits
    return {"identity": list(pool_identity(path)), "mtime_ns": st.st_mtime_ns,
            "alphas": hashlib.sha256(open(al, "rb").read()).hexdigest() if os.path.exists(al) else None}


def gate(specs):
    """the pools of `specs` without a passing audit stamp at their current bytes: [(path, why)]"""
    bad = []
    for spec in specs:
        for _, _, path, _, _ in recipe_pools(spec):
            st = path + ".audit.json"
            if not os.path.exists(path):
                bad.append((path, "absent")); continue
            if not os.path.exists(st):
                bad.append((path, "never audited")); continue
            s = json.load(open(st))
            if not s.get("ok"):
                bad.append((path, "audit failed")); continue
            if s.get("key") != stamp_key(path):
                bad.append((path, "changed since its audit"))
    return bad


def _built_virt(nlo):
    """the one-loop entry's MadLoop standalone as it is: never built here (a pool's audit leaves no side effect)"""
    import glob, datagen
    import mg5_pipeline_final as mg
    sa = datagen._virt_standalone_dir(nlo)
    certified = os.path.exists(f"{sa}/.certified") or not mg.PROCESSES[nlo]["virt_base"].startswith("v4_")
    if not (glob.glob(f"{sa}/SubProcesses/P0_*/matrix2py*.so") and certified):
        raise LookupError(f"no backend: {sa} has no certified MadLoop module")


def _compiled(d):
    import mg5_pipeline_final as mg
    _, sub, drv, eff = mg.detect_compiled_backend(d)
    return (drv, eff) if sub and drv is not None and os.path.exists(f"{d}/Cards/param_card.dat") else None


def _tree_backend(process):
    """make the tree (or MadEvent-pool) standalone that labels `process` available: the shared one under MG5_WORK_DIR
    when compiled; else, with AUDIT_BUILD_DIR set (the job's node-local dir, removed at its end), built there and
    mg.WORK_DIR pointed at it for this pool's audit, so the shared MadGraph dir is never written. The standalones were
    pruned after generation (D208, D209), so a MadEvent pool's labels and card are checkable only on a rebuild."""
    import datagen
    import mg5_pipeline_final as mg
    from pool_physics import backend_dir
    if _compiled(backend_dir(process)) or not os.environ.get("AUDIT_BUILD_DIR"):
        return
    mg.WORK_DIR = os.environ["AUDIT_BUILD_DIR"]
    os.makedirs(mg.WORK_DIR, exist_ok=True)
    if _compiled(backend_dir(process)):
        return
    if mg.PROCESSES[process].get("kind") == "lhe_pp":
        mg.lhe_prepare(process, mg.WORK_DIR, os.path.join(mg.WORK_DIR, f"{process}_mg5.log"), madevent=False)
    else:
        datagen.ensure_backend(process)


def _built_tree(process):
    """(driver, eff) of the standalone _tree_backend made available; an own (mass-scan) backend gets
    datagen.ensure_backend's card re-patch, which compiles nothing"""
    import mg5_pipeline_final as mg
    from pool_physics import backend_dir
    d = backend_dir(process)
    got = _compiled(d)
    if not got:
        raise LookupError(f"no backend: {d} has no compiled C++ driver" +
                          ("" if os.environ.get("AUDIT_BUILD_DIR") else " (AUDIT_BUILD_DIR unset: nothing built)"))
    if mg.PROCESSES[process].get("kind") != "lhe_pp" and mg.standalone_name(process) == process:
        mg.repatch_standalone_param_cards(d, dict(mg.PROCESSES[process]))
    return got


def audit(process, role, path, rec, n_expected, head, virt_head):
    """_audit with the pool's tree backend made available first (a build failure is reported by the label check)"""
    import mg5_pipeline_final as mg
    shared = mg.WORK_DIR
    note = None
    try:
        cfg = mg.PROCESSES.get(process) or {}
        if cfg.get("kind") != "virt" and not (cfg.get("lhe") or {}).get("label_virt") and os.path.exists(path):
            try:
                _tree_backend(process)
            except Exception as e:   # noqa: BLE001 - the label check then fails 'no backend'
                note = f"build failed: {e!r:.200}"
        r = _audit(process, role, path, rec, n_expected, head, virt_head)
    finally:
        mg.WORK_DIR = shared
    if note and any(f.startswith("no backend") for f in r["fail"]):
        r["fail"].append(note)
    return r


def _audit(process, role, path, rec, n_expected, head, virt_head):
    import datagen
    import mg5_pipeline_final as mg
    from pool_physics import safe_block, CARD_FIELDS
    from keyed_aug import pool_identity, pool_stub
    r = {"pool": path, "process": process, "role": role, "fail": []}
    F = r["fail"]
    if not os.path.exists(path) or not os.path.exists(path + ".recipe.json"):
        F.append("absent"); return r
    if not datagen._is_cached(path, mg.recipe_id(rec)):
        F.append("recipe id differs from the run's")
    side = json.load(open(path + ".recipe.json"))
    cfg = mg.PROCESSES.get(process) or {}
    virt = cfg.get("kind") == "virt" or datagen.is_virt(process)
    lhe_virt = bool((cfg.get("lhe") or {}).get("label_virt"))
    lhe = mg.is_lhe_pp(process)
    rows = np.load(path, mmap_mode="r")
    N = len(rows)
    r["rows"] = int(N)
    if n_expected is not None and N != n_expected:
        F.append(f"rows {N} != {n_expected}")
    nf = len(side.get("pdg_ids") or cfg["pdg_ids"])
    a = np.asarray(rows, np.float64)
    lab = a[:, -1]
    r["nonfinite"] = int((~np.isfinite(a)).any(1).sum())
    r["zero"] = int((lab == 0).sum())
    r["negative"] = int((lab < 0).sum())
    if r["nonfinite"]:
        F.append(f"{r['nonfinite']} rows non-finite")
    if r["zero"] and not (virt or lhe_virt):
        F.append(f"{r['zero']} labels exactly 0")
    mom = a[:, :4 * nf].reshape(N, nf, 4)
    q = mom[:, 0] + mom[:, 1]
    sq = np.sqrt(np.clip(q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(1), 0, None))
    # alpha_s
    alp = _stem(path) + ".alphas.npy"
    al = None
    if os.path.exists(alp):
        al = np.load(alp)
        if len(al) != N:
            F.append(f"alphas rows {len(al)} != pool {N}")
        elif lhe:
            aq = _stem(path) + ".aqcdup.npy"
            rule = ((side.get("physics") or {}).get("alpha_s") or {}).get("rule")
            if rule == "1loop_nf5_mu_sqrt_shat":
                ref = mg.compute_alphas(sq, alphas_mz=float(side["physics"]["alpha_s"]["alphas_mz"]))
            elif os.path.exists(aq):
                ref = np.load(aq)
            else:
                ref = None
            if ref is not None and (len(ref) != N or not np.allclose(al, ref, rtol=1e-10, atol=0)):
                F.append("alphas differ from the pool's rule")
            if ref is None and not np.all((al > 0.05) & (al < 0.4)):
                F.append("alphas outside (0.05, 0.4)")
        else:
            from write_own_alphas import alphas_of
            try:
                ref = alphas_of(path, side, cfg)
                if not np.allclose(al, ref, rtol=1e-10, atol=0):
                    F.append(f"alphas differ from the rule on {int((~np.isclose(al, ref, rtol=1e-10, atol=0)).sum())} rows")
            except (ValueError, AssertionError, KeyError) as e:
                F.append(f"alphas rule: {e!r:.150}")
    elif needs_alphas(process, side):
        F.append("no alphas sidecar")
    # card
    try:
        blk = safe_block(process, recipe=side)
        have = side.get("physics") or {}
        diff = {k: (have.get(k), blk.get(k)) for k in CARD_FIELDS + ("model",) if k in blk and have.get(k) != blk.get(k)}
        sa, sb = (have.get("alpha_s") or {}), (blk.get("alpha_s") or {})
        if sa.get("alphas_mz") != sb.get("alphas_mz") or sa.get("rule") != sb.get("rule"):
            diff["alpha_s"] = (sa, sb)
        if not have:
            F.append("no physics block in the sidecar")
        elif blk.get("card", True) is None:
            F.append(f"card absent: {blk.get('backend')} has no param card to check the sidecar against")
        elif diff:
            F.append(f"card differs: {json.dumps(diff, default=str):.300}")
    except Exception as e:   # noqa: BLE001 - an unreadable card is a failure, never a pass
        F.append(f"card unreadable: {e!r:.150}")
    # sidecars
    if os.path.exists(path + ".identity.json"):
        try:
            stub = json.load(open(path + ".identity.json"))
            if list(stub["identity"]) != list(pool_identity(path)):
                F.append("identity stub of other bytes")
        except Exception as e:   # noqa: BLE001
            F.append(f"identity stub unreadable: {e!r:.100}")
    bp = _stem(path) + ".born.npy"
    if os.path.exists(bp):
        if not os.path.exists(bp + ".json"):
            F.append("Born sidecar without its record")
        else:
            br = json.load(open(bp + ".json"))
            if list(br.get("pool_identity") or []) != list(pool_identity(path)):
                F.append("Born sidecar of another pool")
            if len(np.load(bp, mmap_mode="r")) < N:
                F.append("Born sidecar shorter than the pool")
    # labels
    try:
        nlo = process if virt else (cfg.get("lhe") or {}).get("label_virt")
        if nlo:   # one-loop labels, catalog pool or MadEvent pool with lhe label rule virt: the MadLoop rule that wrote them
            _built_virt(nlo)
            idx = _spread(N, virt_head); k = len(idx)
            amz = float((cfg.get("lhe") or {}).get("label_alphas_mz", 0.118)) if not virt else 0.118
            new, ok, _, _ = mg.lhe_label_virt(nlo, mom[idx], amz)
            old = lab[idx]
            d = np.abs(new[ok] / old[ok] - 1) if ok.any() else np.array([np.inf])
            r["unusable"] = int((~ok).sum())
        else:
            idx = _spread(N, head); k = len(idx)
            if al is not None and len(al) == N:
                alk = al[idx]
            else:
                alk = mg.compute_alphas(sq[idx], alphas_mz=float(side.get("alphas_mz", 0.118)))
            drv, eff = _built_tree(process)
            with mg.CppDriverPipe(drv, eff) as pipe:
                new = np.asarray(pipe.compute([(y, None) for y in mom[idx]],
                                              perm=mg.row_to_slot_perm(cfg["pdg_ids"], cfg["mg5_generate"]), alphas=alk), np.float64)
            d = np.abs(new / lab[idx] - 1)
        r["relabel_rows"], r["relabel_max"] = int(k), float(d.max())
        if not d.max() <= TOL:
            F.append(f"labels not reproduced: max rel {d.max():.3g} over {k} rows")
    except LookupError as e:
        F.append(str(e)[:200])
    except Exception as e:   # noqa: BLE001
        F.append(f"relabel failed: {e!r:.200}")
    if r["negative"] and not (virt or lhe_virt) and any(f.startswith(("labels", "relabel")) for f in F):
        F.append(f"{r['negative']} negative labels not reproduced")
    if not F:
        with open(path + ".audit.json", "w") as f:
            json.dump({"ok": True, "key": stamp_key(path), "checks": r, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       "commit": subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True,
                                                text=True).stdout.strip()}, f)
    return r


def _backend_key(process):
    """the shard key: every pool sharing a backend (a MadLoop base, an own standalone whose card is re-patched) in one
    shard, so no two jobs write one backend's cards at once"""
    import mg5_pipeline_final as mg
    cfg = mg.PROCESSES.get(process) or {}
    nlo = process if cfg.get("kind") == "virt" else (cfg.get("lhe") or {}).get("label_virt")
    try:
        from pool_physics import backend_dir
        return "virt:" + mg.PROCESSES[nlo]["virt_base"] if nlo else "lo:" + os.path.basename(backend_dir(process))
    except Exception:   # noqa: BLE001 - a process outside the table (synthetic, KIT) has no backend to share
        return "p:" + process


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recipes", nargs="*")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--collect", nargs="+", default=None, help="shard log files or globs: counts of pools and failures by check and by "
                    "process family (the name's prefix to its first '_'), and the failed pools to --out")
    ap.add_argument("--out", default=None)
    ap.add_argument("--head", type=int, default=100)
    ap.add_argument("--virt-head", type=int, default=10)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--log", default=None, help="file the AUDIT lines also go to (default $SCRATCH/audit_pools/shard_<recipes crc>_K_N.jsonl)")
    a = ap.parse_args()
    if a.collect:
        import glob
        recs = {}
        for f in sorted({f for g in a.collect for f in glob.glob(g)}):
            for ln in open(f):
                r = json.loads(ln)
                if "pool" in r:
                    recs[r["pool"]] = r
        fam = lambda r: r["process"].split("_")[0]
        tab = {}
        for r in recs.values():
            for c in (r["fail"] and [x.split(":")[0][:40] for x in r["fail"]] or ["PASS"]):
                tab.setdefault(c, {}).setdefault(fam(r), 0)
                tab[c][fam(r)] += 1
        print("AUDIT_COLLECT " + json.dumps({"pools": len(recs), "failed": sum(bool(r["fail"]) for r in recs.values()),
                                             "by_check_family": tab}))
        if a.out:
            json.dump([r for r in recs.values() if r["fail"]], open(a.out, "w"))
        return
    if a.gate:
        bad = gate(a.recipes)
        for p, why in bad:
            print(f"AUDIT_GATE {why}: {p}")
        print(f"AUDIT_GATE {'refused' if bad else 'ok'}: {len(bad)} pools without a passing audit")
        sys.exit(1 if bad else 0)
    k, n = map(int, a.shard.split("/"))
    nfail, total, counts, done = 0, 0, {}, set()
    # a site run --job prints its output once: the lines are kept on the site for a second read
    log = a.log or os.path.join(os.environ.get("SCRATCH") or ROOT, "audit_pools", f"shard_{zlib.crc32(' '.join(a.recipes).encode()):08x}_{k}_{n}.jsonl")   # the recipe set in the name: two audits never share a log
    os.makedirs(os.path.dirname(log), exist_ok=True)
    out = open(log, "w")

    def one(t):
        nonlocal nfail, total
        total += 1
        if zlib.crc32(_backend_key(t[0]).encode()) % n != k or t[2] in done:
            return
        done.add(t[2])
        r = audit(*t, a.head, a.virt_head)
        print("AUDIT " + json.dumps(r), flush=True)
        out.write(json.dumps(r) + "\n"); out.flush()
        nfail += bool(r["fail"])
        for f in r["fail"]:
            key = f.split(":")[0][:40]
            counts[key] = counts.get(key, 0) + 1
    for spec in a.recipes:
        recipe_pools(spec, one)
    mine = done
    pools = range(total)
    summ = {"pools": len(mine), "of": len(pools), "failed": nfail, "by_check": counts}
    print("AUDIT_SUMMARY " + json.dumps(summ))
    out.write(json.dumps({"summary": summ}) + "\n"); out.close()
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
