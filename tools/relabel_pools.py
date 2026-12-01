"""Relabel stored tree pools at the current generator, momenta kept (extrap_explain step 7: catalog_v4's W-plus-b _smix
pools of 2026-10-26, whose labels the current standalone does not reproduce while their _smixq twins of 2026-11-07
reproduce to 1e-10). Every row's |M|^2 is recomputed by its process's standalone (datagen.ensure_backend, the C++
driver) at each event's alpha_s by the tree pools' rule, checked against <pool>.alphas.npy where it has the row. A pool whose labels all agree to TOL is left as it
is. Else, with --apply: labels non-finite or <= 0 refuse the pool, and so does a live job that may read it (live_reader); the old file is kept beside it as
<pool>.pre_relabel.npy, the new one appears by one rename, <pool>.relabel.json records what changed, and a line goes
to the manifest (path, rows, sha256 before and after, max / median relative change, rows changed, commit, time). The
recipe sidecar is not touched (same events, same recipe); a memmap cache keys on the pool's end bytes and checks its
canaries against the file, so a cache of the old labels is not reused. With --apply a short <pool>.alphas.npy (fewer rows than
the pool) is rewritten whole from the same rule, old file kept as <pool>.alphas.pre_relabel.npy, reproduced pool or not.
    python tools/relabel_pools.py --select wb [--roles val test train] [--tag smix] [--shard K/N] [--head N]
                                  [--apply --manifest M.jsonl] [pool.npy ...]
--select v4: every catalog_v4 tree entry; --select wb: every catalog_v4 tree entry with a W (+-24) and a b (+-5) among its legs, its _<tag>_ pools of each role.
--head N: label only the first N rows of each pool (a census; never writes). One RELABEL {json} line per pool.
"""
import argparse, glob, hashlib, json, os, re, shutil, subprocess, sys, time

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import datagen  # noqa: E402
import mg5_pipeline_final as mg  # noqa: E402

FREE_FLOOR = 5e9   # bytes left free on the pool's filesystem after a write (shared disk: other jobs write there)
TOL = 1e-6   # neighbour_pools' self-check: the current standalone reproduces the _smixq pools to <= 1.1e-10


def wb_processes():
    return sorted(p for p, c in mg.PROCESSES.items() if p.startswith("v4_") and not mg.is_lhe_pp(p)
                  and c.get("kind") != "virt" and c.get("mg5_generate") and {5, 24} <= {abs(int(x)) for x in c["pdg_ids"]})


def v4_processes():
    return sorted(p for p, c in mg.PROCESSES.items() if p.startswith("v4_") and not mg.is_lhe_pp(p)
                  and c.get("kind") != "virt" and c.get("mg5_generate"))


def pools(procs, roles, tag):
    out = []
    for p in procs:
        for r in roles:
            out += sorted(glob.glob(os.path.join(datagen.dest_for_role(r), f"{p}_[0-9]*GeV_{r}_{tag}_amplitudes.npy")))
    return out


RECIPE_RE = re.compile(r"[\w./${}-]*recipes/[\w./-]+\.ya?ml")
SWEEP_RE = re.compile(r"[\w./${}-]*sweep_config[\w.-]*\.ya?ml")       # drive.py / run_trial.py --sweep-config
CONFIG_PATH_RE = re.compile(r"--config-path[= ]+(\S+)")                 # run.py on a run dir's config.yaml
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _path(p):
    """a path as a job names it: ${PROJECT_DIR} / $PROJECT_DIR resolved, a relative one from the checkout"""
    proj = os.environ.get("PROJECT_DIR", ROOT)
    p = p.replace("${PROJECT_DIR}", proj).replace("$PROJECT_DIR", proj)
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def _run_recipe(run_dir):
    """data.processes_file of a run dir's config.yaml (raises when unreadable or absent)"""
    rp = ((yaml.safe_load(open(os.path.join(_path(run_dir), "config.yaml"))) or {}).get("data") or {}).get("processes_file")
    if not rp:
        raise ValueError(f"{run_dir}/config.yaml names no data.processes_file")
    return rp


def _sweep_recipe(cfg_path):
    """a sweep config's recipe: fixed_params['data.processes_file'], else its base_config run's config.yaml"""
    c = yaml.safe_load(open(_path(cfg_path))) or {}
    rp = (c.get("fixed_params") or {}).get("data.processes_file")
    if rp:
        return rp
    if c.get("base_config"):
        return _run_recipe(c["base_config"])
    raise ValueError(f"{cfg_path} names no data.processes_file and no base_config")


def live_reader(path, process, live=None):
    """why a live job may read this pool, or None: the user's live jobs' scontrol records and stdout
    (delete_debris.live_text) name its file, or a recipe whose processes include its process, named directly, through a
    sweep config (fixed_params data.processes_file, else its base_config run's config.yaml) or through --config-path
    <dir> (<dir>/config.yaml). Refuses when the queue, a named config or a named recipe is unreadable."""
    if live is None:
        from tools.delete_debris import live_text
        live = live_text()
    if live is None:
        return "squeue unreadable: no pool can be shown unread"
    if os.path.basename(path) in live:
        return "pool named by a live job"
    recipes = set(RECIPE_RE.findall(live))
    for get, refs in ((_sweep_recipe, SWEEP_RE.findall(live)), (_run_recipe, CONFIG_PATH_RE.findall(live))):
        for ref in sorted(set(refs)):
            try:
                recipes.add(get(ref))
            except (OSError, yaml.YAMLError, ValueError, AttributeError) as e:
                return f"live job names {ref}, its recipe unreadable ({e!r:.120})"
    for rp in sorted(recipes):
        try:
            names = {e.get("name") for e in (yaml.safe_load(open(_path(rp))) or {}).get("processes", [])}
        except (OSError, yaml.YAMLError, AttributeError):
            return f"live job names recipe {rp}, unreadable"
        if process in names:
            return f"{process} is in {rp}, named by a live job"
    return None


def pool_alphas_mz(rec):
    """alpha_s(M_Z) a tree pool was labelled with: its sidecar's physics block (rule 1loop_nf5_mu_sqrt_shat), equal to
    the recipe's alphas_mz where it has one; refused when absent (never a default: the 0.13 axis)"""
    assert rec.get("per_event_alphas") is True, ("per_event_alphas", rec.get("per_event_alphas"))
    a = ((rec.get("physics") or {}).get("alpha_s") or {})
    assert a.get("rule") == "1loop_nf5_mu_sqrt_shat" and a.get("alphas_mz") is not None, ("physics.alpha_s", a)
    assert rec.get("alphas_mz", a["alphas_mz"]) == a["alphas_mz"], ("alphas_mz", rec.get("alphas_mz"), a["alphas_mz"])
    return float(a["alphas_mz"])


def alphas_sidecar(al_path):
    side = np.load(al_path)
    assert len(side) > 0, f"{al_path}: empty"
    return side


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def relabel(path, head=None, apply=False, manifest=None):
    rec = json.load(open(path + ".recipe.json"))
    p = rec["process"]
    cfg = mg.PROCESSES[p]
    nf = int(cfg["nfinal"]) + 2
    rows = np.load(path, mmap_mode="r")
    assert rows.shape[1] == 5 * nf + 1, (path, rows.shape, nf)
    n = len(rows) if head is None else min(head, len(rows))
    m = np.asarray(rows[:n, :4 * nf], np.float64).reshape(n, nf, 4)
    # each event's alpha_s by the tree pools' rule (write_own_alphas: alpha_s(sqrt(s_hat); alpha_s(M_Z))), the reference
    # read from the pool's own sidecar; the .alphas.npy sidecar must exist and agree where it has the row (some train
    # sidecars hold 10000 rows for a 100000-row pool: reported)
    q = m[:, 0] + m[:, 1]
    al = mg.compute_alphas(np.sqrt(np.clip(q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(1), 1e-300, None)), alphas_mz=pool_alphas_mz(rec))
    al_path = path[:-len(".npy")] + ".alphas.npy"
    side = alphas_sidecar(al_path)
    k = min(len(side), n)
    stale = int((~np.isclose(side[:k], al[:k], rtol=1e-12, atol=0)).sum())
    # a full-length sidecar must follow the rule; a short one is a leftover of an earlier, shorter pool (the 278 catalog_v4
    # train sidecars of 10000 rows match no row of their 100000-row pool; the two read were dated before it) and is rewritten whole below
    assert not stale or len(side) < len(rows), f"{al_path}: differs from the alpha_s rule"
    old = np.asarray(rows[:n, -1], np.float64)
    sa = datagen.ensure_backend(p)
    _, _, drv, eff = mg.detect_compiled_backend(sa)
    t0 = time.time()
    with mg.CppDriverPipe(drv, eff) as pipe:
        new = np.asarray(pipe.compute([(y, None) for y in m], perm=mg.row_to_slot_perm(cfg["pdg_ids"], cfg["mg5_generate"]),
                                      alphas=al), np.float64)
    d = np.abs(new / old - 1)
    r = {"pool": path, "process": p, "rows": int(n), "of": int(len(rows)), "max": float(d.max()), "median": float(np.median(d)),
         "changed": int((d > TOL).sum()), "sec_per_event": (time.time() - t0) / max(n, 1), "reproduced": bool(d.max() <= TOL),
         "alphas_sidecar_rows": int(len(side)), "alphas_sidecar_stale_rows": stale}
    short = len(side) != len(rows)   # a sidecar of fewer rows than its pool is rewritten whole from the same rule
    if head is not None or not apply or (r["reproduced"] and not short):
        return r
    why = live_reader(path, p)
    if not why and shutil.disk_usage(os.path.dirname(path)).free < os.path.getsize(path) + FREE_FLOOR:
        why = f"less than {FREE_FLOOR / 1e9:.0f} GB free beside the pool"   # the old file stays: the new one is a full copy
    if why:
        r["refused"] = why
        return r
    bad = ~np.isfinite(new) | (new <= 0)
    if not r["reproduced"] and bad.any():
        r["refused"] = f"{int(bad.sum())} labels non-finite or <= 0"
        return r
    r.update(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
             commit=subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(mg.__file__)), "rev-parse", "HEAD"],
                                   capture_output=True, text=True).stdout.strip())
    if short:
        akeep = al_path[:-len(".npy")] + ".pre_relabel.npy"
        assert not os.path.exists(akeep), f"{akeep} exists: rewritten before"
        atmp = al_path[:-len(".npy")] + f".tmp{os.getpid()}.npy"
        np.save(atmp, al)
        os.link(al_path, akeep)
        os.replace(atmp, al_path)
        r.update(alphas_rewritten=int(len(al)), alphas_kept_as=akeep)
    if not r["reproduced"]:
        data = np.array(rows)
        data[:, -1] = new
        keep = path[:-len(".npy")] + ".pre_relabel.npy"
        assert not os.path.exists(keep), f"{keep} exists: relabelled before"
        tmp = path[:-len(".npy")] + f".tmp{os.getpid()}.npy"
        np.save(tmp, data)
        r.update(sha_before=sha(path), sha_after=sha(tmp), kept_as=keep)
        os.link(path, keep)          # the old labels stay, same inode, before the new file replaces the name
        os.replace(tmp, path)
    with open(path + ".relabel.json", "w") as f:
        json.dump(r, f, indent=1)
    with open(manifest, "a") as f:
        f.write(json.dumps(r) + "\n")
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pools", nargs="*"); ap.add_argument("--select", choices=["wb", "v4"])
    ap.add_argument("--roles", nargs="+", default=["val", "test", "train"]); ap.add_argument("--tag", default="smix")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--head", type=int)
    ap.add_argument("--apply", action="store_true"); ap.add_argument("--manifest")
    a = ap.parse_args()
    assert not a.apply or a.manifest, "--apply needs --manifest"
    assert not (a.apply and a.head), "--head is a census, never written"
    todo = list(a.pools) + (pools({"wb": wb_processes, "v4": v4_processes}[a.select](), a.roles, a.tag) if a.select else [])
    # sharded by process: ensure_backend has no lock, so two jobs never build one standalone at once
    procs = sorted({os.path.basename(x).rsplit("_", 4)[0] for x in todo})
    k, n = map(int, a.shard.split("/"))
    mine = set(procs[k::n])
    for path in [x for x in todo if os.path.basename(x).rsplit("_", 4)[0] in mine]:
        try:
            r = relabel(path, a.head, a.apply, a.manifest)
        except Exception as e:  # one line per pool: a failure leaves the others'
            r = {"pool": path, "error": repr(e)[:400]}
        print("RELABEL " + json.dumps(r), flush=True)
