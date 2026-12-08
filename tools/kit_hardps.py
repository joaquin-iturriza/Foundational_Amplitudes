"""The KIT hard phase-space benchmark (hardps_benchmark, Bakar et al.) read as FA recipe pools, and its scoring layout.

The benchmark ships one HDF5 file per process, `<file>.h5` under $KIT_HARDPS_DIR (default
$DATA_DIR/kit_hardps/hardps_benchmark/data/full): groups `<split>/<stratum>` (bulk_train, bulk_test, hard_train,
hard_test), each holding `momenta` (N, n, 4) float64 (E, px, py, pz) in GeV, CM frame, order (e+, e-, finals), and per
target `<target>` with `log10_<target>` or `log10_abs_<target>`; the root attribute `metadata` (JSON) lists the
particles (pdg, Q, spin, mass, ...) and the targets with their loop count and coupling powers. Nothing here assumes
the three files of the first release: a new file (two-loop gg->HH, hadronic tt, ee->4 jets) with signed targets is
read the same way.

A dataset name is `kit_<file>__<target>[__hard]`, e.g. `kit_ee_tt__virt_finite`, `kit_ee_uug__me2`:
  train  the first n_train events of bulk_train (with `__hard`: plus the first 90% of every hard_train stratum,
         protocol B, where hard points are allowed)
  val    the last n_val events of bulk_train (bulk-only early stopping); with `__hard` plus the last 10% of every
         hard_train stratum, so protocol B's checkpoint sees the hard fit it tests
  test   the first n_test events of bulk_test
With `__valtest` (a training size taking all of bulk_train: the data ladder's 1e6 rung, preproc_settle) val is the last
n_val events of bulk_test instead, train the first n_train of bulk_train and test the first n_test of bulk_test, with
n_test + n_val <= bulk_test (check_disjoint).
Rows are FA's pool rows, float64: the 4-momenta reordered to the catalog's (e-, e+, finals), the PDG ids, the target.
A target with n_loops > 0 is stored alpha_s-stripped as the catalog's one-loop pools are (mg5_pipeline_final
.order_vector): value / (alpha_s / 2 pi)^n_loops, so its order vector is [n_loops, 0, alpha_s power - n_loops, alpha
power] (ee->tt virtual: [1, 0, 0, 2], the catalog's ee_ttbar_nlo). Signed targets are stored signed (the per-dataset
preprocessing takes the signed log).
"""
import json
import os
import sys
import uuid

import numpy as np

PREFIX = "kit_"
HARD = "hard"
VALTEST = "valtest"
HARD_VAL_FRAC = 0.1
SPLITS = ("bulk_train", "bulk_test", "hard_train", "hard_test")
# the catalog sidecar (data/diagrams/<name>.diagrams.json) each KIT (file, target) reads its diagrams and its
# propagator masks (data.offshell_per_event) from: the same process at the same order in the catalog's leg order. A
# file not listed has none (a run of it sets model.use_diagrams=false and data.offshell_per_event=false, or a sidecar
# is dumped with tools/dump_diagrams.py and listed here).
DIAGRAMS_OF = {("ee_tt", "born"): "ee_ttbar", ("ee_tt", "virt_finite"): "ee_ttbar_nlo",
               ("ee_uug", "me2"): "ee_uug", ("ee_uugg", "me2"): "ee_uugg",
               ("fa_ee_ttg", "me2"): "ee_ttbarg",   # tools/kit_ttg.py, same leg order after beam_perm
               # zng_uq_benchmark's d d~ > Z + n g files (tools/zng_uq.py), read through this layout
               ("uq_zg", "me2"): "ddbar_Zg", ("uq_zgg", "me2"): "ddbar_Zgg", ("uq_zggg", "me2"): "ddbar_Zggg",
               ("uq_zgggg", "me2"): "ddbar_Zgggg"}
DIAGRAMS_OF.update({("uq2" + k[2:], t): v for (k, t), v in DIAGRAMS_OF.items() if k.startswith("uq_")})  # --split uq2


# External two-loop files (confidential: D808/D809, never in git), copied to $DATA_DIR/ho_amp/<stem>.h5 under neutral
# names (D816). Their metadata carries no coupling powers, and each loop target is already a ratio to a Born the file
# holds: the pool stores ratio x Born, its Born sidecar is that Born, so data.target_over_born trains on exactly the
# file's ratio. Targets: vb2 = the two-loop term over the Born, vb1 = the one-loop term over the Born.
# (stem, target): (order vector [loops, 0, alpha_s power of the Born, alpha power], the file's target key, its Born key)
TWOLOOP = {("ho_gg_tt", "vb2"): ([2, 0, 2, 0], "ratio_to_born", "born_A"),
           ("ho_uu_tt", "vb2"): ([2, 0, 2, 0], "ratio_to_born", "born_A"),
           ("ho_gg_hh", "vb2"): ([2, 0, 2, 2], "ratio_to_born", "born"),       # LO is loop-induced: [1, 0, 2, 2]
           ("ho_ee_uugg", "vb2"): ([2, 0, 2, 2], "H2", "born_lc"),
           ("ho_ee_uugg", "vb1"): ([1, 0, 2, 2], "H1", "born_lc")}
# files whose bulk_train is stored on their kinematic grid (t t~: beta lines in ascending order; H H: m_HH lines), so
# its first n rows are one corner of phase space and its last n another: train and val are drawn through a fixed
# permutation of bulk_train instead (train its first n, val its last n), as every other pool's rows are a random sample
GRID_ORDERED = {"ho_gg_tt", "ho_uu_tt", "ho_gg_hh"}


def bulk_order(stem, N):
    """The row order train and val are cut from: a fixed permutation for a GRID_ORDERED file, None (file order) else."""
    return np.random.default_rng(20261206).permutation(N) if stem in GRID_ORDERED else None


DIAGRAMS_OF.update({("ho_gg_tt", "vb2"): "gg_ttbar", ("ho_uu_tt", "vb2"): "uubar_ttbar_qcdborn",
                    ("ho_gg_hh", "vb2"): "v3_gg_hh_loop", ("ho_ee_uugg", "vb2"): "ee_uugg", ("ho_ee_uugg", "vb1"): "ee_uugg"})


def twoloop(stem, target):
    """(order, file target key, Born key) of a two-loop-file target, None for any other dataset."""
    return TWOLOOP.get((stem, target))


def file_keys(stem, target):
    """(the file's key of `target`, the Born key it is multiplied by or None): a two-loop target's from TWOLOOP."""
    tl = twoloop(stem, target)
    return (tl[1], tl[2]) if tl else (target, None)


def is_loop_target(name):
    """A two-loop-file dataset whose target is a loop correction over its Born (trained on V/B, never on R)."""
    return is_kit(name) and twoloop(*parse(name)[:2]) is not None


def kit_dir():
    d = os.environ.get("KIT_HARDPS_DIR")
    if d:
        return d
    return os.path.join(os.environ["DATA_DIR"], "kit_hardps", "hardps_benchmark", "data", "full")


def is_kit(name):
    return str(name).startswith(PREFIX) and "__" in str(name)


def parse(name):
    """(file stem, target, variant) of a dataset name; variant is None, 'hard' or 'valtest'."""
    assert is_kit(name), f"{name}: not a KIT dataset name (kit_<file>__<target>[__hard|__valtest])"
    parts = str(name)[len(PREFIX):].split("__")
    if len(parts) == 3 and parts[2] in (HARD, VALTEST):
        return parts[0], parts[1], parts[2]
    assert len(parts) == 2, f"{name}: kit_<file>__<target>[__hard|__valtest]"
    return parts[0], parts[1], None


def h5_path(stem):
    if stem.startswith(("uq_", "uq2_")):   # zng_uq_benchmark's converted Zenodo 16793011 files (tools/zng_uq.py)
        return os.path.join(os.environ["DATA_DIR"], "zng_uq", f"{stem}.h5")
    if stem.startswith("ho_"):       # the external two-loop files (TWOLOOP)
        return os.path.join(os.environ["DATA_DIR"], "ho_amp", f"{stem}.h5")
    if stem.startswith("fa_"):       # our own files in KIT's layout (tools/kit_ttg.py: fa_ee_ttg, kit_benchmark step 39)
        return os.path.join(os.environ["DATA_DIR"], "kit_like", f"{stem}.h5")
    return os.path.join(kit_dir(), f"{stem}.h5")


def metadata(stem):
    import h5py
    with h5py.File(h5_path(stem), "r") as f:
        return json.loads(f.attrs["metadata"])


def beam_perm(pdgs):
    """The leg order putting the e- first, as the catalog's e+e- entries (pdg_ids [11, -11, ...]); identity otherwise."""
    p = list(range(len(pdgs)))
    if len(pdgs) >= 2 and int(pdgs[0]) == -11 and int(pdgs[1]) == 11:
        p[0], p[1] = 1, 0
    return p


def target_info(meta, target):
    """(n_loops, alpha_s power, alpha power, alpha_s) of `target` from the file's metadata."""
    t = meta["targets"][target]
    return int(t.get("n_loops", 0)), int(t["alpha_s_power"]), int(t["alpha_power"]), float(meta["alpha_s"])


def strip_factor(meta, target):
    """What the stored target is divided by: (alpha_s / 2 pi)^n_loops (1 at tree level)."""
    if "alpha_s_power" not in meta["targets"][target]:   # the two-loop files' targets: stored unstripped (TWOLOOP)
        return 1.0
    n, _, _, a_s = target_info(meta, target)
    return (a_s / (2 * np.pi)) ** n


def catalog_entry(name):
    """The mg5_pipeline_final.PROCESSES entry of a KIT dataset (kind 'kit'): what the recipe path reads of a process."""
    stem, target, variant = parse(name)
    meta = metadata(stem)
    parts = meta["particles"]
    perm = beam_perm([p["pdg"] for p in parts])
    pdgs = [int(parts[i]["pdg"]) for i in perm]
    tl = twoloop(stem, target)
    n_loops, k, b = (tl[0][0], tl[0][2] + tl[0][0], tl[0][3]) if tl else target_info(meta, target)[:3]
    entry = {
        "kind": "kit",
        "kit": {"file": stem, "target": target, "variant": variant},
        "nfinal": len(pdgs) - 2,
        "n_loops": n_loops,
        "alphas_power": k,
        "order": [n_loops, 0, k - n_loops, b],
        "pdg_ids": pdgs,
        "m_finals": [float(parts[i]["mass"]) for i in perm[2:]],
        "param_card_patches": {},
    }
    if (stem, target) in DIAGRAMS_OF:
        entry["diagrams_of"] = DIAGRAMS_OF[(stem, target)]
    return entry


def file_sha256(path):
    """sha256 of a benchmark file, cached beside it in <file>.sha256 keyed on its size and mtime (hashed once per site
    and release: a corrected release of the same size gets a new identity)"""
    import hashlib
    import h5py
    with h5py.File(path, "r") as f:   # a standalone package's cut of a benchmark file stands for the source's pools
        if "source_sha256" in f.attrs:  # (the pool identity keys the augmentation, hence the run's mom_div)
            return str(f.attrs["source_sha256"])
    st = os.stat(path)
    key = f"{st.st_size} {st.st_mtime_ns}"
    side = path + ".sha256"
    try:
        k, h = open(side).read().split("\n")[:2]
        if k == key:
            return h
    except (OSError, ValueError):
        pass
    d = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            d.update(b)
    h = d.hexdigest()
    try:
        tmp = f"{side}.tmp{os.getpid()}_{uuid.uuid4().hex[:8]}"   # pids collide across nodes (lxplus containers: pid 90)
        open(tmp, "w").write(f"{key}\n{h}\n")
        os.replace(tmp, side)
    except OSError:
        pass
    return h


def recipe(name, sqrts_min, sqrts_max, n_events, role, seed):
    """The identity of a KIT pool (recipe_id hashes it): the file's sha256, the target, the variant, the role and the
    events."""
    stem, target, variant = parse(name)
    cfg = catalog_entry(name)
    return {
        "process": name,
        "mode": "kit",
        "sqrts_min": float(sqrts_min),
        "sqrts_max": float(sqrts_max),
        "n_events": int(n_events),
        "role": role,
        "seed": seed,
        "pdg_ids": cfg["pdg_ids"],
        "m_finals": cfg["m_finals"],
        "alphas_power": cfg["alphas_power"],
        "amp_orders": cfg["order"],
        "kit_file": f"{stem}.h5",
        "kit_file_sha256": file_sha256(h5_path(stem)),
        "kit_target": target,
        "kit_variant": variant,
        "kit_strip": "ratio x Born, Born sidecar" if twoloop(stem, target) else "alpha_s/2pi per loop",
        "kit_layout": 2 if stem in GRID_ORDERED else 1,
    } | ({"kit_hard_val_frac": HARD_VAL_FRAC} if variant == HARD else {}) \
      | ({"kit_val_split": "bulk_test"} if variant == VALTEST else {})


def group_rows(g, target, meta, born=None):
    """FA pool rows (N, 5n+1) float64 of one HDF5 group: momenta reordered (beam_perm), PDG ids, stripped target;
    with `born` (a two-loop file's Born key, TWOLOOP) the ratio target times that Born, unstripped."""
    parts = meta["particles"]
    perm = beam_perm([p["pdg"] for p in parts])
    mom = np.asarray(g["momenta"][:], dtype=np.float64)[:, perm]
    # a group without the target (new events to predict): 1, whose prediction residual is then the prediction itself
    y = np.asarray(g[target][:], dtype=np.float64) if target in g else np.ones(len(g["momenta"]))
    if born:
        y = y * np.asarray(g[born][:], dtype=np.float64) if target in g else y
    else:
        y = y / strip_factor(meta, target)
    n, P = mom.shape[0], mom.shape[1]
    pdg = np.broadcast_to(np.asarray([parts[i]["pdg"] for i in perm], dtype=np.float64), (n, P))
    return np.concatenate([mom.reshape(n, 4 * P), pdg, y[:, None]], axis=1)


def _hard_part(g, target, role, keys=None):
    """A hard_train stratum's train part (its first 1 - HARD_VAL_FRAC) or val part (the rest): with `__hard`, the
    checkpoint is chosen on bulk val plus these held-out hard points, so the selection sees the fit protocol B tests"""
    m = g["momenta"].shape[0]
    cut = m - int(round(HARD_VAL_FRAC * m))
    sl = slice(0, cut) if role == "train" else slice(cut, m)
    return {k: g[k][sl] for k in (keys or ("momenta", target))}


def _role_groups(f, name, role, n, keys):
    """The HDF5 slices (dicts of `keys`) that one role of a KIT dataset reads, in row order (module docstring)."""
    stem, _, variant = parse(name)
    bulk = f["bulk_train/bulk"]
    N = bulk["momenta"].shape[0]
    perm = bulk_order(stem, N)
    if perm is not None:   # a grid-ordered file (GRID_ORDERED): its rows in the fixed permuted order
        bulk = {k: bulk[k][:][perm] for k in keys}
    hard = lambda part: [_hard_part(f[f"hard_train/{st}"], None, part, keys) for st in sorted(f["hard_train"])]
    if role == "train":
        assert n <= N, f"{name}: {n} train events asked, bulk_train holds {N}"
        return [{k: bulk[k][:n] for k in keys}] + (hard("train") if variant == HARD else [])
    if role == "val" and variant == VALTEST:
        g = f["bulk_test/bulk"]
        M = g["momenta"].shape[0]
        assert n <= M, f"{name}: {n} val events asked, bulk_test holds {M}"
        return [{k: g[k][M - n:] for k in keys}]
    if role == "val":
        assert n <= N, f"{name}: {n} val events asked, bulk_train holds {N}"
        return [{k: bulk[k][N - n:] for k in keys}] + (hard("val") if variant == HARD else [])
    assert role == "test", role
    g = f["bulk_test/bulk"]
    assert n <= g["momenta"].shape[0], f"{name}: {n} test events asked, bulk_test holds {g['momenta'].shape[0]}"
    return [{k: g[k][:n] for k in keys}]


def role_rows(name, role, n_events):
    """The rows of one role of a KIT dataset (module docstring)."""
    import h5py
    stem, target, _ = parse(name)
    target, born = file_keys(stem, target)
    keys = ("momenta", target) + ((born,) if born else ())
    with h5py.File(h5_path(stem), "r") as f:
        meta = json.loads(f.attrs["metadata"])
        return np.concatenate([group_rows(g, target, meta, born) for g in _role_groups(f, name, role, int(n_events), keys)],
                              axis=0)


# the closed-form two-loop U (loop_factor.u2_*, plan kit_twoloop_data step 12) of each two-loop target, from the file's
# own per-event keys: t t~ from beta and cos theta, u u~ g g from H1 and the momenta; g g -> H H has none (U2 = 0)
U2_KEYS = {("ho_gg_tt", "vb2"): ("singular_var", "cos_theta"), ("ho_uu_tt", "vb2"): ("singular_var", "cos_theta"),
           ("ho_ee_uugg", "vb2"): ("H1", "momenta")}


def u2_of_group(stem, target, g):
    """U2 per event of one HDF5 group (or slice dict) of a two-loop file, in the target's ratio units."""
    from loop_factor import u2_tt, u2_uugg
    if stem == "ho_ee_uugg":
        return u2_uugg(np.asarray(g["H1"][:], np.float64), np.asarray(g["momenta"][:], np.float64))
    return u2_tt(np.asarray(g["singular_var"][:], np.float64), np.asarray(g["cos_theta"][:], np.float64),
                 "gg" if stem == "ho_gg_tt" else "qq")


def write_u2(u2, out, version):
    """<pool>.u2.npy and its identity record, with the U2 formula's version (loop_factor.u2_version), what
    data.target_loop_subtract=U2 reads (experiment._u2_of_pool)."""
    return write_born(u2, out, suffix=".u2.npy", positive=False, extra=version)


def ensure_u2(rec, out):
    """The U2 sidecar of a two-loop pool whose target has a U2 (U2_KEYS), the same rows as the pool; written when
    missing, or when its identity record names another pool or another U2 formula (loop_factor.u2_version); None for
    any other pool."""
    import h5py
    stem, target, _ = parse(rec["process"])
    keys = U2_KEYS.get((stem, target))
    if keys is None:
        return None
    from loop_factor import u2_same, u2_version
    up = out[:-len(".npy")] + ".u2.npy"
    if os.path.exists(up + ".json"):
        from keyed_aug import pool_identity
        r = json.load(open(up + ".json"))
        if list(r["pool_identity"]) == list(pool_identity(out)) and u2_same(stem, r):
            return up
    with h5py.File(h5_path(stem), "r") as f:
        gs = _role_groups(f, rec["process"], rec["role"], int(rec["n_events"]), ("momenta",) + keys)
        return write_u2(np.concatenate([u2_of_group(stem, target, g) for g in gs]), out, u2_version(stem))


def resolve_sizes(name, n_train, n_val, n_test):
    """(n_train, n_val, n_test) as ints for a KIT recipe entry whose sizes may be written symbolically, so a recipe in
    git need not state a confidential file's sizes (D903): n_train "all" = bulk_train; n_val "rest" = bulk_train less
    n_train (val is the last n_val of bulk_train); n_test "all" = bulk_test, "atmost:<k>" = min(bulk_test, k).
    Integers pass unchanged and the file is not opened."""
    vals = (n_train, n_val, n_test)
    if not any(isinstance(v, str) and not v.strip().isdigit() for v in vals):
        return tuple(int(v) for v in vals)
    import h5py
    with h5py.File(h5_path(parse(name)[0]), "r") as f:
        N = f["bulk_train/bulk/momenta"].shape[0]
        M = f["bulk_test/bulk/momenta"].shape[0]
    tr = N if n_train == "all" else int(n_train)
    va = N - tr if n_val == "rest" else int(n_val)
    te = (M if n_test == "all" else min(M, int(n_test.split(":", 1)[1])) if isinstance(n_test, str) and
          n_test.startswith("atmost:") else int(n_test))
    assert tr > 0 and va > 0 and te > 0, f"{name}: sizes {vals} resolve to {(tr, va, te)}"
    return tr, va, te


def check_disjoint(name, n_train, n_val, n_test=None):
    """train (the first n_train of bulk_train) and val (its last n_val; with `__valtest` the last n_val of bulk_test,
    against test's first n_test) share no event: refused otherwise (called by
    mg5_pipeline_final.register_recipe_processes for every KIT spec)."""
    import h5py
    stem, _, variant = parse(name)
    with h5py.File(h5_path(stem), "r") as f:
        N = f["bulk_train/bulk/momenta"].shape[0]
        M = f["bulk_test/bulk/momenta"].shape[0]
    if variant == VALTEST:
        assert n_train <= N, f"{name}: n_train {n_train} > bulk_train {N}"
        assert n_test is not None and n_test + n_val <= M, \
            f"{name}: n_test {n_test} + n_val {n_val} > bulk_test {M}: test and val overlap"
        return
    assert n_train + n_val <= N, f"{name}: n_train {n_train} + n_val {n_val} > bulk_train {N}: train and val overlap"


def pool_path(rec, out_dir):
    """A KIT pool's path: its event count in the name, so pools of one dataset at different sizes never share a file
    (two runs of a data-size scan at once)"""
    lay = "_perm" if rec.get("kit_layout") == 2 else ""   # GRID_ORDERED: never the file-order pool of the same spec
    return (f"{out_dir}/{rec['process']}_{rec['sqrts_min']:.0f}-{rec['sqrts_max']:.0f}GeV"
            f"_{rec['role']}_n{int(rec['n_events'])}{lay}_kit_amplitudes.npy")


def build_pool(rec, out):
    """Write the pool of recipe `rec` at `out` (atomically: concurrent trials of one size build identical bytes)."""
    rows = role_rows(rec["process"], rec["role"], rec["n_events"])
    tmp = f"{out}.tmp{os.getpid()}_{uuid.uuid4().hex[:8]}.npy"   # pids collide across nodes
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)   # a fresh SCRATCH has no cache dir yet
    np.save(tmp, rows)
    os.replace(tmp, out)
    return out


def ensure_alphas(rec, out):
    """The pool's per-event alpha_s sidecar <pool>.alphas.npy (what data.target_physics_orders divides the coupling
    powers by, as the catalog's pools carry): the file's fixed alpha_s for every event. Written when missing."""
    ap = out[:-len(".npy")] + ".alphas.npy"
    if os.path.exists(ap):
        return ap
    stem, _, _ = parse(rec["process"])
    if "alpha_s" not in metadata(stem):   # the two-loop t t~ and H H files (TWOLOOP): none stated; their V/B pools need none
        return None
    n = np.load(out, mmap_mode="r").shape[0]
    tmp = f"{ap[:-len('.npy')]}.tmp{os.getpid()}_{uuid.uuid4().hex[:8]}.npy"   # pids collide across nodes
    np.save(tmp, np.full(n, float(metadata(stem)["alpha_s"]), dtype=np.float64))
    os.replace(tmp, ap)
    return ap


def write_born(rows_born, out, suffix=".born.npy", positive=True, extra=None):
    """<pool>.born.npy and its identity record <pool>.born.npy.json (what data.target_over_born reads,
    experiment._born_of_pool): the exact Born of the pool's events in its row order, from the file's `born` target.
    Another per-event sidecar of the pool with `suffix` (write_u2: finite, any sign)."""
    from keyed_aug import pool_identity
    bp = out[:-len(".npy")] + suffix
    b = np.asarray(rows_born, dtype=np.float64)
    assert np.all(np.isfinite(b)) and (not positive or np.all(b > 0)), f"{out}: a non-finite or non-positive {suffix}"
    tmp = f"{bp[:-len('.npy')]}.tmp{os.getpid()}_{uuid.uuid4().hex[:8]}.npy"   # pids collide across nodes
    np.save(tmp, b)
    os.replace(tmp, bp)
    tmp = f"{bp}.json.tmp{os.getpid()}_{uuid.uuid4().hex[:8]}"   # atomic: concurrent jobs read the record
    json.dump({"pool_identity": list(pool_identity(out)), **(extra or {})}, open(tmp, "w"))
    os.replace(tmp, bp + ".json")
    return bp


def ensure_born(rec, out):
    """The Born sidecar of a KIT pool whose target is a one-loop term of a file that carries `born` (ee_tt's
    virt_finite): the same events' Born (role_rows of the born target, same slicing). Written when missing or when
    its identity record names another pool; None for a file or target without one."""
    stem, target, variant = parse(rec["process"])
    meta = metadata(stem)
    tl = twoloop(stem, target)       # a two-loop file's target: its own Born (TWOLOOP), the same rows, unstripped
    if not tl and (target == "born" or "born" not in meta["targets"] or target_info(meta, target)[0] == 0):
        return None
    bp = out[:-len(".npy")] + ".born.npy"
    if os.path.exists(bp + ".json"):
        from keyed_aug import pool_identity
        if list(json.load(open(bp + ".json"))["pool_identity"]) == list(pool_identity(out)):
            return bp
    b = tl[2] if tl else "born"
    name = f"{PREFIX}{stem}__{b}" + (f"__{variant}" if variant else "")
    return write_born(role_rows(name, rec["role"], rec["n_events"])[:, -1] * strip_factor(meta, b), out)


def stratum_rows(stem, target, split, stratum, path=None):
    """The FA pool rows of one stratum (for scoring); `path` another file in the benchmark's layout (default its own)."""
    import h5py
    with h5py.File(path or h5_path(stem), "r") as f:
        meta = json.loads(f.attrs["metadata"])
        key, born = file_keys(stem, target)
        return group_rows(f[f"{split}/{stratum}"], key, meta, born)


def strata(stem, split, path=None):
    import h5py
    with h5py.File(path or h5_path(stem), "r") as f:
        return sorted(f[split]) if split in f else []


def log10_name(stem, target, path=None):
    """The truth's log10 dataset name in a group: log10_<target> or log10_abs_<target>."""
    import h5py
    with h5py.File(path or h5_path(stem), "r") as f:
        g = f["bulk_test/bulk"] if "bulk_test/bulk" in f else {}
        for k in (f"log10_{target}", f"log10_abs_{target}"):
            if k in g:
                return k
    if path:                 # a file without truth: the benchmark file's name
        return log10_name(stem, target)
    raise KeyError(f"{stem}: no log10 dataset for {target}")


def signs(stems=None):
    """{file/target/split/stratum: (events, events with target <= 0)} over every group of every file: whether a
    target is signed where it is scored (tools/kit_predict.py reads positive targets only)."""
    import glob
    import h5py
    stems = stems or sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(kit_dir(), "*.h5")))
    out = {}
    for stem in stems:
        meta = metadata(stem)
        with h5py.File(h5_path(stem), "r") as f:
            for split in SPLITS:
                for st in (sorted(f[split]) if split in f else []):
                    for target in meta["targets"]:
                        if target in f[split][st]:
                            y = np.asarray(f[split][st][target][:])
                            out[f"{stem}/{target}/{split}/{st}"] = (int(y.size), int((y <= 0).sum()))
    return out


if __name__ == "__main__":
    # python tools/kit_hardps.py signs [<file> ...]: per group, the events and those with a non-positive target
    if len(sys.argv) >= 2 and sys.argv[1] == "signs":
        res = signs(sys.argv[2:] or None)
        for k, (n, neg) in res.items():
            print(f"{k}: {n} events, {neg} with target <= 0")
        print(f"SIGNS total {sum(n for n, _ in res.values())} events, {sum(m for _, m in res.values())} non-positive")
    else:
        sys.exit("usage: python tools/kit_hardps.py signs [<file> ...]")
