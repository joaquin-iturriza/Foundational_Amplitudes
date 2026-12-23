"""data.memmap: the recipe data path with host memory that scales with the batch, not the dataset.

One data cache per pool set, shared by every run on it whatever its seed, caps or statistics (D290, 2026-11-06; the
blind review of 2026-11-02). Two levels under $SCRATCH/amp_mmap_cache (data.memmap_dir overrides the root):

  <key>/<depth>/            the base arrays: every (role, process) pool's first `depth` events, in load order, as
                            they are in the pool before anything a run chooses: the momenta boosted to the centre of
                            mass of the incoming pair (float32, GeV), the raw PDG ids, the raw |M|^2, sqrt(s_hat) and
                            the per-event alpha_s; meta.json holds the per-pool segments and canaries.
  <key>/<depth>/feat_<fk>/  the frame-independent per-event inputs a configuration derives from them: the target
                            factor's log (data.target_physics_factor) and the raw off-shellness columns
                            (offshell_per_event), keyed by what they are computed from.
  <key>/<depth>/tp_<tk>/    the log of data.target_propagators' per-event factor (logTP), keyed by its masks, widths,
                            straddle and the run's train caps (which propagators straddle their pole is read on the
                            run's train selection, as in memory).

<key> is the hash of the pools' content identities (keyed_aug.pool_identity: recipe_id, size, the bytes at both
ends; never the path or mtime), the layout (roles, process order, particle_order) and MMAP_VERSION. <depth> is the
largest per-role cap the cache was built for: a run with smaller caps reads a prefix of every pool (as the in-memory
path does with [:cap]), so the train_subsample or eval_subsample of a run never builds a new cache. No seed, frozen
statistic, tokenizer or source text enters either key: the run applies them when it opens the cache (the selection,
the tokens, the amplitude transform and standardization, the off-shellness standardization, all fitted on its own
train selection or taken frozen) and per batch (the random Lorentz augmentation drawn per event from
(seed, pool, index) by keyed_aug, the momentum scale, the tokens, the order features). The in-memory path draws the
same transforms, so both paths give the same batches for a seed.

The cache is built by a CPU prebuild job (scripts/job_mmap_prebuild.sh: the run's own config with
++data.memmap_prebuild=true), never inside a GPU job: a run that finds no cache refuses with the command that builds
it (a build inside a GPU job holds its GPU idle for the build, and concurrent jobs would race to build it; falling back
to the in-memory path would change the host memory the job was sized for). The build takes a lock per depth
(dirlock), checks the free disk against the arrays' size and prunes the least recently used caches of the root when
short, preallocates every file (posix_fallocate), stages in node-local $TMPDIR when it has room (else in a staging dir
on the cache's filesystem) named by host, job and pid, and appears by one rename; it never deletes another job's
staging dir. A run checks the canaries on open (array sizes and the bytes at both ends of every array, and the first
and last |M|^2 of every pool segment against the pool file itself) and touches last_used, which the pruning reads.

Not on this path (asserted): training.sign_head, data.resonance_per_event, data.phase_space_on_pool,
data.target_physics_hybrid, data.target_propagator_tchannel.
"""
import socket
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

import logging.handlers  # noqa: F401  (logger.py uses logging.handlers without importing it)

from logger import LOGGER
from dirlock import dir_lock
import keyed_aug
from keyed_aug import pool_identity, pool_stub

# The format of the cached arrays. Bump it with any change to what _build_base or _build_features write (the
# fingerprint in tests/test_mmap_key.py fails until it is bumped and re-recorded).
MMAP_VERSION = 4
BUILD_CHUNK = 1 << 18          # events per piece of a build (host memory bounded: about 0.5 GB at 10 particles)


def format_fingerprint():
    """sha256 of the code that writes the cached arrays (the base and derived builds, the centre-of-mass boost, the
    target factor and the off-shellness masks): tests/test_mmap_key.py pins it to MMAP_VERSION, so a change to what
    the cache holds fails the test until the version is bumped. The key itself never hashes source text."""
    import inspect
    import experiment
    E = experiment.AmplitudeExperiment
    me = sys.modules[__name__]
    parts = [inspect.getsource(getattr(me, n)) for n in ("_build_base", "_build_features", "_alloc")]
    parts += [inspect.getsource(f) for f in (E._boost_com, E._physics_logF, E._eikonal_logS, E._antenna_log, E._iden_log,
                                                E._setup_offshell_masks, experiment.massive_antenna_log)]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()
CHUNK = 1 << 22            # elements per streamed chunk (a multiple of the 8192-element reduction block)
NP_BLOCK = 8192            # numpy's pairwise-sum block over a contiguous float reduction (NPY_BUFSIZE)


# ----------------------------------------------------------------------------------------------------------------
# Streamed reductions with numpy's own summation order
# ----------------------------------------------------------------------------------------------------------------
class F32FlatSum:
    """np.add.reduce over a contiguous float32 array fed in pieces, bitwise: numpy sums a contiguous reduction in
    blocks of 8192 elements, each block pairwise, the block sums accumulated one after the other in float32."""

    def __init__(self):
        self.acc = None
        self.buf = np.empty(0, np.float32)
        self.n = 0

    def _block(self, s):
        self.acc = s if self.acc is None else np.float32(self.acc + s)

    def add(self, x):
        x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
        self.n += x.size
        if self.buf.size:
            take = min(NP_BLOCK - self.buf.size, x.size)
            self.buf = np.concatenate([self.buf, x[:take]])
            x = x[take:]
            if self.buf.size == NP_BLOCK:
                self._block(np.add.reduce(self.buf)); self.buf = np.empty(0, np.float32)
        k = x.size // NP_BLOCK
        if k:
            for s in np.add.reduce(x[:k * NP_BLOCK].reshape(k, NP_BLOCK), axis=1):
                self._block(s)
        if x.size - k * NP_BLOCK:
            self.buf = x[k * NP_BLOCK:].copy()

    def result(self):
        if self.buf.size:
            self._block(np.add.reduce(self.buf)); self.buf = np.empty(0, np.float32)
        return np.float32(0.0) if self.acc is None else self.acc


def f32_mean_std(chunks, scale=None):
    """(np.mean(a), np.std(a)) of the float32 array a = concatenation of chunks() (or of chunks() / scale), bitwise
    numpy's _mean / _var / _std on the concatenated array. `chunks` is a callable returning a fresh iterator of float32
    pieces (it is read twice: the mean, then the squared deviations)."""
    def pieces():
        for c in chunks():
            yield c if scale is None else c / scale
    s = F32FlatSum()
    for c in pieces():
        s.add(c)
    n = np.intp(s.n)
    tot = s.result()
    mean = tot.dtype.type(tot / n)                                             # _mean: numpy scalar branch
    arrmean = np.array(tot, dtype=np.float32).reshape(1, 1)                    # _var: keepdims ndarray branch
    arrmean = np.true_divide(arrmean, n, out=arrmean, casting="unsafe", subok=False)
    q = F32FlatSum()
    for c in pieces():
        x = np.asanyarray(c - arrmean)
        x = np.multiply(x, x, out=x)
        q.add(x)
    ret = q.result()
    ret = ret.dtype.type(ret / np.maximum(n - 0, 0))
    std = ret.dtype.type(np.sqrt(ret))
    return mean, std


def _rowsum(it):
    """Sequential axis-0 sum of the row blocks of `it` (numpy adds the rows of a C-order (N, C) array one after
    the other: row 0, then += row 1, ...); returns (sum, number of rows)."""
    acc, n = None, 0
    for c in it:
        n += c.shape[0]
        acc = np.add.reduce(c if acc is None else np.concatenate([acc[None], c]), axis=0)
    return acc, n


def rows_mean_std(chunks):
    """(a.mean(0), a.std(0)) of the float64 (N, C) array a = concatenation of chunks() (a callable returning a fresh
    iterator of row blocks; read twice), bitwise numpy's _mean / _var / _std."""
    S, n = _rowsum(chunks())
    rc = np.intp(n)
    mean = np.true_divide(S, rc, casting="unsafe", subok=False)
    arrmean = np.true_divide(S.reshape(1, -1), rc, casting="unsafe", subok=False)

    def dev():
        for c in chunks():
            x = np.asanyarray(c - arrmean)
            yield np.multiply(x, x, out=x)
    Q, _ = _rowsum(dev())
    var = np.true_divide(Q, np.maximum(rc - 0, 0), casting="unsafe", subok=False)
    return mean, np.sqrt(var)


# ----------------------------------------------------------------------------------------------------------------
# Dataset and sampler over the memory-mapped arrays


# ----------------------------------------------------------------------------------------------------------------
# The run's view of the cache: what a batch is gathered and computed from
# ----------------------------------------------------------------------------------------------------------------
class MmapSource:
    """Everything a batch needs besides its rows: the base maps (momenta, PDG ids, sqrt(s_hat), each event's first
    particle row), the run's event map (virtual row -> base event row), the per-segment keys of the augmentation, the
    token table, the order rows, the off-shellness map and its standardization, the momentum scale and the seed."""

    def __init__(self, d, fdir, meta, ev_rows, seed, mom_div, dimless, tok_U, tok_lut, order_rows,
                 osh_stats, osh_eps, F):
        self.mom, self.pdg, self.rs, self.evp = (_open(d, n) for n in ("mom", "pdg", "rs", "evp"))
        segs = meta["segs"]
        self.seg_ev0 = np.array([s["ev0"] for s in segs], dtype=np.int64)
        self.seg_P = np.array([s["P"] for s in segs], dtype=np.int64)
        self.seg_uid = np.array([s["uid"] for s in segs], dtype=np.uint64)
        self.ev_rows = ev_rows
        self.seed, self.mom_div, self.dimless = int(seed), float(mom_div), bool(dimless)
        self.tok_U, self.tok_lut, self.order_rows = tok_U, tok_lut, order_rows
        self.osh = _open(fdir, "osh") if osh_stats is not None else None
        self.osh_mu, self.osh_sd = ((np.asarray(osh_stats[0], np.float64), np.asarray(osh_stats[1], np.float64))
                                    if osh_stats is not None else (None, None))
        self.osh_eps, self.F = osh_eps, int(F)
        self.logF = None    # (virtual rows,) float32 log of the data factor, set by init_data_recipes_mmap
        self.alp = None     # data.alphas_input: the per-event alpha_s map, set by init_data_recipes_mmap
        self.key_rows = None   # a seeded train draw: each virtual row's augmentation index (its place in the selection)

    def osh_transformed(self, base_rows):
        """sign(o) log1p|o| of the raw off-shellness of `base_rows` (o / eps under dimensionless_inputs), float64"""
        o = np.asarray(self.osh[base_rows]).astype(np.float64)
        if self.dimless:
            o = o / self.osh_eps
        return np.sign(o) * np.log1p(np.abs(o))

    def gather(self, vrows, pid):
        """(momenta (m, 4) float32, tokens (m,) int64, order (n, F[+1]) float32, counts (n,)) of the virtual rows"""
        r = self.ev_rows[vrows]
        seg = np.searchsorted(self.seg_ev0, r, side="right") - 1
        P = self.seg_P[seg]
        csum = np.cumsum(P)
        total = int(csum[-1]) if len(csum) else 0
        gather = np.repeat(np.asarray(self.evp[r]) - (csum - P), P) + np.arange(total, dtype=np.int64)
        T = keyed_aug.trafo_components(self.seed, self.seg_uid[seg],
                                       r - self.seg_ev0[seg] if self.key_rows is None else self.key_rows[vrows])
        ev_of = np.repeat(np.arange(len(r)), P)
        T = [[t[ev_of] for t in row] for row in T]
        mom = keyed_aug.apply_components(T, np.asarray(self.mom[gather])).astype(np.float32)
        if self.dimless:
            rs_p = np.repeat(np.asarray(self.rs[r]), P)
            mom = (mom.astype(np.float64) / rs_p[:, None]).astype(np.float32)
        mom = mom / self.mom_div
        pdg = np.asarray(self.pdg[gather])
        tok = self.tok_lut[np.repeat(pid, P), np.searchsorted(self.tok_U, pdg)]
        order = self.order_rows[pid]
        if self.osh is not None:
            n_pdg = self.osh.shape[1]
            order[:, self.F - n_pdg:self.F] = ((self.osh_transformed(r) - self.osh_mu) / self.osh_sd).astype(np.float32)
        if self.alp is not None:
            a = np.asarray(self.alp[r], dtype=np.float64)
            col = ((np.log(a) + self.alp_shift) / self.alp_scale).astype(np.float32)
            order = np.concatenate([order, col[:, None]], axis=1)
        if self.dimless:
            lrs = np.log10(np.asarray(self.rs[r])).astype(np.float32)
            order = np.concatenate([order, lrs[:, None]], axis=1)
        if self.logF is not None:   # model.input_asym_regular_target=emission: log F last (wrappers._asym_mu)
            order = np.concatenate([order, self.logF[vrows][:, None]], axis=1)
        return mom, tok, order, P


class MmapAmplitudeDataset(Dataset):
    """AmplitudeDataset over the run's view of the cache (MmapSource), restricted to `rows` (a range, never
    materialised, or an int64 array of virtual rows). A batch is gathered from the maps (numpy reads only the pages it
    touches; the pages are the file's, shared with every dataloader worker), augmented and scaled, and returned
    exactly as AmplitudeDataset.__getitems__ returns it, the integers widened to int64 and the floats cast to
    `dtype`."""

    def __init__(self, src, amplitudes, process_ids, dtype, rows):
        self.src, self.amplitudes, self.process_ids, self.dtype = src, amplitudes, process_ids, dtype
        self.rows = rows if isinstance(rows, range) else np.asarray(rows, dtype=np.int64)

    def __len__(self):
        return len(self.rows)

    def _rows(self, idx):
        if isinstance(self.rows, range):
            assert self.rows.step == 1
            return idx + self.rows.start
        return self.rows[idx]

    def _f(self, a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(self.dtype)

    def __getitems__(self, indices):
        from dataset import _Prebatched
        if os.environ.get("LLOCA_FETCH", "batch") == "item":
            return [self[int(i)] for i in indices]
        v = self._rows(np.asarray(indices, dtype=np.int64))
        pid = np.asarray(self.process_ids[v]).astype(np.int64)
        mom, tok, order, P = self.src.gather(v, pid)
        ptr = torch.zeros(len(v) + 1, dtype=torch.long)
        ptr[1:] = torch.from_numpy(np.cumsum(P))
        return [_Prebatched((
            self._f(mom),
            self._f(np.asarray(self.amplitudes[v])),
            torch.from_numpy(tok.astype(np.int64)),
            self._f(order),
            ptr,
            torch.from_numpy(pid),
        ))]

    def __getitem__(self, i):
        v = np.array([int(self._rows(np.int64(i)))], dtype=np.int64)
        pid = np.asarray(self.process_ids[v]).astype(np.int64)
        mom, tok, order, _ = self.src.gather(v, pid)
        return (
            self._f(mom),
            self._f(np.asarray(self.amplitudes[v[0]])),
            torch.from_numpy(tok.astype(np.int64)),
            self._f(order[0]),
            torch.tensor(int(pid[0]), dtype=torch.long),
        )


class RandomBatchSampler(Sampler):
    """BatchSampler(RandomSampler(range(n)), batch_size, drop_last) without RandomSampler's per-epoch
    randperm(n).tolist(): a Python list of n ints (~36 B per event, 4.9 GB at 1.35e8 train events) in the main
    process. Same draws (the seed from the global torch RNG at the first batch of an epoch, then a private
    generator's randperm), same batches in the same order; the batches are slices of the permutation (8 B per
    event)."""

    def __init__(self, n, batch_size, drop_last=True):
        self.n, self.batch_size, self.drop_last = int(n), int(batch_size), bool(drop_last)

    def __len__(self):
        return self.n // self.batch_size if self.drop_last else -(-self.n // self.batch_size)

    def __iter__(self):
        seed = int(torch.empty((), dtype=torch.int64).random_().item())
        g = torch.Generator()
        g.manual_seed(seed)
        perm = torch.randperm(self.n, generator=g).numpy()
        stop = len(self) * self.batch_size if self.drop_last else self.n
        for i in range(0, stop, self.batch_size):
            yield perm[i:i + self.batch_size]


def first_k_per_process(process_ids, start, stop, n_proc, k):
    """{p: rows of process p among rows [start, stop) of `process_ids`, ascending, the first k of them (all if k is
    None)}, i.e. split_idx[pid == p][:k] for split_idx = arange(start, stop), read in chunks and stopped as soon as
    every process has k."""
    out = {p: [] for p in range(n_proc)}
    need = np.full(n_proc, np.iinfo(np.int64).max if k is None else int(k), dtype=np.int64)
    pos = start
    while pos < stop and need.max() > 0:
        end = min(stop, pos + CHUNK)
        pid = np.asarray(process_ids[pos:end]).astype(np.int64)
        order = np.argsort(pid, kind="stable")
        cnt = np.bincount(pid, minlength=n_proc)
        bounds = np.concatenate([[0], np.cumsum(cnt)])
        for p in np.flatnonzero((cnt > 0) & (need > 0)):
            sel = order[bounds[p]:bounds[p + 1]][:need[p]] + pos
            out[p].append(sel)
            need[p] -= len(sel)
        pos = end
    return {p: (np.concatenate(v).astype(np.int64) if v else np.empty(0, np.int64)) for p, v in out.items()}


# ----------------------------------------------------------------------------------------------------------------
# Cache build / open


# ----------------------------------------------------------------------------------------------------------------
# Keys
# ----------------------------------------------------------------------------------------------------------------
def _alphas_path(pool):
    """the per-event alpha_s next to a pool (mg5_pipeline_final.build_lhe_pp; tools/recover_alphas.py)"""
    return pool[:-len(".npy")] + ".alphas.npy"


def pool_rows(pool):
    """a pool's row count, a composed pool's from its stub"""
    stub = pool_stub(pool)
    return stub["shape"][0] if stub is not None else np.load(pool, mmap_mode="r").shape[0]


def load_alphas(pool):
    """a pool's per-event alpha_s, refused unless it holds one value per pool row (a shorter one is left over from an
    earlier pool: 278 catalog_v4 train sidecars, extrap_explain step 8; tools/relabel_pools.py --apply rewrites them)"""
    ap = _alphas_path(pool)
    a = np.load(ap, mmap_mode="r")
    assert len(a) == pool_rows(pool), f"{ap}: {len(a)} rows for a pool of {pool_rows(pool)}"
    return a


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_jsonable(v) for v in x.tolist()]
    if isinstance(x, (np.floating, float)):
        return repr(float(x))
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def _small_file_id(path):
    """[basename, sha256 of the content] of a small input file (a diagram sidecar, the coupling table), or None"""
    if path is None or not os.path.exists(path):
        return None
    return [os.path.basename(path), hashlib.sha256(open(path, "rb").read()).hexdigest()]


def _file_digest(exp, path):
    """sha256 of a file the cached targets depend on (the coupling table of data.target_physics_factor), resolved as
    experiment._physics_logF resolves it"""
    p = os.path.expandvars(str(path))
    p = p if os.path.isabs(p) else os.path.join(os.path.dirname(os.path.abspath(experiment_file())), p)
    return hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None


def experiment_file():
    import experiment
    return experiment.__file__


def _hash(doc):
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:24]


def _alphas_identity(pool):
    """The identity of a pool's per-event alpha_s file, None when it has none. A pool composed at load gets its alpha_s
    from its rows (mix_compose.alphas_of_rows), whose bytes differ by an ulp between nodes (numpy's SIMD log: CC's htc
    and GPU nodes, 2026-11-12, so a CPU prebuild never matched its GPU run): it is keyed by the rows it is made from."""
    stub = pool_stub(pool)
    if stub is not None:
        return stub["alphas"]
    a = _alphas_path(pool)
    if not os.path.exists(a):
        return None
    pid = pool_identity(pool)
    if str(pid[2]).startswith("rows:"):
        return ["alphas_of_rows", pid]
    load_alphas(pool)   # a sidecar of another length refuses here too, so a cache built on it before is never reopened
    return pool_identity(a)


def write_pool_stub(train, others, z):
    """<train>.identity.json (keyed_aug.pool_stub) for the train pool `train`, beside it: its identity, its alpha_s
    identity, its shape, and datagen.mixed_generation's z (any_version=True, z_max=0: {role: {...}}) against the
    pools `others` ({role: path}) whose identities it records."""
    from keyed_aug import STUB_SUFFIX
    doc = {"recipe_sha256": hashlib.sha256(open(train + ".recipe.json", "rb").read()).hexdigest(),
           "identity": pool_identity(train), "alphas": _alphas_identity(train),
           "shape": list(np.load(train, mmap_mode="r").shape),
           "mixed_generation": {"against": {r: pool_identity(p) for r, p in others.items()}, "z": z}}
    with open(train + STUB_SUFFIX + ".tmp", "w") as f:
        json.dump(doc, f)
    os.replace(train + STUB_SUFFIX + ".tmp", train + STUB_SUFFIX)


def base_key_doc(cfg, names, roles, paths):
    """What the base arrays are made of: the pools' content, their layout and the format. Nothing a run chooses."""
    porder = str(cfg.data.get("particle_order", "none"))
    return {
        "format": MMAP_VERSION,
        "roles": list(roles),
        "names": list(names),
        "pools": {r: [pool_identity(paths[r][n]) for n in names] for r in roles},
        "alphas": {r: [_alphas_identity(paths[r][n]) for n in names] for r in roles},
        "particle_order": porder,
        # particle_order=shuffle draws the slot order from data.seed (a data choice, not the run's seed)
    }


def _orders_inputs(exp, names):
    import mg5_pipeline_final as mg
    ddir = exp.cfg.model.get("diagrams_dir", "data/diagrams")
    if not os.path.isabs(ddir):
        ddir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ddir)
    out = []
    for n in names:
        pc = mg.PROCESSES.get(n, {})
        out.append(_jsonable([list(exp._orders_of(n)),
                              {k: pc.get(k) for k in ("kind", "order", "alphas_prefactor", "nfinal")},
                              exp._diagram_born_orders(n), _small_file_id(exp._resolve_diagram_path(ddir, n))]))
    return out


def _key_floats(x):
    """nested lists of floats to 12 significant digits (None kept): computed values keyed by what they mean"""
    return None if x is None else [_key_floats(v) if isinstance(v, (list, tuple)) else float(f"{float(v):.12g}")
                                   for v in x]


def _has_loop(path):
    """Whether a diagram sidecar holds one-loop diagrams (tools/dump_diagrams.py writes n_loop per subprocess)."""
    if path is None:
        return False
    with open(path) as f:
        return any(sub.get("n_loop", 0) for sub in json.load(f)["subprocesses"])


def _fg_key(exp, names):
    """data.target_physics_fg's part of the features key: target_fg.py's bytes and each process's card"""
    tools = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import target_fg
    cards = json.dumps([target_fg.run_card(exp, n) for n in names])
    return hashlib.sha256(open(os.path.join(tools, "target_fg.py"), "rb").read() + cards.encode()).hexdigest()[:16]


def features_key_doc(exp, names, want_offshell, sidecars):
    """What the derived per-event inputs are computed from (besides the base arrays): the target factor's
    definition and the off-shellness masks' inputs. Their standardization is the run's, at open."""
    cfg = exp.cfg
    phys_on = bool(cfg.data.get("target_physics_factor", False))
    orders_on = bool(cfg.data.get("target_physics_orders", False))
    return _jsonable({
        "format": MMAP_VERSION,
        "phys": ([float(cfg.data.get("target_physics_s0", 289.0)),
                  str(cfg.data.get("target_physics_couplings", "default")),
                  _file_digest(exp, cfg.data.get("target_physics_couplings",
                                                 "analysis/catalog_daniel/data/diagram_couplings.json")),
                  bool(cfg.data.get("target_physics_dim_only", False)),
                  str(cfg.data.get("target_physics_dim_ref", "shat")),
                  bool(cfg.data.get("target_physics_eikonal", False)),
                  float(cfg.data.get("target_physics_qperp_tau", 0.3)),
                  float(cfg.data.get("target_physics_alpha_inv", 132.507)),
                  orders_on, exp._target_orders_source() if orders_on else None]
                 # appended only when on, so every existing cache keeps its key
                 + (["iden"] if bool(cfg.data.get("target_physics_iden", False)) else [])
                 + (["antenna"] if bool(cfg.data.get("target_physics_antenna", False)) else [])
                 + (["antenna_massive"] if bool(cfg.data.get("target_antenna_massive", False)) else [])
                 # data.target_physics_fg: F_g of tools/target_fg.py, keyed by its bytes and every process's card as F_g
                 # reads it (target_fg.run_card: masses, widths, Yukawas, a non-SM model's UFO vertex table)
                 + (["fg", _fg_key(exp, names)]
                    if bool(cfg.data.get("target_physics_fg", False)) else [])
                 + (["fg_one_rule"] if bool(cfg.data.get("target_physics_fg_one_rule", False)) else [])
                 if phys_on else None),
        "orders_in": _orders_inputs(exp, names) if orders_on else None,
        "offshell": ({
            "pdgs": exp._internal_mass_pdgs,
            "sidecars": [_small_file_id(p) for p in sidecars],
            # to 12 digits: a table mass is 10**log10(m) (mg5_pipeline_final._table_mass), whose last bits differ between
            # nodes (172.49999999999991 on CC htc, 172.50000000000009 on its GPU nodes, 2026-11-12)
            "internal_masses": _key_floats(getattr(exp, "_internal_mass_by_proc", None)),
            "per_shat": bool(cfg.data.get("dimensionless_inputs", False)),
        } if want_offshell else None),
        # plan loop_r step 11: the masks of a one-loop sidecar change with diagram_graphs.SKIP_LOOP_LINES; added only
        # where it is on and a sidecar holds loop diagrams, so every existing cache keeps its key
        **({"loop_lines": "skip"} if want_offshell and __import__("diagram_graphs").SKIP_LOOP_LINES
           and any(_has_loop(p) for p in sidecars) else {}),
    })


# ----------------------------------------------------------------------------------------------------------------
# Cache directories: depth, disk, staging, pruning, canaries
# ----------------------------------------------------------------------------------------------------------------
def _cache_root(cfg):
    root = cfg.data.get("memmap_dir", None)
    if root in (None, "null", "none", ""):
        root = os.path.join(os.environ.get("SCRATCH") or os.path.join(cfg.run_dir, ".."), "amp_mmap_cache")
    return os.path.abspath(str(root))


def _open(d, name):
    return np.load(os.path.join(d, name + ".npy"), mmap_mode="r")


def _cap(c):
    return int(c) if c not in (None, "null", "none") else None


def _need(cap_for, names, roles, paths):
    """{(role, name): events the run reads from the pool (its first ones)}"""
    out = {}
    for r in roles:
        cap = _cap(cap_for[r])
        for n in names:
            stub = pool_stub(paths[r][n])
            N0 = stub["shape"][0] if stub is not None else np.load(paths[r][n], mmap_mode="r").shape[0]
            out[(r, n)] = N0 if cap is None else min(N0, cap)
    return out


def _train_draw(exp, need, full, names):
    """{name: sorted pool rows} of each train pool a seeded draw (data.train_draw=seed, D907) keeps part of, by the
    in-memory path's rule (experiment._train_rows); pools read as their first rows are absent"""
    out = {}
    for n in names:
        r = exp._train_rows(full[("train", n)], need[("train", n)])
        if isinstance(r, np.ndarray):
            out[n] = r
    return out


def _sel(need, draw, r, n):
    """The rows the run reads of segment (r, n), counted from the segment's start: a seeded train draw's index array,
    else a slice of its first need[(r, n)] (a contiguous read)"""
    return draw[n] if r == "train" and n in draw else slice(0, need[(r, n)])


def _ev(ix, base):
    """Event rows of the base maps of selection ix in a segment starting at base"""
    return slice(base + ix.start, base + ix.stop) if isinstance(ix, slice) else base + ix


def _pt(ix, p0, P):
    """Particle rows of the base maps of selection ix in a segment of P particles per event starting at p0"""
    return (slice(p0 + ix.start * P, p0 + ix.stop * P) if isinstance(ix, slice)
            else (p0 + ix[:, None] * P + np.arange(P)).reshape(-1))


def _draw_key(draw, names):
    """{} without a draw (older keys stay valid), else the hash of every drawn row set"""
    return {"train_draw": _hash({n: hashlib.sha256(draw[n].tobytes()).hexdigest() for n in names if n in draw})} \
        if draw else {}


def _depth_name(cap_for, roles):
    return "_".join(f"{r}{_cap(cap_for[r]) if _cap(cap_for[r]) is not None else 'all'}" for r in roles)


def _find_depth(kdir, need):
    """The smallest built depth under kdir whose every segment holds at least the events the run reads, or None"""
    best = None
    if not os.path.isdir(kdir):
        return None
    for dn in sorted(os.listdir(kdir)):
        mp = os.path.join(kdir, dn, "meta.json")
        if dn.startswith(".") or not os.path.exists(mp):
            continue
        meta = json.load(open(mp))
        if all(s["n"] >= need[(s["role"], s["name"])] for s in meta["segs"]):
            tot = sum(s["n"] for s in meta["segs"])
            if best is None or tot < best[0]:
                best = (tot, os.path.join(kdir, dn), meta)
    return None if best is None else best[1:]


def _canary(d, arrays):
    """{array: [size in bytes, sha256 of its first and last 64 KiB]} of the files in d"""
    out = {}
    for a in arrays:
        p = os.path.join(d, a + ".npy")
        size = os.path.getsize(p)
        h = hashlib.sha256()
        with open(p, "rb") as f:
            h.update(f.read(1 << 16))
            f.seek(max(0, size - (1 << 16)))
            h.update(f.read(1 << 16))
        out[a] = [int(size), h.hexdigest()]
    return out


def _check_canary(d, meta, paths):
    now = _canary(d, list(meta["canary"]))
    bad = [a for a in meta["canary"] if now[a] != meta["canary"][a]]
    assert not bad, f"memmap cache {d}: {bad} differ from what the build wrote (truncated or overwritten); rebuild it"
    amp = _open(d, "amp")
    for s in meta["segs"]:
        if s["n"] == 0 or pool_stub(paths[s["role"]][s["name"]]) is not None:
            continue        # a stubbed pool is bound to the cache by its identity in the key (base_key_doc)
        pool = np.load(paths[s["role"]][s["name"]], mmap_mode="r")
        first, last = float(pool[0, -1]), float(pool[s["n"] - 1, -1])
        assert first == float(amp[s["ev0"]]) and last == float(amp[s["ev0"] + s["n"] - 1]), \
            f"memmap cache {d}: segment {s['role']}/{s['name']} does not match its pool {paths[s['role']][s['name']]}"


def _touch(d):
    p = os.path.join(d, "last_used")
    with open(p, "a"):
        pass
    os.utime(p, None)


def _last_used(d):
    p = os.path.join(d, "last_used")
    return os.path.getmtime(p) if os.path.exists(p) else os.path.getmtime(d)


def _du(d):
    return sum(os.path.getsize(os.path.join(a, f)) for a, _, fs in os.walk(d) for f in fs)


STAGE_STALE_S = 2 * 86400      # a staging dir older than this belongs to a build that died (a build takes < 1 h)
TOUCH_EVERY_S = 1800           # a run refreshes its cache's last_used this often while it is open


def _related(a, b):
    """a is b, or one of them lies inside the other"""
    a, b = os.path.abspath(a), os.path.abspath(b)
    return a == b or a.startswith(b + os.sep) or b.startswith(a + os.sep)


def _rm_stale_stages(root):
    """Remove the staging dirs (.stage.*) under root's key dirs and depth dirs older than STAGE_STALE_S: builds that
    died there (a live build's stage is younger: the build takes well under that)"""
    for base, dirs, _ in os.walk(root):
        if base.count(os.sep) - root.rstrip(os.sep).count(os.sep) > 2:
            dirs[:] = []
            continue
        for dn in list(dirs):
            if dn.startswith(".stage.") and time.time() - os.path.getmtime(os.path.join(base, dn)) > STAGE_STALE_S:
                LOGGER.info(f"data.memmap: removing the stale staging dir {os.path.join(base, dn)}")
                shutil.rmtree(os.path.join(base, dn), ignore_errors=True)
                dirs.remove(dn)


def prune(root, need_bytes, keep, min_idle_s):
    """Remove the least recently used built depths under root (never `keep` nor a dir containing it or inside it,
    never one used within min_idle_s: an open run refreshes its last_used every TOUCH_EVERY_S; never a lock) until
    need_bytes are free on root's filesystem; stale staging dirs go first. Returns the removed dirs."""
    if not os.path.isdir(root):
        return []
    _rm_stale_stages(root)
    cands = []
    for k in os.listdir(root):
        kd = os.path.join(root, k)
        if not os.path.isdir(kd) or k.startswith("."):
            continue
        for dn in os.listdir(kd):
            d = os.path.join(kd, dn)
            if (dn.startswith(".") or dn.endswith(".lockdir") or not os.path.exists(os.path.join(d, "meta.json"))
                    or _related(d, keep)):
                continue
            cands.append((_last_used(d), d))
    removed = []
    for t, d in sorted(cands):
        if shutil.disk_usage(root).free >= need_bytes:
            break
        if time.time() - t < min_idle_s:
            continue
        try:
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
            from cache_guard import site_users
            users = site_users(os.path.basename(os.path.dirname(d)))
        except Exception as e:                 # fails closed: a cache whose users cannot be read is kept
            users = ["unreadable: %s" % e]
        if users:
            LOGGER.info(f"data.memmap: keeping {d}: live job(s) name its key ({users})")
            continue
        LOGGER.info(f"data.memmap: pruning {d} (last used {time.ctime(t)}, {_du(d) / 1e9:.1f} GB)")
        gone = d + f".pruned.{_job_tag()}"
        try:
            os.rename(d, gone)          # out of every opener's search at once; open maps keep their pages
        except FileNotFoundError:       # another prune took it first
            continue
        shutil.rmtree(gone, ignore_errors=True)
        removed.append(d)
    return removed


def _job_tag():
    job = os.environ.get("SLURM_JOB_ID") or os.environ.get("_CONDOR_JOB_AD", "").split("/")[-1] or "nojob"
    return f"{socket.gethostname()}.{job}.{os.getpid()}"


def _alloc(path, dtype, shape):
    """np.lib.format.open_memmap(w+) with the file's blocks allocated up front (posix_fallocate), so a full disk
    fails here and not halfway through the build"""
    a = np.lib.format.open_memmap(path, "w+", dtype, shape)
    try:
        fd = os.open(path, os.O_RDWR)
        try:
            os.posix_fallocate(fd, 0, os.path.getsize(path))
        finally:
            os.close(fd)
    except (OSError, AttributeError) as e:   # a filesystem without fallocate: the disk check above still holds
        LOGGER.info(f"data.memmap: posix_fallocate not available on {path} ({e}); relying on the disk check")
    return a


def _staging(final_parent, need_bytes):
    """A new staging dir for one build: in node-local $TMPDIR when it has room for the arrays and is another
    filesystem, else beside the final dir; named by host, job and pid, so no two builds share one"""
    tag = _job_tag()
    tmp = os.environ.get("TMPDIR")
    if tmp and os.path.isdir(tmp) and os.stat(tmp).st_dev != os.stat(final_parent).st_dev \
            and shutil.disk_usage(tmp).free > 1.2 * need_bytes:
        d = os.path.join(tmp, f"amp_mmap_stage.{tag}")
    else:
        d = os.path.join(final_parent, f".stage.{tag}")
    os.makedirs(d)
    return d


def _publish(stage, final):
    """Move a finished staging dir to `final` with one rename on the cache's filesystem"""
    parent = os.path.dirname(final)
    if os.stat(stage).st_dev != os.stat(parent).st_dev:
        copy = os.path.join(parent, ".stage." + _job_tag() + ".copy")
        shutil.copytree(stage, copy)
        os.rename(copy, final)
        shutil.rmtree(stage, ignore_errors=True)
        return
    os.rename(stage, final)


# ----------------------------------------------------------------------------------------------------------------
# Build (CPU prebuild job only)
# ----------------------------------------------------------------------------------------------------------------
def _base_bytes(need, names, roles, paths):
    M = N = 0
    for r in roles:
        for n in names:
            stub = pool_stub(paths[r][n])
            ncol = (stub["shape"] if stub is not None else np.load(paths[r][n], mmap_mode="r").shape)[1]
            P = (ncol - 1) // 5
            N += need[(r, n)]; M += need[(r, n)] * P
    return M * (16 + 4) + N * (8 * 4), M, N


def _build_base(exp, c, d, need, key_doc):
    """Write the base arrays of the pools' first need[(role, name)] events into d; returns the meta"""
    from experiment import order_identical_particles
    cfg = exp.cfg
    names, roles, paths = c["names"], c["roles"], c["paths"]
    porder = key_doc["particle_order"]
    _, M, N = _base_bytes(need, names, roles, paths)
    mom = _alloc(os.path.join(d, "mom.npy"), np.float32, (M, 4))
    pdg = _alloc(os.path.join(d, "pdg.npy"), np.int32, (M,))
    amp = _alloc(os.path.join(d, "amp.npy"), np.float64, (N,))
    rs = _alloc(os.path.join(d, "rs.npy"), np.float64, (N,))
    evp = _alloc(os.path.join(d, "evp.npy"), np.int64, (N,))
    has_alphas = any(a is not None for r in roles for a in key_doc["alphas"][r])
    alp = _alloc(os.path.join(d, "alphas.npy"), np.float64, (N,)) if has_alphas else None
    segs, pb, eb = [], 0, 0
    for ri, r in enumerate(roles):
        for ni, n in enumerate(names):
            k = need[(r, n)]
            src = np.load(paths[r][n], mmap_mode="r")
            P = (src.shape[1] - 1) // 5
            first = {}
            slot = []
            for i in range(0, k, BUILD_CHUNK):        # in event chunks: host memory bounded whatever the pool
                j = min(k, i + BUILD_CHUNK)
                raw = np.asarray(src[i:j])
                parts, pdgs = raw[:, :4 * P], raw[:, 4 * P:-1].astype(int)
                if porder != "none":
                    parts = order_identical_particles(parts, pdgs, porder)
                com = exp._boost_com(parts, P)
                cm = com.astype(np.float64)
                q = cm[:, 0] + cm[:, 1]
                o, e = pb + i * P, eb + i
                mom[o:o + (j - i) * P] = com.reshape(-1, 4)
                pdg[o:o + (j - i) * P] = pdgs.reshape(-1)
                amp[e:e + j - i] = raw[:, -1]
                rs[e:e + j - i] = np.sqrt(q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(axis=1))
                evp[e:e + j - i] = o + np.arange(j - i, dtype=np.int64) * P
                u, fi = np.unique(pdgs.reshape(-1), return_index=True)
                for x, y in zip(u.tolist(), fi.tolist()):
                    first.setdefault(int(x), i + int(y) // P)
                if i == 0:
                    slot = [int(x) for x in pdgs[0]]
                del raw, parts, com, cm, q
            if alp is not None:
                alp[eb:eb + k] = (np.asarray(load_alphas(paths[r][n])[:k], dtype=np.float64)
                                  if key_doc["alphas"][r][ni] is not None else np.nan)
            segs.append({"role": r, "name": n, "ev0": eb, "n": int(k), "p0": pb, "P": int(P),
                         "uid": keyed_aug.pool_uid(key_doc["pools"][r][ni]),
                         "pdg_first": [[x, first[x]] for x in sorted(first)], "slot": slot})
            LOGGER.info(f"  [{r}] {n}: {k} events -> memmap base")
            pb += k * P; eb += k
    for a in (mom, pdg, amp, rs, evp) + ((alp,) if alp is not None else ()):
        a.flush()
    arrays = ["mom", "pdg", "amp", "rs", "evp"] + (["alphas"] if alp is not None else [])
    return {"key_doc": key_doc, "segs": segs, "M": int(M), "N": int(N), "has_alphas": bool(alp is not None),
            "canary": _canary(d, arrays), "built": time.strftime("%Y-%m-%dT%H:%M:%S"), "by": _job_tag()}


def _build_features(exp, c, d, meta, fd, fkey_doc, want_offshell):
    """Write the frame-independent derived inputs of every stored event into fd (logF, osh); returns their meta"""
    cfg = exp.cfg
    names = c["names"]
    phys_on = fkey_doc["phys"] is not None
    orders_on = bool(cfg.data.get("target_physics_orders", False))
    mom, rs = _open(d, "mom"), _open(d, "rs")
    alp = _open(d, "alphas") if meta["has_alphas"] else None
    N = meta["N"]
    logF = _alloc(os.path.join(fd, "logF.npy"), np.float64, (N,)) if phys_on else None
    n_pdg = len(exp._internal_mass_pdgs) if want_offshell else 0
    osh = _alloc(os.path.join(fd, "osh.npy"), np.float32, (N, n_pdg)) if want_offshell else None
    masks = exp._setup_offshell_masks(names) if want_offshell else None
    pidx = {n: i for i, n in enumerate(names)}
    dimless = bool(cfg.data.get("dimensionless_inputs", False))
    pieces = [(sg, i, min(sg["n"], i + BUILD_CHUNK)) for sg in meta["segs"] for i in range(0, sg["n"], BUILD_CHUNK)]
    for sg, i, j in pieces:             # in event chunks: every derived input is per event
        k, P, name = j - i, sg["P"], sg["name"]
        e0, p0 = sg["ev0"] + i, sg["p0"] + i * P
        pp = np.asarray(mom[p0:p0 + k * P]).reshape(k, P, 4).astype(np.float64)
        if phys_on:
            a_s = None
            if orders_on:
                a_s = np.asarray(alp[e0:e0 + k]) if alp is not None else np.full(k, np.nan)
                if np.isnan(a_s).all() and int(exp._orders_of(name)[2]) == 0:
                    a_s = np.ones(k)     # alpha_s power 0: the factor does not depend on alpha_s
                assert not np.isnan(a_s).any(), f"data.target_physics_orders: no per-event alpha_s for {sg['role']}/{name}"
            logF[e0:e0 + k] = exp._physics_logF(name, pp, alphas=a_s)
        if want_offshell:
            cols = np.zeros((k, n_pdg), dtype=np.float64)
            sel = masks[pidx[name]] if masks is not None else None
            if sel is not None:
                s_ev = np.asarray(rs[e0:e0 + k]) ** 2 if dimless else 1.0
                for col, pdg in enumerate(exp._internal_mass_pdgs):
                    props = sel.get(pdg, [])
                    if not props:
                        continue
                    offs = []
                    for mrow, mm in props:
                        q = np.einsum("s,nsc->nc", mrow, pp)
                        s_prop = q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(axis=1)
                        offs.append((s_prop - mm) / s_ev)
                    offs = np.stack(offs, axis=1)
                    idx = np.argmin(np.abs(offs), axis=1)
                    cols[:, col] = offs[np.arange(k), idx]
            osh[e0:e0 + k] = cols.astype(np.float32)
        del pp
    arrays = (["logF"] if phys_on else []) + (["osh"] if want_offshell else [])
    for a in (logF, osh):
        if a is not None:
            a.flush()
    return {"key_doc": fkey_doc, "canary": _canary(fd, arrays), "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "by": _job_tag()}


TP_FORMAT = 1                  # the format of tp_<tk>/logTP.npy (_build_tp); bump with any change to what it writes


def tp_key_doc(exp, names, masks, need, draw=None):
    """What data.target_propagators' factor is computed from (besides the base arrays): the masks (pdg, signed leg
    mask, M²), the widths, the straddle fraction and the train events the straddle is read on"""
    tp = exp._tp_settings()
    lev = {}
    if tp["level_events"]:   # data.level_events: the file's content (only when set: older tp_ keys stay valid)
        lp = str(tp["level_events"])
        lp = lp if os.path.isabs(lp) else os.path.join(os.path.dirname(os.path.abspath(__file__)), lp)
        lev = {"level_events": hashlib.sha256(open(lp, "rb").read()).hexdigest()}
    return _jsonable({
        **lev,
        "format": TP_FORMAT,
        "widths": tp["widths"],
        "pool_widths": [tp["pool_widths"].get(n, {}) for n in names],
        "straddle": tp["straddle"],
        "train_need": [int(need[("train", n)]) for n in names],
        **_draw_key(draw, names),
        "masks": [None if m is None else {str(p): [[_key_floats(list(mrow)), _key_floats([mm])[0]] for mrow, mm in lst]
                                          for p, lst in sorted(m.items())} for m in (masks or [None] * len(names))],
    })


def _build_tp(exp, c, d, meta, td, tkd, masks, need, draw=None):
    """Write log F of data.target_propagators for every stored event into td (logTP): the propagators straddling their
    pole on the run's train selection (experiment._tp_props), their Breit-Wigner factor per event (_tp_logF)"""
    names = c["names"]
    tp = exp._tp_settings()
    mom = _open(d, "mom")
    seg_of = {(s["role"], s["name"]): s for s in meta["segs"]}
    logTP = _alloc(os.path.join(td, "logTP.npy"), np.float64, (meta["N"],))
    props = {}
    for i, n in enumerate(names):
        s, k = seg_of[("train", n)], need[("train", n)]
        pp = np.asarray(mom[_pt(_sel(need, draw or {}, "train", n), s["p0"], s["P"])]).reshape(k, s["P"], 4).astype(np.float64)
        props[n] = exp._tp_props(n, masks[i] if masks else None, pp, tp, len(names))
    for sg in meta["segs"]:
        for i in range(0, sg["n"], BUILD_CHUNK):
            k = min(sg["n"], i + BUILD_CHUNK) - i
            p0 = sg["p0"] + i * sg["P"]
            pp = np.asarray(mom[p0:p0 + k * sg["P"]]).reshape(k, sg["P"], 4).astype(np.float64)
            logTP[sg["ev0"] + i:sg["ev0"] + i + k] = exp._tp_logF(sg["name"], props[sg["name"]], pp, tp)
    logTP.flush()
    return {"key_doc": tkd, "canary": _canary(td, ["logTP"]), "props": {n: len(v) for n, v in props.items()},
            "built": time.strftime("%Y-%m-%dT%H:%M:%S"), "by": _job_tag()}


def _ordered_map(fn, items, workers=None, ahead=2):
    """fn over items, yielded in order, computed by `workers` threads at most workers * ahead items ahead"""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    workers = workers or max(1, min(8, len(os.sched_getaffinity(0))))
    with ThreadPoolExecutor(workers) as ex:
        q = deque()
        it = iter(items)
        for x in it:
            q.append(ex.submit(fn, x))
            if len(q) >= workers * ahead:
                yield q.popleft().result()
        while q:
            yield q.popleft().result()


def _locked_build(final, need_bytes, root, build):
    """Build `final` once: under its lock, if no other job published it meanwhile; disk checked (pruning the least
    recently used caches when short), staged, published by a rename. build(stage_dir) writes the arrays and returns
    the meta."""
    parent = os.path.dirname(final)
    os.makedirs(parent, exist_ok=True)
    with dir_lock(final, on_wait=lambda o: LOGGER.info(f"data.memmap: build of {final} held by {o}, waiting")):
        if os.path.exists(os.path.join(final, "meta.json")):
            return json.load(open(os.path.join(final, "meta.json")))
        want = int(1.05 * need_bytes)
        if shutil.disk_usage(parent).free < want:
            prune(root, want, keep=final, min_idle_s=48 * 3600)
        free = shutil.disk_usage(parent).free
        if free < want:
            raise RuntimeError(f"data.memmap: {need_bytes / 1e9:.1f} GB needed for {final}, {free / 1e9:.1f} GB free "
                               f"on its filesystem after pruning the caches idle for 48 h")
        t0 = time.time()
        stage = _staging(parent, need_bytes)
        try:
            meta = build(stage)
            with open(os.path.join(stage, "meta.json"), "w") as f:
                json.dump(meta, f)
            _publish(stage, final)
        except BaseException:           # this job's own stage (and copy) only, already allocated to full size
            shutil.rmtree(stage, ignore_errors=True)
            shutil.rmtree(os.path.join(parent, ".stage." + _job_tag() + ".copy"), ignore_errors=True)
            raise
        LOGGER.info(f"data.memmap: built {final} in {time.time() - t0:.0f} s")
        return meta


# ----------------------------------------------------------------------------------------------------------------
# Entry: find (or, in a prebuild job, build) the cache, then open it for this run
# ----------------------------------------------------------------------------------------------------------------
class TailExact:
    """The exact float64 truth of the val and test roles, indexed like the arrays over every role (train first): an
    index set inside the tail returns its truth, one reaching into train returns None (scored on the rebuilt truth,
    preds_train.npz then says truth_kind 'rebuilt'). A train copy at catalog size would be ~1 GB of host RAM."""

    def __init__(self, a, start):
        self.a, self.start = a, int(start)

    def __getitem__(self, idx):
        idx = np.asarray(idx)
        if idx.size and int(idx.min()) < self.start:
            return None
        return self.a[idx - self.start]


def init_data_recipes_mmap(exp, c):
    """The memory-mapped twin of the tail of AmplitudeExperiment._init_data_recipes (from the per-role loads on).
    `c` holds the locals that function computed before: specs, names, roles, paths, use_pids, per_dataset, the
    frozen statistics (None when fitted here), amp_orders, n_order_features, cap_for, stats_path, stats_on_pool."""
    cfg = exp.cfg
    names, roles, paths = c["names"], c["roles"], c["paths"]
    assert not c["stats_on_pool"], "data.memmap: data.phase_space_on_pool is not implemented on the memmap path"
    assert not bool(cfg.data.get("target_physics_hybrid", False)), \
        "data.memmap: data.target_physics_hybrid (a per-process constant from its events) is implemented on the in-memory path only"
    assert not bool(cfg.data.get("resonance_per_event", False)), \
        "data.memmap: data.resonance_per_event is not implemented on the memmap path"
    tp_on = bool(cfg.data.get("target_propagators", False)) or bool(cfg.data.get("level_events"))
    # shortcut: the massless t-channel factor fits its |t| norm per run (exp._tch_norm); add it to tp_key_doc when needed
    assert not (tp_on and bool(cfg.data.get("target_propagator_tchannel", False))), \
        "data.memmap: data.target_propagator_tchannel is implemented on the in-memory path only"
    assert not bool(cfg.training.get("sign_head", False)), "data.memmap: training.sign_head is not implemented"
    phys_on = bool(cfg.data.get("target_physics_factor", False))
    orders_on = bool(cfg.data.get("target_physics_orders", False))
    assert phys_on or not orders_on, \
        "data.target_physics_orders acts through the target factor: set data.target_physics_factor=true"
    exp._target_factor_on = phys_on or tp_on
    exp._sign_head = False
    want_offshell = (exp._offshell_per_event and exp._use_internal_mass_scalars and bool(exp._internal_mass_pdgs))
    prebuild = bool(cfg.data.get("memmap_prebuild", False))
    # particle_order=shuffle draws one RNG stream across the pools as they load, so its slot orders would depend on
    # how deep the cache is (the in-memory path draws it only up to the run's caps)
    assert str(cfg.data.get("particle_order", "none")) != "shuffle", \
        "data.memmap: particle_order=shuffle is implemented on the in-memory path only"

    root = _cache_root(cfg)
    kdoc = base_key_doc(cfg, names, roles, paths)
    kdir = os.path.join(root, _hash(kdoc))
    need = _need(c["cap_for"], names, roles, paths)
    # a seeded train draw (D907) of part of a pool reads rows anywhere in it: the cache holds that pool whole and the
    # run gathers the drawn rows by index
    draw = _train_draw(exp, need, _need({"train": None}, names, ("train",), paths), names)
    depth = {**need, **{("train", n): pool_rows(paths["train"][n]) for n in draw}}
    exp._train_rows_of = {**getattr(exp, "_train_rows_of", {}), **draw}   # save_predictions maps train pool_row by it
    found = _find_depth(kdir, depth)
    rebuild = ("PYTHONPATH=. python run.py <this run's overrides> ++data.memmap=true ++data.memmap_prebuild=true "
               "(scripts/job_mmap_prebuild.sh)")
    if found is None:
        if not prebuild:
            raise RuntimeError(f"data.memmap: no cache of this run's pools at {kdir} deep enough for its caps; build "
                               f"it with a CPU prebuild job first: {rebuild}")
        d = os.path.join(kdir, _depth_name({**c["cap_for"], "train": None} if draw else c["cap_for"], roles))
        nb = _base_bytes(depth, names, roles, paths)[0]
        meta = _locked_build(d, nb, root, lambda st: _build_base(exp, c, st, depth, kdoc))
        with open(os.path.join(kdir, "key_doc.json"), "w") as f:
            json.dump(kdoc, f, indent=1)
    else:
        d, meta = found
        _touch(d)                       # in use from now on: no prune may take it (a features build's prune included)
    # the slot order of every process (the off-shellness masks and the eikonal read it)
    exp._slot_pdgs_by_name = {**{s["name"]: s["slot"] for s in meta["segs"] if s["slot"]},
                              **getattr(exp, "_slot_pdgs_by_name", {})}
    ddir = cfg.model.get("diagrams_dir", "data/diagrams")
    if not os.path.isabs(ddir):
        ddir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ddir)
    sidecars = [exp._resolve_diagram_path(ddir, n) for n in names] if want_offshell else []
    fdir = None
    if phys_on or want_offshell:
        fkd = features_key_doc(exp, names, want_offshell, sidecars)
        fdir = os.path.join(d, "feat_" + _hash(fkd))
        if not os.path.exists(os.path.join(fdir, "meta.json")):
            if not prebuild:
                if cfg.get("run_dir"):          # what this run hashed, to diff against <fdir>/meta.json's key_doc
                    os.makedirs(cfg.run_dir, exist_ok=True)
                    with open(os.path.join(cfg.run_dir, "memmap_feat_key_doc.json"), "w") as f:
                        json.dump(fkd, f, indent=1)
                raise RuntimeError(f"data.memmap: the cache {d} has no derived inputs for this run's target factor / "
                                   f"off-shellness ({fdir}); build them with a CPU prebuild job first: {rebuild}")
            nb = meta["N"] * (8 + 4 * len(exp._internal_mass_pdgs))
            _locked_build(fdir, nb, root, lambda st: _build_features(exp, c, d, meta, st, fkd, want_offshell))
    tdir = None
    if tp_on:
        masks = exp._setup_offshell_masks(names, pdgs=exp._tp_settings()["pdgs"]) if exp._tp_settings()["pdgs"] else None
        tkd = tp_key_doc(exp, names, masks, need, draw)
        tdir = os.path.join(d, "tp_" + _hash(tkd))
        if not os.path.exists(os.path.join(tdir, "meta.json")):
            if not prebuild:
                raise RuntimeError(f"data.memmap: the cache {d} has no target_propagators factor for this run "
                                   f"({tdir}); build it with a CPU prebuild job first: {rebuild}")
            _locked_build(tdir, meta["N"] * 8, root, lambda st: _build_tp(exp, c, d, meta, st, tkd, masks, need, draw))
    if prebuild:
        if c["mom_div"] is None and cfg.get("seed", None) is not None:
            # the GPU run's momentum scale for the seed this prebuild was given (so the run does not hold its GPU
            # for the augmentation passes)
            mom_stats(d, meta, names, need, int(cfg.seed), bool(cfg.data.get("dimensionless_inputs", False)), draw)
        LOGGER.info(f"data.memmap_prebuild: the cache {d} is ready{f' (derived inputs {fdir})' if fdir else ''}; "
                    f"exiting before the model")
        sys.exit(0)
    _open_run(exp, c, d, meta, fdir, need, want_offshell, tdir, draw)


def _keep_touching(d):
    """Refresh d/last_used every TOUCH_EVERY_S while this process lives (a daemon thread), so no prune takes the
    cache of a run that has it open"""
    import threading

    def beat():
        while True:
            time.sleep(TOUCH_EVERY_S)
            try:
                _touch(d)
            except OSError:
                pass
    threading.Thread(target=beat, name="memmap-last-used", daemon=True).start()


def mom_stats(d, meta, names, need, seed, dimless, draw=None):
    """(mom_div, mom_mean, mom_std) of a run's train selection at `seed`: np.std of its momenta as the network reads
    them before the scale, then the mean and std after it, bitwise as the in-memory path reduces them. Kept beside
    the cache in mom_stats/<key>.json (keyed by the selection, the seed and dimensionless_inputs): the prebuild job
    writes it for the seed it is given, so a GPU run reads three numbers; a run with another seed computes it (four
    augmentation passes over the train selection, threaded) and leaves it for the next."""
    seg_of = {(s["role"], s["name"]): s for s in meta["segs"]}
    sk = _hash({"seed": int(seed), "dimless": bool(dimless), "need": [need[("train", n)] for n in names],
                "format": MMAP_VERSION, **_draw_key(draw, names)})
    sp = os.path.join(d, "mom_stats", sk + ".json")
    if os.path.exists(sp):
        return tuple(json.load(open(sp)))
    mom, rs = _open(d, "mom"), _open(d, "rs")

    def piece(job):   # events i..j of the selection, keyed by their place in it (as the in-memory path's load)
        s, ix, i, j = job
        P = s["P"]
        sub = slice(i, j) if isinstance(ix, slice) else ix[i:j]
        com = np.asarray(mom[_pt(sub, s["p0"], P)]).reshape(j - i, P, 4)
        r_ = np.asarray(rs[_ev(sub, s["ev0"])]) if dimless else None
        return keyed_aug.model_momenta(com, seed, s["uid"], i, r_).reshape(-1, 4)
    step_ev = 1 << 16
    jobs = [(seg_of[("train", n)], _sel(need, draw or {}, "train", n), i, min(need[("train", n)], i + step_ev))
            for n in names for i in range(0, need[("train", n)], step_ev)]

    def chunks():               # in order, computed by a few threads ahead (numpy releases the GIL)
        return _ordered_map(piece, jobs)
    t1 = time.time()
    _, sd = f32_mean_std(chunks)
    mom_div = float(sd)
    mm_, ss_ = f32_mean_std(chunks, scale=mom_div)
    out = (mom_div, float(mm_), float(max(ss_, 1e-2)))
    os.makedirs(os.path.dirname(sp), exist_ok=True)
    tmp = sp + "." + _job_tag()
    with open(tmp, "w") as f:
        json.dump(list(out), f)
    os.replace(tmp, sp)
    LOGGER.info(f"data.memmap: momentum scale over the train selection at seed {seed} in {time.time() - t1:.0f} s "
                f"({sp})")
    return out


def _cgroup_mem_bytes():
    """The tightest memory limit of this process's cgroup and its parents (v2 memory.max, v1 memory.limit_in_bytes),
    None when none is set or readable"""
    lims = []
    try:
        for line in open("/proc/self/cgroup"):
            _, ctrl, path = line.rstrip("\n").split(":", 2)
            if ctrl not in ("", "memory"):
                continue
            base, fname = (("/sys/fs/cgroup", "memory.max") if ctrl == "" else
                           ("/sys/fs/cgroup/memory", "memory.limit_in_bytes"))
            while True:
                f = os.path.join(base + path, fname)
                if os.path.exists(f):
                    v = open(f).read().strip()
                    if v.isdigit() and int(v) < (1 << 60):
                        lims.append(int(v))
                if path in ("/", ""):
                    break
                path = os.path.dirname(path)
    except OSError:
        return None
    return min(lims) if lims else None


def _job_mem_bytes():
    """The job's host-memory limit: its cgroup's, else SLURM's (SLURM_MEM_PER_NODE, else SLURM_MEM_PER_CPU x CPUs, in
    MB), None when neither is known"""
    cg = _cgroup_mem_bytes()
    if cg is not None:
        return cg
    mb = os.environ.get("SLURM_MEM_PER_NODE")
    if mb is None and os.environ.get("SLURM_MEM_PER_CPU"):
        mb = int(os.environ["SLURM_MEM_PER_CPU"]) * int(os.environ.get("SLURM_CPUS_ON_NODE", "1"))
    return int(mb) * (1 << 20) if mb is not None else None


def _rss_bytes():
    """this process's anonymous resident memory (statm resident minus file-backed shared pages: a map's cached pages
    are not counted, they are what the copy replaces)"""
    with open("/proc/self/statm") as f:
        v = f.read().split()
    return (int(v[1]) - int(v[2])) * os.sysconf("SC_PAGE_SIZE")


RAM_MARGIN = 8 << 30   # left for the dataloader workers, evaluation and torch beside the copied arrays


def _local_world_size():
    """processes of this job on this node: env LOCAL_WORLD_SIZE (torchrun), default 1"""
    return max(1, int(os.environ.get("LOCAL_WORLD_SIZE", 1)))


def _to_ram(src):
    """data.memmap_in_ram: the batch source's per-batch maps (momenta, PDG ids, sqrt(s), event offsets, off-shellness,
    alpha_s) read whole into process memory, shared with the forked dataloader workers. On Lustre the page cache of a
    map is dropped now and then and every shuffled batch then faults thousands of single pages: fg_preproc's arms
    stalled 1 to 29 min between validations (FA-jeanzay-9b43a495, -d12f6c21, -9aa30e7e) where a sequential read of
    the whole cache takes seconds. Done only when the copies, the process's memory and RAM_MARGIN fit the job's
    memory (cgroup, else SLURM, else MemAvailable); the maps stay otherwise. Maps already copied are skipped (it runs
    once before the off-shellness statistics, whose shuffled pass over osh faults the same way, and once after
    alpha_s). Returns whether every map is in memory."""
    names = [n for n in ("mom", "pdg", "rs", "evp", "osh", "alp") if isinstance(getattr(src, n, None), np.memmap)]
    if not names:
        return True
    # every rank of the node copies the arrays: the job's memory must hold them once per process on the node
    need = sum(getattr(src, n).nbytes for n in names) * _local_world_size()
    limit = _job_mem_bytes()
    if limit is None:
        with open("/proc/meminfo") as f:
            avail = next(int(l.split()[1]) << 10 for l in f if l.startswith("MemAvailable"))
        limit = avail + _rss_bytes()
    if _rss_bytes() + need + RAM_MARGIN > limit:
        LOGGER.info(f"data.memmap_in_ram: {need / 1e9:.1f} GB of maps do not fit the job's {limit / 1e9:.1f} GB beside "
                    f"{_rss_bytes() / 1e9:.1f} GB in use; batches read the maps (page cache)")
        return False
    t = time.time()
    for n in names:
        setattr(src, n, np.array(getattr(src, n)))
    LOGGER.info(f"data.memmap_in_ram: {need / 1e9:.1f} GB of maps ({', '.join(names)}) read into memory in "
                f"{time.time() - t:.0f} s (job memory {limit / 1e9:.1f} GB)")
    return True


def _open_run(exp, c, d, meta, fdir, need, want_offshell, tdir=None, draw=None):
    """Point the experiment at the cache for this run: the selection, the tokens, the statistics (its own, or
    frozen), the per-event arrays in the role's shuffled order, and the batch source."""
    from particle_ids import global_encode, species_pdgs
    from preprocessing import preprocess_amplitude
    from experiment import recipe_process_cfg
    cfg = exp.cfg
    names, roles, specs, paths = c["names"], c["roles"], c["specs"], c["paths"]
    t0 = time.time()
    _check_canary(d, meta, paths)
    if fdir is not None:
        fmeta = json.load(open(os.path.join(fdir, "meta.json")))
        now = _canary(fdir, list(fmeta["canary"]))
        assert now == fmeta["canary"], f"memmap cache {fdir}: derived inputs differ from what the build wrote"
    if tdir is not None:
        tmeta = json.load(open(os.path.join(tdir, "meta.json")))
        assert _canary(tdir, ["logTP"]) == tmeta["canary"], f"memmap cache {tdir}: logTP differs from what the build wrote"
    _touch(d)
    phys_on = bool(cfg.data.get("target_physics_factor", False))
    dimless = bool(cfg.data.get("dimensionless_inputs", False))
    seg_of = {(s["role"], s["name"]): s for s in meta["segs"]}
    pidx = {n: i for i, n in enumerate(names)}
    mom, pdg, amp, rs = (_open(d, n) for n in ("mom", "pdg", "amp", "rs"))
    logF = _open(fdir, "logF") if phys_on else None
    logTP = _open(tdir, "logTP") if tdir is not None else None
    # data.target_over_born: a one-loop pool's V/B (with K's division or the offset O), built from the pool's own rows
    # by the in-memory path's code (experiment._one_loop_target); under target_over_born_tree_r only the one-loop pools
    vb_on = bool(cfg.data.get("target_over_born", False))
    sub = cfg.data.get("target_loop_subtract", None)
    fac_on = phys_on or logTP is not None or (vb_on and bool(cfg.data.get("target_loop_factor", False)))

    # ---- tokens: the registrations the in-memory path makes as it loads (each pool's distinct ids, ascending, in
    #      load order), then one table per process over every id of the cache ----
    seen = []
    for r in roles:
        for n in names:
            k, s, ix = need[(r, n)], seg_of[(r, n)], _sel(need, draw or {}, r, n)
            u = ([p for p, first in s["pdg_first"] if first < k] if isinstance(ix, slice)
                 else np.unique(np.asarray(pdg[_pt(ix, s["p0"], s["P"])])).tolist())
            if u:
                exp.tokenizer.register_and_encode(np.asarray(u, dtype=int))
                seen += u
    tok_U = np.unique(np.asarray(seen, dtype=np.int64))       # every id a selected event carries
    tok_lut = np.zeros((len(names), len(tok_U)), dtype=np.int64)
    for i, s in enumerate(specs):
        if c["use_pids"]:
            tok_lut[i] = exp.tokenizer.encode(tok_U)
        else:
            tok_lut[i] = global_encode(species_pdgs(tok_U, s.get("physics"), recipe_process_cfg(s)))
    for i, n in enumerate(names):
        exp._proc_npart[i] = int(seg_of[(roles[0], n)]["P"])

    # ---- momentum scale: the train selection's augmented momenta, as the in-memory path reduces them ----
    seed = exp._aug_seed()
    mom_div, mom_mean, mom_std = c["mom_div"], c["mom_mean"], c["mom_std"]
    if mom_div is None:
        mom_div, mom_mean, mom_std = mom_stats(d, meta, names, need, seed, dimless, draw)
    exp.mom_mean, exp.mom_std, exp.mom_div = [mom_mean], [mom_std], float(mom_div)

    # ---- dimensionless_inputs: the mass column's statistics over the massive train particles ----
    if dimless:
        dms = c.get("dimless_mass_stats")
        if c["use_pids"]:
            # one-hot PIDs have no mass column (wrappers.setup_dimless_pids): no statistics, None is frozen
            exp._dimless_mass_stats = None
        elif dms is not None:
            exp._dimless_mass_stats = [float(dms[0]), float(dms[1])]
        else:
            from particle_ids import GLOBAL_PROPERTY_MATRIX, PARTICLE_FEATURE_NAMES, MASS_MASSLESS_LOG10_THR
            raw_lm = np.asarray(GLOBAL_PROPERTY_MATRIX)[:, PARTICLE_FEATURE_NAMES.index("log10_mass_gev")]
            n1 = s1 = s2 = 0.0
            for n in names:
                s = seg_of[("train", n)]
                k, P, ix = need[("train", n)], s["P"], _sel(need, draw or {}, "train", n)
                pg = np.asarray(pdg[_pt(ix, s["p0"], P)])
                t = tok_lut[pidx[n]][np.searchsorted(tok_U, pg)].reshape(k, P)
                r_ = np.asarray(rs[_ev(ix, s["ev0"])])
                v = (raw_lm[t] - np.log10(r_)[:, None])[(raw_lm[t] >= MASS_MASSLESS_LOG10_THR) & (t > 0)]
                n1 += v.size; s1 += float(v.sum()); s2 += float((v.astype(np.float64) ** 2).sum())
            mu = s1 / n1 if n1 else 0.0
            sdv = float(np.sqrt(max(s2 / n1 - mu ** 2, 0.0))) if n1 else 1.0
            exp._dimless_mass_stats = [mu, sdv if sdv > 1e-6 else 1.0]
        if exp._dimless_mass_stats is None:
            LOGGER.info("dimensionless_inputs (memmap) under use_PIDs: no mass column, no mass statistics")
        else:
            LOGGER.info(f"dimensionless_inputs (memmap): log10(m / sqrt(s_hat)) over the massive train particles, mean "
                        f"{exp._dimless_mass_stats[0]:.3f}, std {exp._dimless_mass_stats[1]:.3f}")

    # ---- amplitudes: the target factor, then the shared transform / standardization (frozen or fitted here) ----
    raw, fac, exact, off = {}, {}, {}, {}
    for r in roles:
        for n in names:
            s, k = seg_of[(r, n)], need[(r, n)]
            ix = _sel(need, draw or {}, r, n)
            ev = _ev(ix, s["ev0"])
            a = np.asarray(amp[ev], dtype=np.float64).reshape(-1, 1)
            vb = vb_on and not exp._tree_on_r(n)
            K = O = None
            if vb:   # the cache's row i of a segment is the pool's row i (_build_base), so the sidecars pair by row
                P = s["P"]
                rows = ix if not isinstance(ix, slice) else k
                # the V/B target reads the pool's momenta and PDG ids (U, the Born sidecar): a stub carries neither
                if pool_stub(paths[r][n]) is not None:
                    raise RuntimeError(f"data.memmap: {r}/{n}: a V/B target reads the pool's own rows, and "
                                       f"{paths[r][n]} stands here only as its identity stub: site copy the pool")
                pr = np.asarray(np.load(paths[r][n], mmap_mode="r")[ix if not isinstance(ix, slice) else slice(0, k)])
                assert np.array_equal(pr[:, -1], a[:, 0]), f"data.memmap: {r}/{n}: the cache's |M|^2 is not the pool's"
                a, K, O = exp._one_loop_target(n, paths[r][n], rows, r, pr[:, :P * 4], pr[:, P * 4:-1].astype(int),
                                               a, None, sub)
                del pr
            fm = None
            if fac_on:
                lf = np.zeros(k)
                if phys_on and not exp._vb_pool(n):   # a V/B pool under tree_r is never R-divided (as in memory)
                    lf += np.asarray(logF[ev])
                if logTP is not None:
                    lf += np.asarray(logTP[ev])
                F = np.exp(lf).reshape(a.shape)
                a = a * F   # a is already V/(BK): K enters the stored factor only, as in memory's amp_factor
                # memory's amp_factor, by its own operations: (1/K) x F with K, else ones x F (= F)
                fm = (1.0 / K) * F if K is not None else F
                fac[(r, n)] = fm
            if r != "train":   # the exact float64 truth scored, by memory's operations: raw_amp / amp_factor + offset
                # (experiment.py ev_exact; E28069: the truth taken before the factor differed from memory's on R pools)
                exact[(r, n)] = ((a / fm if fm is not None else a) + (O if O is not None else 0.0)).reshape(-1)
            if sub:
                off[(r, n)] = O.reshape(-1) if O is not None else np.zeros(k)
            raw[(r, n)] = a
    if logTP is not None:
        LOGGER.info(f"target_propagators ON (memmap): {sum(1 for v in tmeta['props'].values() if v)}/{len(names)} "
                    f"processes carry a factor ({sum(tmeta['props'].values())} propagators reach their pole)")
    if fac_on:
        lf = np.concatenate([np.log(fac[("train", n)]).reshape(-1) for n in names])
        LOGGER.info(f"{'target_physics_factor' if phys_on else 'target factor'} ON (memmap): {len(names)} processes, mean log F over the train events "
                    f"{lf.mean():.3g}, 5-95% {np.percentile(lf, 5):.3g} to {np.percentile(lf, 95):.3g}")
        del lf
    amp_min = min(float(np.min(v)) for v in raw.values() if v.size)
    per_dataset = c["per_dataset"]
    amp_trafos, prepd_means, prepd_stds = exp._resolve_amp_preprocessing(
        names, roles, lambda r, n: raw.get((r, n)), lambda: np.concatenate([raw[("train", n)] for n in names], axis=0),
        lambda n: seg_of[("train", n)]["P"], per_dataset,
        c["amp_trafos"], c["amp_trafos_pp"], c["prepd_means"], c["prepd_stds"], global_min=amp_min)
    trafos_pp = exp._amp_trafos_pp

    # ---- per-event arrays in each role's shuffled order (rng seed 42 over train, val, test, as in memory) ----
    rng = np.random.default_rng(seed=42)
    ev_rows, keys, amps, pids, facs, offs, exs, counts = [], [], [], [], [], [], [], {}
    exp._role_perm = {}
    for r in roles:
        rr, kk, aa, pp_, ff, oo = [], [], [], [], [], []
        for n in names:
            i = pidx[n]
            s, k = seg_of[(r, n)], need[(r, n)]
            m = prepd_means[i] if per_dataset else prepd_means[0]
            sd_ = prepd_stds[i] if per_dataset else prepd_stds[0]
            tr = trafos_pp[i] if trafos_pp else amp_trafos
            ap, _, _ = preprocess_amplitude(raw.pop((r, n)), trafos=tr, mean=m, std=sd_)
            aa.append(ap)
            ix = _sel(need, draw or {}, r, n)
            rr.append(s["ev0"] + (np.arange(k, dtype=np.int64) if isinstance(ix, slice) else ix.astype(np.int64)))
            kk.append(np.arange(k, dtype=np.int64))   # the augmentation's index: the event's place in the selection
            pp_.append(np.full(k, i, dtype=np.int32))
            if fac_on:
                ff.append(fac.pop((r, n)).reshape(-1))
            if sub:
                oo.append(off.pop((r, n)))
        perm = rng.permutation(sum(len(x) for x in rr))
        exp._role_perm[r] = perm
        counts[r] = len(perm)
        ev_rows.append(np.concatenate(rr)[perm])
        keys.append(np.concatenate(kk)[perm])
        amps.append(np.concatenate(aa, axis=0)[perm].astype(np.float32))
        pids.append(np.concatenate(pp_)[perm])
        if fac_on:
            facs.append(np.concatenate(ff)[perm])
        if sub:
            offs.append(np.concatenate(oo)[perm])
        if r != "train":
            exs.append(np.concatenate([exact.pop((r, n)) for n in names])[perm])
    ev_rows = np.concatenate(ev_rows)
    keys = np.concatenate(keys) if draw else None   # a prefix's place equals its row in the segment: no array kept
    assert roles[0] == "train", roles   # the exact truth covers the roles after train: indices from counts["train"] on
    exp.all_amp_exact = TailExact(np.concatenate(exs) if exs else np.zeros(0), counts["train"])
    exp.all_amplitudes = np.concatenate(amps, axis=0)
    exp.all_process_ids = np.concatenate(pids)
    exp.all_amp_factor = np.concatenate(facs) if fac_on else None
    exp.all_amp_offset = np.concatenate(offs) if sub else None   # data.target_loop_subtract: added back at evaluation
    del amps, pids, facs

    # ---- order features; the off-shellness columns' statistics over every role (as in memory) ----
    order_rows = np.stack([exp._order_row(i, c["amp_orders"]) for i in range(len(names))]).astype(np.float32)
    F = order_rows.shape[1]
    osh_stats, eps = None, float(cfg.data.get("dimless_offshell_eps", 1e-6))
    src = MmapSource(d, fdir if fdir is not None else d, meta, ev_rows, seed, mom_div, dimless, tok_U, tok_lut,
                     order_rows, None, eps, F)
    src.key_rows = keys
    if str(cfg.model.get("input_asym_regular_target", "none")) == "emission" and exp.all_amp_factor is not None:
        src.logF = np.log(exp.all_amp_factor).astype(np.float32)
    ram_on = bool(cfg.data.get("memmap_in_ram", True))
    if want_offshell:
        src.osh = _open(fdir, "osh")
        if ram_on:
            _to_ram(src)
        n_pdg = src.osh.shape[1]
        step = CHUNK // max(n_pdg, 1)
        mean0, std0 = rows_mean_std(lambda: (src.osh_transformed(ev_rows[i:i + step])
                                             for i in range(0, len(ev_rows), step)))
        mu, sdv = exp._resolve_offshell_stats(lambda: (mean0, std0), n_pdg)
        exp._offshell_stats = [np.asarray(mu).tolist(), np.asarray(sdv).tolist()]
        src.osh_mu, src.osh_sd = np.asarray(mu, np.float64), np.asarray(sdv, np.float64)
        exp._offshell_cols = (F - n_pdg, F)   # the slot's columns of each event's order labels (tools/llm_score.py)
        LOGGER.info(f"offshell_per_event ON (memmap): internal-mass slot ({n_pdg} col) filled per batch with "
                    f"signed-log-standardized (s-M^2) for pdgs {exp._internal_mass_pdgs}")
    if bool(cfg.data.get("alphas_input", False)):
        # one more per-event input column, (ln alpha_s + shift) / scale, after the order row (the off-shellness slot keeps
        # its place) and before dimensionless_inputs' sqrt(s_hat) column
        assert meta["has_alphas"], "data.alphas_input: no pool of the run has a per-event alpha_s (<pool>.alphas.npy)"
        src.alp = _open(d, "alphas")
        src.alp_shift = float(cfg.data.get("alphas_input_shift", 1.994))
        src.alp_scale = float(cfg.data.get("alphas_input_scale", 0.169))
        # every event the run reads needs its own alpha_s (the input the LLM run saw), refused here, not at a later step
        for sg in meta["segs"]:
            ix = _sel(need, draw or {}, sg["role"], sg["name"]) if (sg["role"], sg["name"]) in need else slice(0, 0)
            assert not np.isnan(src.alp[_ev(ix, sg["ev0"])]).any(), \
                f"data.alphas_input: events without a per-event alpha_s in {sg['role']}/{sg['name']}"
        F += 1
        LOGGER.info(f"alphas_input ON (memmap): (ln alpha_s + {src.alp_shift}) / {src.alp_scale} as order column {F - 1}")
    exp._mmap_src = src
    exp.n_order_features = int(F)
    exp.N_events = int(len(ev_rows))
    exp._role_counts = tuple(int(counts[r]) for r in roles)
    exp._mmap_dir = d
    nbytes = _du(d)
    in_ram = ram_on and _to_ram(src)
    if bool(cfg.data.get("memmap_prefetch", True)) and not in_ram:
        # one sequential read of the run's selection (a prefix of every segment; the cache may be deeper): the
        # pages then sit in the page cache (file-backed, shared with the workers, reclaimable), and the shuffled
        # batches do not fault them in one random page at a time
        t1 = time.time()
        maps = {a_: _open(d, a_) for a_ in ("mom", "pdg", "rs", "evp")}
        for sg in meta["segs"]:
            k, P = need[(sg["role"], sg["name"])], sg["P"]
            ix = _sel(need, draw or {}, sg["role"], sg["name"])
            if not isinstance(ix, slice):   # a draw spread over the pool: only the drawn rows' pages, in chunks
                for j in range(0, len(ix), 1 << 16):
                    sub = ix[j:j + (1 << 16)]
                    for a_, rows in (("mom", _pt(sub, sg["p0"], P)), ("pdg", _pt(sub, sg["p0"], P)),
                                     ("rs", _ev(sub, sg["ev0"])), ("evp", _ev(sub, sg["ev0"]))):
                        np.asarray(maps[a_][rows]).sum()
                continue
            for a_, (lo, hi) in (("mom", (sg["p0"], sg["p0"] + k * P)), ("pdg", (sg["p0"], sg["p0"] + k * P)),
                                 ("rs", (sg["ev0"], sg["ev0"] + k)), ("evp", (sg["ev0"], sg["ev0"] + k))):
                step = max(1, (64 << 20) // maps[a_][:1].nbytes) if maps[a_].shape[0] else 1
                for x in range(lo, hi, step):
                    np.asarray(maps[a_][x:min(hi, x + step)]).sum()
        del maps
        LOGGER.info(f"data.memmap: prefetched the run's selection into the page cache in {time.time() - t1:.0f} s")
    _keep_touching(d)
    LOGGER.info(f"data.memmap: {exp.N_events} events of {d} ({nbytes / 1e9:.2f} GB on disk), roles {exp._role_counts}; "
                f"opened in {time.time() - t0:.0f} s (augmentation seed {seed}, momentum scale {mom_div:.6g})")
