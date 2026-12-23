"""analysis/fg_preproc/compose_cache.py: a cache composed from a parent cache that holds some of the processes,
in another order and with others, is, array by array, the one data_mmap builds from every pool; refused when the parent's
target differs on one process. CPU: .venv-cpu/bin/python tests/test_compose_cache.py"""
import _tmpdir  # noqa: F401
import json
import os
import sys
import tempfile
from types import SimpleNamespace as NS

import numpy as np
from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis/fg_preproc")]
import data_mmap as D  # noqa: E402
import compose_cache as C  # noqa: E402

NAMES, ROLES, NP = ["a", "b", "c", "d"], ["train", "val"], {"a": 4, "b": 6, "c": 5, "d": 7, "x": 5}
PARENT = ["c", "x", "a", "b"]     # x: a process the run leaves out; d is new


class Exp:
    """the experiment's parts the builders call: a boost, a target factor and one mask per process"""
    cfg = OmegaConf.create({"data": {"target_physics_orders": True, "dimensionless_inputs": True, "particle_order": "none"}})
    _internal_mass_pdgs = [23, 6]

    def _boost_com(self, parts, P):
        return parts.reshape(-1, P, 4).astype(np.float32)

    def _physics_logF(self, name, pp, alphas):
        return np.log(np.abs(pp).sum((1, 2))) * NP[name] + alphas

    def _setup_offshell_masks(self, names):
        return [{23: [(np.eye(NP[n])[0] + np.eye(NP[n])[2], 91.0 ** 2)]} for n in names]


def pools(d, rng):
    paths = {r: {} for r in ROLES}
    for r in ROLES:
        for n in NP:
            k, P = (50 if r == "train" else 20), NP[n]
            x = np.hstack([rng.uniform(1, 9, (k, 4 * P)) + 50 * (np.arange(4 * P) % 4 == 0), np.tile(np.arange(1, P + 1), (k, 1)), rng.uniform(1, 2, (k, 1))])
            paths[r][n] = os.path.join(d, f"{n}_{r}.npy")
            np.save(paths[r][n], x)
            np.save(D._alphas_path(paths[r][n]), rng.uniform(.08, .12, k))
    return paths


def build(root, exp, paths, names, base, feat, need):
    kdoc = {"format": 1, "roles": ROLES, "names": names, "pools": {r: [f"{r}{n}" for n in names] for r in ROLES},
            "alphas": {r: [f"al{r}{n}" for n in names] for r in ROLES}, "particle_order": "none"}
    fdoc = {"phys": [1.0, "fg", D._fg_key(exp, names)], "orders_in": [[n] for n in names],
            "offshell": {"pdgs": [23, 6], "sidecars": [n for n in names], "internal_masses": None}}
    d = os.path.join(root, D._hash(kdoc), "depth")
    fd = os.path.join(d, "feat_" + D._hash(fdoc))
    os.makedirs(fd)
    c = {"names": names, "roles": ROLES, "paths": paths}
    meta = base(exp, c, d, need, kdoc)
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    json.dump(feat(exp, c, d, meta, fd, fdoc, True), open(os.path.join(fd, "meta.json"), "w"))
    return d, fd


CARDS = {}                        # {(specs, process): card}; a process's card is 1 unless set


def card(exp, n):
    return CARDS.get((getattr(exp, "_recipe_specs", None), n), 1)


def main():
    D._fg_key = lambda exp, names: "cards:" + ",".join(f"{n}{card(exp, n)}" for n in names)
    C.card, C.parent_specs = card, lambda: "parent"
    exp, t = Exp(), tempfile.mkdtemp()
    paths = pools(t, np.random.default_rng(0))
    full = {(r, n): 50 if r == "train" else 20 for r in ROLES for n in NP}
    need = {k: v - 5 for k, v in full.items()}   # the run reads fewer events than the parent cache holds
    build(f"{t}/parent", exp, paths, PARENT, C.BASE, C.FEAT, full)
    want = build(f"{t}/direct", exp, paths, NAMES, C.BASE, C.FEAT, need)
    C.install(f"{t}/parent")
    shape = list(np.load(paths["train"]["a"]).shape)
    os.remove(paths["train"]["a"])               # an old process's train pool is not on the site: its stub gives the shape
    D.pool_stub = lambda p: {"shape": shape} if not os.path.exists(p) else None
    got = build(f"{t}/composed", exp, paths, NAMES, D._build_base, D._build_features, need)
    for w, g in zip(want, got):
        fs = sorted(f for f in os.listdir(w) if f.endswith(".npy"))
        assert fs == sorted(f for f in os.listdir(g) if f.endswith(".npy")) and fs, (fs, os.listdir(g))
        for f in fs:
            assert np.array_equal(np.load(f"{w}/{f}"), np.load(f"{g}/{f}")), f
        a, b = (json.load(open(f"{x}/meta.json")) for x in (w, g))
        assert a["canary"] == b["canary"] and a.get("segs") == b.get("segs"), w
    same = build(f"{t}/subset", exp, paths, ["a", "b"], D._build_base, D._build_features, need)   # nothing new
    assert len(np.load(f"{same[0]}/amp.npy")) == 2 * (45 + 15) and len(np.load(f"{same[1]}/logF.npy")) == 120
    CARDS[("parent", "b")] = 2                   # the parent's target of b was made with another card
    try:
        build(f"{t}/other", exp, paths, NAMES, D._build_base, D._build_features, need)
    except SystemExit as e:
        assert "no derived inputs" in str(e)
    else:
        raise AssertionError("a parent with another target of b was used")
    print("ok: the composed cache is the directly built one")


if __name__ == "__main__":
    main()
