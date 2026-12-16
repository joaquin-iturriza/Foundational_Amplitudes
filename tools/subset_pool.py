"""A train pool made of rows of an existing one-loop pool, stored under the recipe entry's own store_tag (plan
loop_transfer_uudd step 33, D844): the rows whose smallest invariant reaches a cut, or a random subset of the same
size, so a parent can be trained on part of a pool's phase space without new generation.

The source is the train pool `--name` of `--src` (a recipe yaml), the output the train pool the same name resolves to
in `--dst` (whose entry carries `store_tag` and the subset's n_train), at the path and recipe id training asks for
(datagen.pool_path / mg.variable_energy_recipe). The selection:
  ymin:C    rows with y = min(min_ij s_ij, min_a 2 p_a.p_g)/s_hat >= C over the final pairs and the gluon-beam pairs
            (analysis/loop_transfer_uudd/pool_coverage.measures y_min, y_ig; rows [beam, beam, q, q~, g]), n_train of
            them drawn without replacement (--seed) when more pass, refused when fewer do
  ymax:C    the complement: rows with y < C (the soft and collinear rows), drawn the same way
  random    n_train rows of the whole pool drawn without replacement (--seed)
Rows keep their source order. Written beside the pool: its .recipe.json (the source's physics block; derived_from
names the source, its recipe id, the selection and the seed, all outside the recipe id) and the Born sidecar
(.born.npy and its identity record, as datagen.finalize_dataset) when the source has one (a tree pool has none), and the source's per-row
.alphas.npy / .aqcdup.npy where present, cut to the same rows. The audit (tools/audit_pools.py) runs after.
    python tools/subset_pool.py --src recipes/A.yaml --dst recipes/B.yaml --name ee_ddg_nlo --select ymin:0.05 [--seed 0]
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis", "loop_transfer_uudd")]
import datagen  # noqa: E402
import mg5_pipeline_final as mg  # noqa: E402


def entry(spec, name):
    import yaml
    doc = yaml.safe_load(open(spec))
    return next(p for p in doc["processes"] if p["name"] == name)


def train_path(spec, name, role="train"):
    e = entry(spec, name)
    datagen.pool_path(name, e["sqrts"][0], e["sqrts"][1], role, spec=spec)   # registers the spec's entries
    rec = mg.variable_energy_recipe(name, float(e["sqrts"][0]), float(e["sqrts"][1]), int(e["n_" + role]),
                                    role=role, seed=42)
    return mg.recipe_output_path(rec, datagen.dest_for_role(role)), rec


def smallest_invariant(rows):
    import pool_coverage as PC
    m = PC.measures(rows)
    return np.minimum(m["y_min"], m["y_ig"])


def select(rows, how, n, seed):
    rng = np.random.default_rng(seed)
    if how == "random":
        ok = np.arange(len(rows))
    else:
        assert how.startswith(("ymin:", "ymax:")), how
        y = smallest_invariant(rows)
        ok = np.flatnonzero(y >= float(how[5:]) if how.startswith("ymin:") else y < float(how[5:]))
        print(f"SUBSET_PASS {len(ok)} of {len(rows)} ({len(ok) / len(rows):.4f}) at {how}", flush=True)
    if n is None:          # every passing row (--all)
        return ok
    if len(ok) < n:
        raise SystemExit(f"{how}: {len(ok)} rows pass, fewer than n_train {n}")
    return np.sort(rng.choice(ok, n, replace=False))


def cut_sidecars(src, out, idx, n):
    """The source's per-row sidecars the audit and training read (mg5_pipeline_final.py:6321), cut to idx; without
    them the subset fails audit_pools' 'no alphas sidecar' (step 33 build FA-jeanzay-775ce14e, 2026-12-09)."""
    for ext in (".alphas.npy", ".aqcdup.npy"):
        f = src[:-len(".npy")] + ext
        if os.path.exists(f):
            x = np.load(f)
            assert len(x) == n, (ext, len(x), n)
            np.save(out[:-len(".npy")] + ext, x[idx])


def require_sidecars(src, side):
    """A source whose recipe says per-event alpha_s but has no .alphas.npy would give a cut without one, refused by the
    audit gate (step 34 build FA-jeanzay-13ca6604: Jean Zay's rand30k predated cut_sidecars, 70fca6873)."""
    if side.get("per_event_alphas") and not os.path.exists(src[:-len(".npy")] + ".alphas.npy"):
        raise SystemExit(f"{src}: per_event_alphas but no .alphas.npy sidecar; rebuild or copy the source's sidecar first")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--select", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--role", default="train", choices=("train", "val"))   # val: the entry's val_store_tag
    ap.add_argument("--all", action="store_true", help="keep every passing row; the entry's n_<role> must equal their count")
    ap.add_argument("--count", action="store_true", help="print SUBSET_PASS for the source and stop")
    a = ap.parse_args()
    src, _ = train_path(a.src, a.name, a.role)
    if a.count:
        select(np.load(src), a.select, 0, a.seed)
        return
    out, rec = train_path(a.dst, a.name, a.role)
    assert rec.get("store_tag"), f"{a.dst}: {a.name} has no {a.role} store tag (the subset would take the catalog pool's path)"
    assert out != src, out
    side = json.load(open(src + ".recipe.json"))
    require_sidecars(src, side)
    data = np.load(src)
    bf = src[:-len(".npy")] + ".born.npy"
    born = np.load(bf) if os.path.exists(bf) else None   # a tree pool (MadEvent lhe_pp) has no Born sidecar
    assert born is None or len(born) == len(data), (len(born), len(data))
    idx = select(data, a.select, None if a.all else int(rec["n_events"]), a.seed)
    if len(idx) != int(rec["n_events"]):
        raise SystemExit(f"--all: {len(idx)} rows pass; set the entry's n_{a.role} to {len(idx)} in {a.dst}")
    tmp = out + ".tmp.npy"
    np.save(tmp, data[idx])
    os.replace(tmp, out)
    if born is not None:
        np.save(out[:-len(".npy")] + ".born.npy", born[idx])
    cut_sidecars(src, out, idx, len(data))
    full = dict(rec)
    full["physics"] = side.get("physics")
    full["effective_seed"] = side.get("effective_seed")
    full["derived_from"] = {"subset_of": os.path.basename(src), "source_recipe_id": side.get("recipe_id"),
                            "select": a.select, "seed": a.seed, "n_source": int(len(data)),
                            "tool": "tools/subset_pool.py"}
    mg.write_recipe(out, full)
    if born is not None:
        from keyed_aug import pool_identity
        with open(out[:-len(".npy")] + ".born.npy.json", "w") as fh:   # after the .recipe.json it reads (finalize_dataset)
            json.dump({"pool_identity": pool_identity(out), "n_rows": int(len(idx))}, fh)
    print(f"SUBSET_DONE {out} rows {len(idx)} from {src}", flush=True)


if __name__ == "__main__":
    main()
