#!/usr/bin/env python3
"""loop_r step 10: which one-loop pools of a recipe can train on V/B and V/B - U on this site.

Per one-loop entry (<entry>_nlo; loop-induced <entry>_loop has no Born and keeps |M|^2) and per pool of it on this
site (colour_born.pools_of's pattern): the Born sidecar and its identity record (experiment._born_of_pool's checks),
the colour-correlated Borns (experiment._cc_born_of_pool), V/B's relative spread (a constant V/B stays on R, D375), and U = loop_factor's terms on the first rows with the
step-10 flags (forward, soft x0 0.7), read with the cc sidecar when there is one. Status per entry:
  U        U != 0 on the rows read          U0       U = 0 identically (no two massless coloured legs)
  needs_cc several colour structures, no cc sidecar (tools/colour_born.py writes it: scripts/job_cc_born.sh)
  no_born  a pool without a Born sidecar or with one computed on another pool
  no_pool  no pool of the entry on this site       loop     loop-induced
    python analysis/loop_r/cat_loop_ready.py recipes/catalog_v4_train.yaml [--rows 64] [--out <json>]
Prints CAT_READY <status> <n> per status, CCB_ENTRIES "<the needs_cc entries>" and CAT_READY_DONE.
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]

from experiment import AmplitudeExperiment as E  # noqa: E402
from loop_factor import loop_factor  # noqa: E402
import datagen  # noqa: E402


def pools_of(entry):
    pat = re.compile(re.escape(entry) + r"_[0-9.]+-[0-9.]+GeV_(train|val|test)[A-Za-z0-9_]*\.npy$")
    return sorted(os.path.join(d, f) for d in dict.fromkeys([datagen.frozen_dir(), datagen.train_cache_dir()])
                  if os.path.isdir(d) for f in os.listdir(d) if pat.match(f))


def iqr(v):
    q25, q75 = np.percentile(v, [25, 75])
    return float(q75 - q25)


def U_of(x, n, cc, legs, **kw):
    parts, P = {}, (x.shape[1] - 1) // 5
    loop_factor(np.asarray(x[:n, :4 * P]), np.asarray(x[:n, 4 * P:-1]).astype(int), cc=cc, cc_legs=legs, parts=parts, **kw)
    return sum(np.broadcast_to(np.asarray(v, np.float64), (n,)) for v in parts.values()) if parts else np.zeros(n)


def entry_status(entry, rows):
    if re.search(r"_loop(_|$)", entry):
        return "loop", {}
    pools = pools_of(entry)
    if not pools:
        return "no_pool", {}
    st, info = "U0", {}
    for p in pools:
        try:
            born = E._born_of_pool(p, rows)[:, 0]
        except AssertionError as e:
            return "no_born", {"pool": os.path.basename(p), "why": str(e)[:200]}
        x = np.load(p, mmap_mode="r")
        n = min(rows, x.shape[0])
        P = (x.shape[1] - 1) // 5
        legs, cc = E._cc_born_of_pool(p, n)
        parts = {}
        try:
            loop_factor(np.asarray(x[:n, :4 * P]), np.asarray(x[:n, 4 * P:-1]).astype(int), soft_x0=0.7, forward=True,
                        cc=cc, cc_legs=legs, parts=parts)
        except ValueError as ex:
            if "several colour structures" not in str(ex):    # loop_factor.py's cc-needed message; any other is a real error
                raise
            return "needs_cc", {"pool": os.path.basename(p)}
        U = sum(np.broadcast_to(np.asarray(v, np.float64), (n,)) for v in parts.values()) if parts else np.zeros(n)
        vb = np.asarray(x[:n, -1], np.float64) / born[:n]
        q16, q50, q84 = np.percentile(vb, [16, 50, 84])
        info[os.path.basename(p)] = {"cc": cc is not None, "U_median": float(np.median(U)),
                                     # (q84-q16)/2 over |median|: a constant V/B (D375) reads ~1e-15
                                     "vb_rel_spread": float((q84 - q16) / 2 / max(abs(q50), 1e-300)),
                                     "terms": sorted(k for k, v in parts.items() if np.any(np.asarray(v) != 0)),
                                     # the target's spread under each U (step 27, design-review FIX 4): IQR of V/B and
                                     # of V/B - U, the median |U|; U_run (as above), forward='channel' with soft on, off
                                     "vb_iqr": iqr(vb), "absU_median": float(np.median(np.abs(U))),
                                     **{f"vbu{t}_iqr": iqr(vb - u) for t, u in (("", U),
                                        ("ch", U_of(x, n, cc, legs, soft_x0=0.7, forward="channel")),
                                        ("chns", U_of(x, n, cc, legs, forward="channel")),
                                        ("amp", U_of(x, n, cc, legs, soft_x0=0.7, forward="amplitude")))},
                                     # step 27 test (iii): |U_amp - U_run| per pool (median, largest)
                                     "dU_amp_run": (lambda d: [float(np.median(d)), float(d.max())])(
                                         np.abs(U_of(x, n, cc, legs, soft_x0=0.7, forward="amplitude") - U))}
        if np.any(U != 0):
            st = "U"
    return st, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recipe")
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--out", default=None)
    ap.add_argument("--read", action="store_true", help="print the entries per status from --out (no pool read)")
    a = ap.parse_args()
    if a.read:
        res = json.load(open(a.out))
        for s in ("U", "U0", "needs_cc", "no_born", "no_pool", "loop"):
            print(f"CAT_READY {s} " + " ".join(n for n, r in res.items() if r["status"] == s))
        # the one-loop pools whose V/B is a constant on every pool read: they stay on R (D375, target_over_born_on_r)
        print("CAT_READY const_vb " + " ".join(n for n, r in res.items() if r["status"] in ("U", "U0") and r["pools"]
              and max(v["vb_rel_spread"] for v in r["pools"].values()) < 1e-8))
        return
    doc = yaml.safe_load(open(a.recipe))
    procs = doc["processes"] if isinstance(doc, dict) else doc
    names = [p["name"] for p in procs if re.search(r"_(nlo|loop)(_|$)", p["name"])]
    res = {n: dict(zip(("status", "pools"), entry_status(n, a.rows))) for n in names}
    for s in ("U", "U0", "needs_cc", "no_born", "no_pool", "loop"):
        print(f"CAT_READY {s} {sum(r['status'] == s for r in res.values())}")
    print('CCB_ENTRIES "' + " ".join(n for n, r in res.items() if r["status"] == "needs_cc") + '"')
    for n, r in res.items():
        if r["status"] in ("no_born", "no_pool"):
            print(f"CAT_READY_BAD {n} {r['status']} {r['pools']}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
    print("CAT_READY_DONE")


if __name__ == "__main__":
    main()
