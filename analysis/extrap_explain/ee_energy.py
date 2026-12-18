"""extrap_explain step 10 (c) follow-up: why the fine-tunes do not recover e-e+ -> nu_e nubar_e H H's fixed-energy
dsigma reads (2026-12-18). The lead: the fine-tuning events spread over sqrt(s) = 250-6000 GeV (the recipe's mixture
sampler) while the dsigma events sit at 365/500/1000/3000 GeV. The check: on the target's own test pool (same sampler
as its training events), the per-event log ratio r = ln(|M|^2_pred/|M|^2_true) binned in sqrt(s), against the same
quantity on the fixed-energy dsigma events. Own pool near 3000 GeV as far off as the dsigma read: the fine-tune's error
at that energy (few events there); own pool fine there but dsigma off: the two pools differ, not the coverage.

  remote --site S   on S: reads the step 10 (c) npz files ($SCRATCH/zz_s4bft_dsigma/<sweep>/) of every e-e+ cell
                    there, prints one EE_ENERGY line
  draw              local: data/ee_energy.json -> figs/ee_energy (selftest first)
"""
import argparse, json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
T, DS = "v4_epem_hhvevex", "ee4_epem_hhvevex"
EDGES = np.geomspace(250, 6000, 15)   # the recipe's sqrts window, 14 log bins
OUT = os.path.join(HERE, "data", "ee_energy.json")


def stats(r):
    """r: per-event ln ratio -> n, median r, median |r|, ln of the rate ratio ln(mean e^r) (the dsigma totals' ratio
    when the events are unweighted at one energy)"""
    r = np.asarray(r, float)
    if not len(r):
        return {"n": 0}
    return {"n": int(len(r)), "med": float(np.median(r)), "m": float(np.median(np.abs(r))),
            "ln_rate": float(np.log(np.mean(np.exp(r))))}


def sqrts(zd):
    from analysis.common.readers import split_pool
    src = np.load(str(zd["pool"]), mmap_mode="r")
    pr = np.asarray(zd["pool_row"])
    rows = np.asarray(src[np.sort(pr)])[np.argsort(np.argsort(pr))]
    mom = split_pool(rows, (rows.shape[1] - 1) // 5)[0]
    P = mom[:, 0] + mom[:, 1]
    return np.sqrt(np.maximum(P[:, 0] ** 2 - (P[:, 1:] ** 2).sum(1), 0))


def by_energy(sh, r, edges=EDGES):
    i = np.digitize(sh, edges) - 1
    return [stats(r[i == b]) for b in range(len(edges) - 1)]


def read_cell(d):
    own, ds = (dict(np.load(os.path.join(d, n + ".npz"))) for n in (T, DS))
    sh_o, r_o = sqrts(own), np.asarray(own["q"], float) - np.asarray(own["t"], float)
    sh_d, r_d = sqrts(ds), np.asarray(ds["q"], float) - np.asarray(ds["t"], float)
    E = np.unique(np.round(sh_d))
    return {"own_bins": by_energy(sh_o, r_o), "own_all": stats(r_o),
            # own-pool events within 10% of each dsigma energy: the fine-tune's error there on its own sampler
            "own_near": {str(int(e)): stats(r_o[np.abs(sh_o / e - 1) < 0.1]) for e in E},
            "share_near": {str(int(e)): float(np.mean(np.abs(sh_o / e - 1) < 0.1)) for e in E},
            "dsigma": {str(int(e)): stats(r_d[np.round(sh_d) == e]) for e in E}}


def remote(site):
    import siteconf
    import storyline4b as S
    cells = {k: v for k, v in json.load(open(S.FT_CELLS)).items() if v["site"] == site and f"_{T}_" in k}
    out = {}
    for k in sorted(cells):
        try:
            out[k] = read_cell(os.path.join(siteconf.SCRATCH, S.FT_DSIGMA, k))
        except (OSError, KeyError, ValueError) as e:   # listed by name, never dropped
            out[k] = {"error": f"{type(e).__name__}: {e}"}
    print("EE_ENERGY " + json.dumps({"site": site, "edges": EDGES.tolist(), "cells": out}))


def selftest():
    sh = np.array([300, 350, 2600, 2900, 5000.])
    r = np.log([1, 1, 0.5, 0.5, 2])
    b = by_energy(sh, r)
    assert sum(x["n"] for x in b) == 5 and b[np.digitize(2600, EDGES) - 1]["n"] == 2
    s = stats(np.log([0.5, 0.5]))
    assert np.isclose(s["ln_rate"], np.log(0.5)) and np.isclose(s["m"], np.log(2))
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["remote", "selftest"])
    ap.add_argument("--site")
    a = ap.parse_args()
    selftest() if a.cmd == "selftest" else remote(a.site)
