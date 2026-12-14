#!/usr/bin/env python3
"""Why catalog_v4 pretrainings read some of Daniel's 13 TeV pools of processes both catalogues trained at m ~ 1
(catalog_case step 4, 2026-12-14): per probe of the DTD and DT reads, the per-event Delta = q - t
(log|M|^2 pred - true) split into its level med(Delta) and its shape med|Delta - med(Delta)|; a level that carries m
points at a normalisation (couplings, coupling orders, alpha_s), a shape at kinematics (cuts, phase space). Beside it
the pool's per-event alpha_s sidecar (median, spread) for the DTD pool and its catalog_v4 twin.

    python analysis/catalog_case/dtd_bias.py --reads v4_qn=DIR --reads dan_qn=DIR   (a CPU job on the site)
Output: $SCRATCH/dtd_bias.json (bring home to data/dtd_bias.json)."""
import argparse, glob, json, os, sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)


def alphas(name):
    import siteconf
    f = sorted(glob.glob(os.path.join(siteconf.DATA_DIR, f"{name}_*_test_*alphas.npy")))
    if not f:
        return None
    a = np.load(f[0])
    return {"median": float(np.median(a)), "q05": float(np.quantile(a, 0.05)), "q95": float(np.quantile(a, 0.95))}


def split(d):
    return {"m": float(np.median(np.abs(d))), "level": float(np.median(d)), "shape": float(np.median(np.abs(d - np.median(d))))}


def draw(path):
    """figs/dtd_level_shape: per process, the shape med|Delta - med(Delta)| against the level |med(Delta)|, one panel per
    pretraining, one colour per pool set (Daniel's 13 TeV pools, our catalog_v4 pools of the same processes)."""
    from tools.plot import draw as pdraw
    d = json.load(open(path))
    X = r"$|\mathrm{med}\,\Delta|$, $\Delta=\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})$"
    r = [{"panel": i, "arm": "dc" if n.startswith("dc_") else "v4", "x": max(abs(v[c]["level"]), 1e-4), "y": v[c]["shape"]}
         for i, c in enumerate(("v4_qn", "dan_qn")) for n, v in d.items() if c in v]   # |level| floored at 1e-4 for the log axis
    pdraw({"kind": "diag", "out": f"{HERE}/figs/dtd_level_shape", "records": r, "diag_label": "$y=x$",
           "arms": {"dc": {"label": "Daniel's pools", "color": "vermillion", "marker": "o"},
                    "v4": {"label": "our pools", "color": "blue", "marker": "s", "open": True}},
           # the panel names the training catalogue (as interp_read.py names it; check_caption refuses catalog_v4 on a figure); labels lower right and legend upper left: the upper-left label collided
           # with the low-level points and opened the shared range to 1e-14 (cold read 2026-12-14: empty decades)
           "panels": [{"label": "trained on our catalogue", "loc": "lower right"},
                      {"label": "trained on Daniel's catalogue", "loc": "lower right"}], "xscale": "log", "yscale": "log",
           "xlabel": X, "ylabel": r"$\mathrm{med}\,|\Delta-\mathrm{med}\,\Delta|$", "legend": "upper left"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reads", action="append", default=[], metavar="CELL=DIR")
    ap.add_argument("--draw", help="data/dtd_bias.json: draw figs/dtd_level_shape")
    a = ap.parse_args()
    if a.draw:
        return draw(a.draw)
    dt = [e["name"] for e in yaml.safe_load(open(f"{ROOT}/recipes/catalog_v4_heldout_DT.yaml"))["processes"]]
    dtd = [e["name"] for e in yaml.safe_load(open(f"{ROOT}/recipes/catalog_v4_heldout_DTD.yaml"))["processes"]]
    assert len(dt) == len(dtd) == 125
    out = {}
    for kv in a.reads:
        c, d = kv.split("=", 1)
        for ax, names in (("DTD", dtd), ("DT", dt)):
            for n in names:
                f = os.path.join(d, ax, n + ".npz")
                if os.path.exists(f):
                    with np.load(f) as z:
                        out.setdefault(n, {})[c] = split(z["q"].astype(float) - z["t"].astype(float))
    for n, twin in zip(dtd, dt):   # the two recipes list the same processes in the same order (dt_floor_recipe.py)
        out.setdefault(n, {})["alphas"] = alphas(n)
        out.setdefault(twin, {})["alphas"] = alphas(twin)
        out[n]["twin"] = twin
    import siteconf
    dst = os.path.join(siteconf.SCRATCH, "dtd_bias.json")
    json.dump(out, open(dst, "w"), indent=1)
    print("wrote", dst)


if __name__ == "__main__":
    main()
