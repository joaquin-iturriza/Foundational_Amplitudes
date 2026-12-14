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
    cap = caption(d)
    open(f"{HERE}/figs/dtd_level_shape.caption.txt", "w").write(cap + "\n")
    print(cap)


def caption(d):
    """dtd_level_shape's caption, every number read off the plotted per-process level and shape (repo review
    2026-12-14: no hand-written counts, no unsourced cut). Per panel and pool set: the median and the 90% quantile of
    level and shape over the processes, and how many sit right of y = x (level above shape)."""
    def stats(c, dc):
        v = [x[c] for n, x in d.items() if c in x and n.startswith("dc_") == dc]
        L, S = np.abs([e["level"] for e in v]), np.array([e["shape"] for e in v])
        return (f"level median {np.median(L):.3g} (90% quantile {np.quantile(L, 0.9):.3g}), shape median "
                f"{np.median(S):.3g} (90% quantile {np.quantile(S, 0.9):.3g}), {int((L > S).sum())} of {len(v)} right of y = x")
    fl = {(c, dc): sum(1 for n, x in d.items() if c in x and n.startswith("dc_") == dc and abs(x[c]["level"]) < 1e-4)
          for c in ("v4_qn", "dan_qn") for dc in (True, False)}
    n = sum(1 for k in d if k.startswith("dc_"))
    return ("Shape of the error med|Delta - med Delta| against its level |med Delta|, with Delta = "
            "ln(|M|^2_pred/|M|^2_true) per test event (1e4 test events per pool, zero shot), one panel per pretraining: "
            "left the L-GATr slim model trained on our catalogue (catalog v4), right the same model trained on Daniel's "
            "catalogue (quantum-number embedding, seed 42, one pretraining each). Each point is one process: the "
            f"{n} tree processes both catalogues trained (b-free, identical PDG content in and out). \"Daniel's pools\": "
            "that process's test pool from Daniel's catalogue (13 TeV, MadGraph default sampling and run card); \"our "
            "pools\": the same process's test pool from our catalogue (catalog mixture sampling). y=x: the dashed line "
            "where level and shape are equal; a point right of it is dominated by a per-process offset, above it by a "
            "kinematic shape error. The legend sits in the left panel and serves both panels; the left panel's y axis "
            "runs above its data to hold it, so the two panels share the x range but not the y range. |med Delta| below "
            f"1e-4 is drawn at 1e-4 (left: {fl['v4_qn', True]} of Daniel's pools, {fl['v4_qn', False]} of ours; right: "
            f"{fl['dan_qn', True]} of Daniel's pools, {fl['dan_qn', False]} of ours). Left, Daniel's pools: "
            f"{stats('v4_qn', True)}; our pools: {stats('v4_qn', False)}. Right, Daniel's pools: {stats('dan_qn', True)}; "
            f"our pools: {stats('dan_qn', False)}.")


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
