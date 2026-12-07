"""preproc_settle step 34 (arm A, Joaquin 2026-12-07 "Please check what's wrong with the z+ng lr scan"): do the
identity reruns of the Z+1g L-GATr slim search's split pair (same config, seed 42) reproduce the originals?

Reads data/kit_curves_zng123_search.json (originals, tools/kit_curves.py sweep) and data/kit_curves_zng1_rerun.json
(`tools/kit_curves.py sweep --out ... jeanzay:zng1_slim_rerun_identity`), prints per pair the largest relative
difference of the validation and training mu-MSE curves (200 points each) and the best val_loss, and draws
figs/zng_rerun_identity: validation mu-MSE against step, originals solid, reruns dashed on top."""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PAIRS = [("FA-jeanzay-600e42c4", "FA-jeanzay-ad867811"), ("FA-jeanzay-bbff8628", "FA-jeanzay-2bf0a8d3")]
COLS = ["vermillion", "blue"]


def main():
    orig = json.load(open(os.path.join(HERE, "data", "kit_curves_zng123_search.json")))["zng1_slim_lr_search"]["trials"]
    rer = json.load(open(os.path.join(HERE, "data", "kit_curves_zng1_rerun.json")))["zng1_slim_rerun_identity"]["trials"]
    hp_of = {t["rid"]: t["hp_idx"] for t in json.load(open(os.path.join(
        ROOT, "sweeps_local", "zng1_slim_lr_search", "driver_state.json")))["trials"].values()}
    hp = lambda t: int(t["file"][2:6])
    recs, arms = [], {}
    for j, (o_rid, r_rid) in enumerate(PAIRS):
        o = next(t for t in orig if hp(t) == hp_of[o_rid])
        r = next(t for t in rer if hp(t) == hp_of[o_rid])
        rel = lambda a, b: max(abs(x - y) / abs(x) for x, y in zip(a, b) if x and y is not None)
        assert len(o["val"]) == len(r["val"])
        lr = o["hp"]["training.lr"]
        print(f"{o_rid} -> {r_rid}  lr {lr}  best val {o['val_loss']:.6g} -> {r['val_loss']:.6g} "
              f"(step {o['best_step']} -> {r['best_step']})  max rel diff val {rel(o['val'], r['val']):.3g} "
              f"train {rel(o['train'], r['train']):.3g}  ({len(o['val'])} points)")
        e = int(math.floor(math.log10(lr)))
        lab = rf"$\eta_{{\max}}={lr / 10 ** e:.3f}\times10^{{{e}}}$"
        for k, (t, name, line, lw, z) in enumerate([(o, "first run", "-", 3.0, 2), (r, "rerun", "--", 1.2, 3)]):
            arm = f"{j}_{k}"
            arms[arm] = {"label": f"{lab}, {name}", "color": COLS[j], "marker": None, "line": line, "lw": lw,
                         "zorder": z}
            recs += [{"panel": 0, "arm": arm, "x": x, "y": y} for x, y in zip(t["steps"], t["val"]) if y is not None]
    spec = {"kind": "panels", "out": "analysis/preproc_settle/figs/zng_rerun_identity", "records": recs, "arms": arms,
            "panels": [{"label": r"$q\bar q\to Z+1g$, L-GATr slim"}], "ncols": 1, "legend": "lower left",
            "panel_loc": "upper right", "yscale": "log", "xlabel": "training step",
            "ylabel": r"$\langle\ln^2(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})\rangle/\sigma^2_{\ln R}$"}
    path = os.path.join(HERE, "data", "zng_rerun_identity.spec.json")
    json.dump(spec, open(path, "w"), indent=1)
    os.system(f"{sys.executable} {os.path.join(ROOT, 'tools', 'plot.py')} {path}")


if __name__ == "__main__":
    main()
