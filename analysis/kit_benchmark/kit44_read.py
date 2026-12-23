"""kit_benchmark step 44, READ of kit44_design.txt: our setup on the massive antenna (arm "mantenna", F_m/2 in R's place) against step 41's
runs: ours on R ("final") and the two LLoCa + Maitre points, e+e- -> t t~ g, three seeds an arm.

    python3 tools/kit_zoom.py collect --runs analysis/kit_benchmark/data/rerun_final/runs_kit44.json --out analysis/kit_benchmark/data/rerun_final/kit_zoom_kit44.json
    python3 analysis/kit_benchmark/kit44_read.py   # after tools/kit_curves.py jumps

seed_bars.py's rule on the median |ln(pred/true)| and on <ln^2>, core, whole bulk, every bin of each limit. Along the top the bars are the
references' (TOP, fixed before the runs). The label is the design's; bins below 1 - cos theta = 5e-5 are counted apart (one flat
extrapolation). Last line: one JSON for % claim lines."""
import json
import numpy as np
from kit41_read import TTG
from seed_bars import RF, call, deep, load, rows, stat

TOP = {"factor_1668": 0.0181 * 3.04, "factor_0353": 0.0122 * 4.82}
FLAT = 5e-5


def label(passes, better, worse):
    """the design's outcomes, in its order; worse: the regions and bins worse than on R"""
    if passes and not worse:
        return "removing the fall suffices"
    if passes:
        return "removing the fall cures the top at a cost elsewhere"
    return "part of it" if better else "the target is not the cause"


def main():
    new, old = load(RF + "kit_zoom_kit44.json")[TTG], load(RF + "kit_zoom_kit41.json")[TTG]
    assert not new.get("missing"), "runs not collected"
    out, worse = {}, []
    for key in ("lnmed", "mse"):
        A = rows(new, "mantenna", key)
        for b in ("final", *TOP):
            B = rows(old, b, key)
            for f in A:
                sa, sb = stat(deep(A[f], f)), stat(deep(B[f], f)); c = call(sa, sb)
                assert sa["n"] == sb["n"] == 3, (b, f)
                out.update({f"{key}.mantenna.{f}": sa, f"{key}.{b}.{f}": sb, f"{key}.mantenna/{b}.{f}": c})
                print(f"CALL  {key:5s} mantenna/{b:12s} {f:15s} {sa['med']:.3g} against {sb['med']:.3g}  R {c['R']:.3g}  bar {c['bar']:.3g}  {c['call']}")
                if b == "final" and c["call"] == "worse":
                    worse.append(f"{key}.{f}")
                if f in ("core", "bulk"):
                    continue
                (x, ya), (xb, yb), n = A[f], B[f], {}
                assert np.allclose(x, xb, rtol=1e-3)
                for i, v in enumerate(x):
                    q = call(stat(ya[:, i]), stat(yb[:, i]))["call"] + (" (flat)" if f == "coll_tg" and v < FLAT else "")
                    n[q] = n.get(q, 0) + 1
                    if b == "final" and q.startswith("worse"):
                        worse.append(f"{key}.{f}@{v:.3g}")
                out[f"{key}.mantenna/{b}.{f}.bins"] = n
                print(f"BINS  {key:5s} mantenna/{b:12s} {f:15s} {n}")
    top = out["lnmed.mantenna.coll_tg"]["med"]
    q = {a: stat([np.exp(np.log(10) * (r["pred"][0] - z["truth"][0])) for r in z["arms"][a]]) for z, a in
         ((d["fams"]["coll_tg"]["band"], a) for d, a in ((new, "mantenna"), (old, "final"), *((old, b) for b in TOP)))}
    out["band_ratio"] = q   # x in [0.25, 0.35], every event inside the training cut: prediction over truth in the deepest bin
    out["top"] = {"med": top, "bars": TOP, "passes": {b: top <= t for b, t in TOP.items()}}
    out["worse_than_R"] = worse
    out["label"] = label(all(out["top"]["passes"].values()), out["lnmed.mantenna/final.coll_tg"]["call"] == "better", worse)
    print("LABEL", out["label"], out["top"], "worse than on R:", worse)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
