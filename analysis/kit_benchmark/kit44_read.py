"""kit_benchmark step 44, READ of kit44_design.txt: our setup on the massive antenna (arm "mantenna", F_m/2 in R's place) against step 41's
runs: ours on R ("final") and the two LLoCa + Maitre points, e+e- -> t t~ g, three seeds an arm.

    python3 tools/kit_zoom.py collect --runs analysis/kit_benchmark/data/rerun_final/runs_kit44.json --out analysis/kit_benchmark/data/rerun_final/kit_zoom_kit44.json
    python3 analysis/kit_benchmark/kit44_read.py [--without arm:seed ...]   # a blown-up run left out (tools/kit_curves.py jumps): the label is given with and without it

seed_bars.py's rule on the median |ln(pred/true)|, on <ln^2> (core, whole bulk, every bin of each limit) and on the benchmark's own
scores (kit_result_kit44.json). Along the top the bars are the references' (TOP, fixed before the runs); the deepest bin has to pass them over x in
[0.2, 0.4] ("all") and in [0.25, 0.35] ("band", every event inside the training cut). The label is the design's; bins below 1 - cos theta = 5e-5
are marked (flat): one flat extrapolation, not independent evidence. Last line: one JSON for % claim lines."""
import json, sys
import numpy as np
from kit41_figs import RUNS, SCORES, bench_scores
from kit41_read import SEEDS, TTG
from seed_bars import RF, call, deep, load, rows, stat

TOP = {"factor_1668": 0.0181 * 3.04, "factor_0353": 0.0122 * 4.82}
ARMS = {"final": "final_slim", "mantenna": "final_slim_mantenna", **{a: RUNS[a] for a in TOP}}
FLAT = 5e-5


def label(passes, better, worse):
    """the design's outcomes, in its order; worse: the regions, bins and scores worse than on R"""
    if passes and not worse:
        return "removing the fall suffices"
    if passes:
        return "removing the fall cures the top at a cost elsewhere"
    return "part of it" if better else "the target is not the cause"


def read(drop, show):
    new, old = load(RF + "kit_zoom_kit44.json")[TTG], load(RF + "kit_zoom_kit41.json")[TTG]
    assert not new.get("missing") and not old.get("missing"), "runs not collected"   # collect skips them, which shifts the seeds
    keep = {a: [i for i, s in enumerate(SEEDS) if f"{a}:{s}" not in drop] for a in ARMS}
    out, worse = {}, []
    for key in ("lnmed", "mse"):
        V = {}
        for a in ARMS:
            v = rows(new if a == "mantenna" else old, a, key)
            assert all(len(q if f in ("core", "bulk") else q[1]) == 3 for f, q in v.items()), a
            V[a] = {f: [q[i] for i in keep[a]] if f in ("core", "bulk") else (q[0], q[1][keep[a]]) for f, q in v.items()}
        A = V["mantenna"]
        for b in ("final", *TOP):
            for f in A:
                sa, sb = stat(deep(A[f], f)), stat(deep(V[b][f], f)); c = call(sa, sb)
                out.update({f"{key}.mantenna.{f}": sa, f"{key}.{b}.{f}": sb, f"{key}.mantenna/{b}.{f}": c})
                show(f"CALL  {key:5s} mantenna/{b:12s} {f:15s} {sa['med']:.3g} against {sb['med']:.3g}  R {c['R']:.3g}  bar {c['bar']:.3g}  {c['call']}")
                if b == "final" and c["call"] == "worse":
                    worse.append(f"{key}.{f}")
                if f in ("core", "bulk"):
                    continue
                (x, ya), (xb, yb), n = A[f], V[b][f], {}
                assert np.allclose(x, xb, rtol=1e-3)
                for i, v in enumerate(x):
                    flat = " (flat)" if f == "coll_tg" and v < FLAT else ""
                    q = call(stat(ya[:, i]), stat(yb[:, i]))["call"] + flat
                    n[q] = n.get(q, 0) + 1
                    if b == "final" and q.startswith("worse"):
                        worse.append(f"{key}.{f}@{v:.3g}{flat}")
                out[f"{key}.mantenna/{b}.{f}.bins"] = n
                show(f"BINS  {key:5s} mantenna/{b:12s} {f:15s} {n}")
    T = bench_scores({**load(RF + "kit_result_kit41.json")["runs"], **load(RF + "kit_result_kit44.json")["runs"]}, ARMS)
    for b in ("final", *TOP):
        n = {}
        for k in SCORES:
            for st in T[k]["mantenna"]:
                c = call(*(stat([T[k][a][st][i] for i in keep[a]]) for a in ("mantenna", b)))["call"]
                n[c] = n.get(c, 0) + 1
                if b == "final" and c == "worse":
                    worse.append(f"score.{k}.{st}")
        out[f"scores.mantenna/{b}"] = n
        show(f"SCORES mantenna/{b:12s} {n}")
    band = {a: (new if a == "mantenna" else old)["fams"]["coll_tg"]["band"] for a in ARMS}
    out["band"] = {a: {"lnmed": stat([z["arms"][a][i]["lnmed"][0] for i in keep[a]]),
                       "ratio": stat([np.exp(np.log(10) * (z["arms"][a][i]["pred"][0] - z["truth"][0])) for i in keep[a]])} for a, z in band.items()}
    top = {"all": out["lnmed.mantenna.coll_tg"]["med"], "band": out["band"]["mantenna"]["lnmed"]["med"]}
    out["top"] = {"med": top, "bars": TOP, "passes": {f"{w}.{b}": m <= t for w, m in top.items() for b, t in TOP.items()}}
    out["worse_than_R"], out["dropped"] = worse, sorted(drop)
    out["label"] = label(all(out["top"]["passes"].values()), out["lnmed.mantenna/final.coll_tg"]["call"] == "better", worse)
    show(f"BAND  {({a: round(v['lnmed']['med'], 4) for a, v in out['band'].items()})}")
    show(f"LABEL {'without ' + ' '.join(sorted(drop)) if drop else 'every seed'}: {out['label']}  {out['top']}  worse than on R: {worse}")
    return out


def main(argv=()):
    drop = set(argv[argv.index("--without") + 1:]) if "--without" in argv else set()
    assert drop <= {f"{a}:{s}" for a in ARMS for s in SEEDS}, drop
    out = read(set(), print)
    if drop:
        out["without"] = read(drop, print)
    print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1:])
