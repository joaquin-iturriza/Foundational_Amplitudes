"""kit_benchmark step 41, READ a and b of kit41_design.txt: e+e- -> t t~ g at the final setup and the u u~ g g fine-tune.

    python3 tools/kit_zoom.py collect --runs analysis/kit_benchmark/data/rerun_final/runs_kit41.json --out analysis/kit_benchmark/data/rerun_final/kit_zoom_kit41.json
    python3 analysis/kit_benchmark/kit41_read.py [mse] [--without arm:seed ...]   # a blown-up run left out (tools/kit_curves.py jumps); the call is given with and without it

seed_bars.py's rule and lines (CALL, BINS, REPRO), then the counts over bins; "inside the bar" is the design's "not separated by the
seeds". The benchmark's own scores (the design's last measure) are read from each run's kit_result.json by final_scalars.py, not here. ONE lines: ratio to LLoCa + Maitre's single u u~ g g fine-tune, no call. Last line: one JSON for % claim lines."""
import json, sys
import numpy as np
from seed_bars import RF, UUGG, call, deep, load, rows, stat

TTG = "fa_ee_ttg_me2"


SEEDS = (42, 43, 44)


def values(key, drop):
    """({process: {arm: rows()}} without the dropped seeds, the same with every seed)"""
    C, S = load(RF + "kit_zoom_kit41.json"), load(RF + "kit_zoom_seeds34.json")
    assert not any(C[p].get("missing") for p in (TTG, UUGG)), "runs not collected"   # collect skips them, which shifts the seeds
    V = {TTG: {a: rows(C[TTG], a, key) for a in ("final", "factor_1668", "factor_0353")},
         UUGG: {"slim_ft": rows(C[UUGG], "slim_ft", key), "slimR_A": rows(S[UUGG], "slimR_A", key)}}
    assert all((len(v) if f in ("core", "bulk") else len(v[1])) == 3 for q in V.values() for R in q.values() for f, v in R.items()), "an arm without its three seeds"
    out = {tuple(q.split(":")) for q in drop}   # (arm, seed)
    assert all(any(a in q for q in V.values()) and int(s) in SEEDS for a, s in out), drop
    K = {a: [i for i, s in enumerate(SEEDS) if (a, str(s)) not in out] for q in V.values() for a in q}
    cut = lambda v, f, k: [v[i] for i in k] if f in ("core", "bulk") else (v[0], v[1][k])
    return {p: {a: {f: cut(v, f, K[a]) for f, v in R.items()} for a, R in q.items()} for p, q in V.items()}, V


def main(argv):
    key = "mse" if "mse" in argv else "lnmed"
    (V, full), out = values(key, argv[argv.index("--without") + 1:] if "--without" in argv else []), {}
    for p, a, b in ((TTG, "final", "factor_1668"), (TTG, "final", "factor_0353"), (UUGG, "slim_ft", "slimR_A")):
        A, B, n = V[p][a], V[p][b], {}
        for f in A:
            sa, sb = stat(deep(A[f], f)), stat(deep(B[f], f)); c = call(sa, sb)
            out.update({f"{a}.{f}" if p == TTG else f"{p}.{a}.{f}": sa, f"{b}.{f}" if p == TTG else f"{p}.{b}.{f}": sb, f"{a}/{b}.{f}": c})
            print(f"CALL  {p:14s} {a}/{b:12s} {f:15s} {sa['med']:.3g} against {sb['med']:.3g}  R {c['R']:.3g}  bar {c['bar']:.3g}  (n {sa['n']},{sb['n']})  {c['call']}")
            if f not in ("core", "bulk"):
                (xa, ya), (xb, yb) = A[f], B[f]
                assert np.allclose(xa, xb, rtol=1e-3), (p, a, b, f)
                for i, x in enumerate(xa):
                    q = call(stat(ya[:, i]), stat(yb[:, i])); n[q["call"]] = n.get(q["call"], 0) + 1
                    if q["call"] == "worse":
                        print(f"WORSE {p:14s} {a}/{b:12s} {f:15s} x {x:.3g}  R {q['R']:.3g}  bar {q['bar']:.3g}")
        out[f"{a}/{b}.bins"] = n
        print(f"BINS  {p:14s} {a}/{b:12s} {n}")
    for p, a, f0, k in ((TTG, "factor_1668", "kit_zoom.json", "factor"), (UUGG, "slim_ft", RF + "kit_zoom_final_ft_qqg.json", "ft_heldout_final")):
        old = rows(load(f0)[p], k, key)
        for f, v in V[p][a].items():
            r, bar = deep(full[p][a][f], f)[0] / deep(old[f], f)[0], stat(deep(v, f))["bar"]   # seed 42 even when left out of the calls; the kept seeds' bar
            out[f"repro.{a}.{f}"] = {"ratio": r, "bar": bar, "drift": not 1 / bar <= r <= bar}
            print(f"REPRO {p:14s} {a:12s} {f:15s} new/old seed 42 {r:.4g}  bar {bar:.4g}  {'ok' if 1 / bar <= r <= bar else 'DRIFT'}")
    m = rows(load(RF + "kit_zoom_refs_maitre.json")[UUGG], "ft_heldout_maitre", key)
    for f, v in V[UUGG]["slim_ft"].items():
        out[f"slim_ft/maitre_ft.{f}"] = r = stat(deep(v, f))["med"] / deep(m[f], f)[0]
        print(f"ONE   {UUGG:14s} slim_ft / LLoCa + Maitre fine-tune (one run) {f:15s} {r:.3g}")
    print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1:])
