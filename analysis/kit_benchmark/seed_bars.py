"""kit_benchmark step 34: the compared networks' own seed spread and the level/worse calls of sec:kit-final.

    python3 analysis/kit_benchmark/seed_bars.py [data/rerun_final/kit_zoom_seeds34.json]

Per process, arm and region (bulk core, whole bulk, each family's deepest bin: its smallest x, Sudakov its highest
sqrt s): every seed's median |ln ratio|, their median and the bar max/min. Per comparison (slim against the LLoCa +
Maitre factor, same protocol; fine-tune against its from-scratch arm): R = ratio of seed medians, the larger of the two
arms' bars, and the call: better (R < 1/bar), worse (R > bar), else level; a level call whose bar is above 2 is
"not resolved by 3 seeds" (design kit34, READ).
Last line: one JSON summary for % claim lines."""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAIRS = {"ee_uug_me2": [("slimR_A", "factor_A"), ("slimR_B", "factor_B"), ("slim_ft", "slimR_A")],
         "ee_uugg_me2": [("slimR_A", "factor_A"), ("slimR_B", "factor_B")],
         "ee_tt_virt_finite": [("VBU_A", "factor_A"), ("VBU_B", "factor_B"), ("VBU_ft", "VBU_A")]}


def regions(blk, arm):
    """{region: [one value per seed]}"""
    out = {"core": [r["lnmed"] for r in blk["core"]["arms"][arm]], "bulk": [r["lnmed"] for r in blk["bulk"][arm]]}
    for f, F in blk["fams"].items():
        rows = F["all"]["arms"].get(arm)
        if rows:
            i = -1 if f == "sudakov_sqrts" else 0
            out[f] = [float(np.asarray(r["lnmed"], float)[i]) for r in rows]
    return out


def main(path):
    C = json.load(open(path))
    summ = {}
    for p, pairs in PAIRS.items():
        S = summ.setdefault(p, {})
        V = {a: regions(C[p], a) for a in C[p]["bulk"]}
        for a, R in V.items():
            S[a] = {g: {"seeds": v, "med": float(np.median(v)), "bar": float(max(v) / min(v)), "n": len(v)} for g, v in R.items()}
        for a, b in pairs:
            for g in V[a]:
                if g not in V[b]:
                    continue
                A, B = S[a][g], S[b][g]
                r, bar = A["med"] / B["med"], max(A["bar"], B["bar"])
                call = "better" if r < 1 / bar else "worse" if r > bar else "level" if bar <= 2 else "not resolved"
                S.setdefault("vs", {})[f"{a}/{b}.{g}"] = {"R": r, "bar": bar, "call": call}
                print(f"{p:18s} {a:8s}/{b:8s} {g:15s} R {r:9.3g}  bar {bar:6.3g} (n {A['n']},{B['n']})  {call}")
    print(json.dumps(summ))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "analysis/kit_benchmark/data/rerun_final/kit_zoom_seeds34.json"))
