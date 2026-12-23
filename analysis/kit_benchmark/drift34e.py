"""kit_benchmark step 34e: what differs between LLoCa + Maitre factor's old seed-42 runs and the step-34 seeds.

    python3 analysis/kit_benchmark/drift34e.py [<collection json of the loop-line run> [<its curves json, kit_curves.py runs>]]   (both relative to data/)

OFFSET lines, bulk core: median |ln(pred/true)|, the signed median of ln(pred/true) (a constant offset of the network)
and the rms about it, sqrt(mean ln^2 - 2 m <ln> + m^2) with <ln> taken as the median m (kit_zoom keeps no mean).
START lines: validation mu MSE of the same seed (42) at the first evaluations, new over old: equal inputs and code give
1 until round-off is amplified. With the loop-line run's curves, a START line of it over the old t t~ run, steps 36, 72."""
import json, math, sys
from seed_bars import RF, TT, UUG, UUGG, load

CUR = {UUG: "kit_curves_hpo_arms.json", UUGG: "kit_curves_hpo_uugg.json", TT: "kit_curves_hpo_arms.json"}


def offset(tag, r, S):
    m = r["med"] * math.log(10)
    v = r["mse"] * math.log(10) ** 2 - m * m
    print(f"OFFSET {tag:32s} median|ln| {r['lnmed']:.3g}  signed median {m:+.3g} ({abs(m) / r['lnmed']:.2f} of it)  rms about it {math.sqrt(v):.3g}")
    S[tag] = {"offset": m, "rms": math.sqrt(v), "med": r["lnmed"]}


def main():
    old, new = load("kit_zoom.json"), load(RF + "kit_zoom_seeds34.json")
    extra = load(sys.argv[1]) if len(sys.argv) > 1 else {}
    C = load(RF + "kit_curves_seeds34.json")
    S = {}
    for p in (TT, UUG, UUGG):
        offset(f"{p} old 42", old[p]["core"]["arms"]["factor"][0], S)
        for s, r in zip((42, 43, 44), new[p]["core"]["arms"]["factor_A"]):
            offset(f"{p} new {s}", r, S)
        for a, rs in extra.get(p, {}).get("core", {}).get("arms", {}).items():
            for r in rs:
                offset(f"{p} {a}", r, S)
        o = load(CUR[p])[f"kit_A_{p}_n100000_t1831_hpo_asym_cont"]["val"]
        n = C[f"kit_A_{p}_n100000_t1831_hpo_asym_cont_seeds_seed42"]["val"]
        print(f"START  {p:32s} new/old - 1 of the seed-42 validation MSE at steps 36, 72, 108, 1800: "
              + ", ".join(f"{n[i] / o[i] - 1:+.2g}" for i in (0, 1, 2, 49)))
        S[f"start {p} new 42"] = {"off_36_percent": 100 * (n[0] / o[0] - 1)}
    if len(sys.argv) > 2:
        o = load(CUR[TT])[f"kit_A_{TT}_n100000_t1831_hpo_asym_cont"]["val"]
        (name, c), = load(sys.argv[2]).items()
        print(f"START  {name} over old seed 42, - 1, at steps 36, 72: " + ", ".join(f"{c['val'][i] / o[i] - 1:+.3g}" for i in (0, 1)))
        S["start"] = {"off_36_percent": 100 * (c["val"][0] / o[0] - 1), "ratio_72": c["val"][1] / o[1]}

    print(json.dumps({k.replace(" ", "_"): v for k, v in S.items()}))   # for % claim lines


if __name__ == "__main__":
    main()
