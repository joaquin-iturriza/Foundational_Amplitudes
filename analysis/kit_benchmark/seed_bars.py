"""kit_benchmark step 34: the compared networks' own seed spread and the calls of sec:kit-final (design kit34, READ).

    python3 analysis/kit_benchmark/seed_bars.py [mse]   # mse: the same rule on <ln(pred/true)^2>, added after the data (2026-12-23)

Regions per process and arm: the bulk core, the whole bulk, each family's deepest bin (its smallest x; Sudakov its
highest sqrt s). Per region: every seed's median |ln ratio|, their median, the bar max/min over the arm's seeds.
CALL lines: R = ratio of the two arms' seed medians, bar = the larger of their two bars: better (R < 1/bar), worse
(R > bar), else "inside the bar". The design words the last case two ways (level; not resolved by 3 seeds when the bar
is wide) and gives no cut between them, so it is one label here and the bar is printed beside it.
BINS lines: the same per bin of each family, the bin of largest R (READ 1, "better or level in every bin").
REPRO lines: the reproduction rule, new seed 42 / old seed 42 against the new bar; outside = drift.
factor_B_43_44: the t t~ factor network with hard points without its seed 42, which blew up.
The u u~ g fine-tune's seed 42 is the earlier run (not on CC), read from its own collection.
Last line: one JSON summary for % claim lines."""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "analysis/kit_benchmark/data/")
RF = "rerun_final/"
UUG, UUGG, TT = "ee_uug_me2", "ee_uugg_me2", "ee_tt_virt_finite"
PAIRS = {UUG: [("slimR_A", "factor_A"), ("slimR_B", "factor_B"), ("slim_ft", "slimR_A")],
         UUGG: [("slimR_A", "factor_A"), ("slimR_B", "factor_B")],
         TT: [("VBU_A", "factor_A"), ("VBU_B", "factor_B"), ("VBU_B", "factor_B_43_44"), ("VBU_ft", "VBU_A"), ("VB_A", "factor_A")]}
# the earlier seed-42 run of each arm: (process, arm) -> (collection, its arm key)
OLD = {**{(p, "slimR_A"): (RF + "kit_zoom_final_A.json", "final") for p in (UUG, UUGG)},
       **{(p, "factor_A"): ("kit_zoom.json", "factor") for p in (UUG, UUGG, TT)},
       **{(p, "slimR_B"): (RF + "kit_zoom_final_B.json", "B") for p in (UUG, UUGG)},
       **{(p, "factor_B"): (RF + "kit_zoom_maitre_B.json", "B") for p in (UUG, UUGG)},
       (TT, "factor_B"): (RF + "kit_zoom_maitre_B_tt.json", "B"),
       (TT, "VBU_A"): (RF + "kit_zoom_final_ttvirt_loopr.json", "vb_minus_U"),
       (TT, "VBU_B"): (RF + "kit_zoom_final_ttvirt_loopr_B.json", "B_vbsu")}


def load(f):
    return json.load(open(D + f))


def rows(blk, arm, key="lnmed"):
    """{core, bulk: [per seed]; family: (x, [seeds x bins])} of one arm's median |ln ratio|, or (key "mse") <ln ratio^2>"""
    u = np.log(10) ** 2 if key == "mse" else 1.0   # kit_zoom keeps the MSE of log10
    out = {"core": [r[key] * u for r in blk["core"]["arms"][arm]], "bulk": [r[key] * u for r in blk["bulk"][arm]]}
    for f, F in blk["fams"].items():
        if F["all"]["arms"].get(arm):
            out[f] = (np.asarray(F["all"]["x"], float), np.array([r[key] for r in F["all"]["arms"][arm]], float) * u)
    return out


def deep(v, f):
    return v if f in ("core", "bulk") else [float(s[-1 if f == "sudakov_sqrts" else 0]) for s in v[1]]


def stat(v):
    assert np.isfinite(v).all() and min(v) > 0, v
    return {"seeds": [float(x) for x in v], "med": float(np.median(v)), "bar": float(max(v) / min(v)), "n": len(v)}


def call(a, b):
    r, bar = a["med"] / b["med"], max(a["bar"], b["bar"])
    return {"R": r, "bar": bar, "call": "better" if r < 1 / bar else "worse" if r > bar else "inside the bar"}


def seed_values(key="lnmed"):
    """{process: {arm: rows()}} of every arm: the step-34 seeds, V/B, the factor network without its blown-up seed, and the
    u u~ g fine-tune's seed 42 from its earlier run"""
    C = load(RF + "kit_zoom_seeds34.json")
    V = {p: {a: rows(C[p], a, key) for a in C[p]["bulk"]} for p in PAIRS}
    V[TT]["VB_A"] = rows(load(RF + "kit_zoom_final_ttvirt_vb.json")[TT], "final_vb_lr", key)   # one seed, for READ 3
    # factor_B seed 42 blew up at step ~2050 (tools/kit_curves.py jumps, step 34a): every call is given with and without it
    V[TT]["factor_B_43_44"] = {f: v[1:] if f in ("core", "bulk") else (v[0], v[1][1:]) for f, v in V[TT]["factor_B"].items()}
    ft, o = V[UUG]["slim_ft"], rows(load(RF + "kit_zoom_final_ft_qqg.json")[UUG], "ft_heldout_final", key)
    for f in ft:
        if f in ("core", "bulk"):
            ft[f] = o[f] + ft[f]
        else:
            assert np.allclose(o[f][0], ft[f][0], rtol=1e-3), f
            ft[f] = (ft[f][0], np.vstack([o[f][1], ft[f][1]]))
    return V


def main(key="lnmed"):
    V, summ = seed_values(key), {}
    for p, pairs in PAIRS.items():
        S = summ[p] = {a: {f: stat(deep(v, f)) for f, v in R.items()} for a, R in V[p].items()}
        for a, R in S.items():
            assert all(s["n"] == {"VB_A": 1, "factor_B_43_44": 2}.get(a, 3) for s in R.values()), (p, a)
        S["vs"], S["bins"], S["repro"] = {}, {}, {}
        for a, b in pairs:
            for f in S[a]:
                c = S["vs"][f"{a}/{b}.{f}"] = call(S[a][f], S[b][f])
                print(f"CALL  {p:18s} {a+'/'+b:18s} {f:15s} R {c['R']:9.3g}  bar {c['bar']:6.3g}  (n {S[a][f]['n']},{S[b][f]['n']})  {c['call']}")
                if f in ("core", "bulk"):
                    continue
                (xa, ya), (xb, yb) = V[p][a][f], V[p][b][f]
                assert np.allclose(xa, xb, rtol=1e-3), (p, a, b, f)
                cs = [dict(call(stat(ya[:, i]), stat(yb[:, i])), x=float(xa[i])) for i in range(len(xa))]
                w = max(cs, key=lambda q: q["R"])
                n = {k: sum(q["call"] == k for q in cs) for k in ("better", "inside the bar", "worse")}
                S["bins"][f"{a}/{b}.{f}"] = {**w, "n": n}
                print(f"BINS  {p:18s} {a+'/'+b:18s} {f:15s} largest R {w['R']:.3g} at {w['x']:.3g} (bar {w['bar']:.3g}, {w['call']}); bins {n}")
        for (q, a), (f0, k) in OLD.items():
            if q != p:
                continue
            old = rows(load(f0)[p], k, key)
            for f in S[a]:
                assert len(deep(old[f], f) if f not in ("core", "bulk") else old[f]) == 1, (p, a, f)
                r, bar = S[a][f]["seeds"][0] / deep(old[f], f)[0], S[a][f]["bar"]
                d = not 1 / bar <= r <= bar
                S["repro"][f"{a}.{f}"] = {"ratio": r, "bar": bar, "drift": d, "old": deep(old[f], f)[0]}
                print(f"REPRO {p:18s} {a:18s} {f:15s} new/old seed 42 {r:7.4g}  bar {bar:7.4g}  {'DRIFT' if d else 'ok'}")
    print(json.dumps(summ))


if __name__ == "__main__":
    main(*sys.argv[1:])
