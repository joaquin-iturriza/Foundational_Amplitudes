#!/usr/bin/env python3
"""extrap_explain steps 9-10 (storyline 4b, fine-tuned half): readout of the 714 s4bft_ sweeps' best trials (design
2026-12-14, plan.yaml extrap_explain step 9 'measure'/'outcome'; step 10 extends part (a) to every probe of step 2's
two families, 19 + 19 targets, so its resolution is counted in targets).

m per cell = median |ln|M|^2_pred - ln|M|^2_true| on the target's 1e4 test events (D636) at the sweep's best trial
(lowest val_loss_no_reg) after its sigma stage, read on its site by storyline4b.py ft_remote
(data/s4bft_m_ccin2p3.json, data/s4bft_m_jeanzay.json).
(a) per family and comparison (ablation_read.COMPARE, and the best QN-side arm against the best pID-side arm): D = median
    over the family's (target, D) cells of log10(m_a/m_b), its 95% interval from a bootstrap that resamples targets
    (each with its three D cells, so the resolution is counted in targets); WORSE / BETTER when the interval widened
    by the seed band log10(1.44) = 0.158 on each side clears 0, else LEVEL. Per D descriptive (the same D, n = 19).
(b) on the five drawn targets: data saving of each fine-tune against its own side's scratch arm, D_scratch/D, where
    the scratch curve (log m against log D, linear between D = 10, 100, 1000) reaches the fine-tune's m; a lower bound
    > 1000/D when scratch at 1000 is still above it; a saving is called only where m_scratch/m_ft > 1.44 at that D.

    python analysis/extrap_explain/s4bft_read.py          # -> data/s4bft_read.json, figs/s4bft_*
    python analysis/extrap_explain/s4bft_read.py selftest
"""
import json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import storyline4b as S  # noqa: E402

A = S.A
DATA = os.path.join(HERE, "data")
DS = (10, 100, 1000)
K2D = {"2": 10, "4": 100, "6": 1000}
BAND = float(np.log10(1.44))   # the largest measured fine-tune seed band (results.tex par:uuddg-split, l.11810)
NAME = re.compile(r"s4bft_(.+?)_((?:v4|dc)_.+)_d(\d)_t\d+$")
QN_SIDE, PID_SIDE = ("qn", "no_BL", "no_BL_spin"), ("pid", "species", "species_mass")
SCRATCH = {"scr_qn": QN_SIDE, "scr_pid": PID_SIDE}


def load():
    """{arm: {target: {D: m}}} from both sites' reads; every cell of data/s4bft_cells.json must be read"""
    cells = json.load(open(S.FT_CELLS))
    m = {}
    for site in ("ccin2p3", "jeanzay"):
        m.update(json.load(open(os.path.join(DATA, f"s4bft_m_{site}.json"))))
    miss = sorted(set(cells) - set(m)) + sorted(k for k, v in m.items() if "m" not in v)
    assert not miss, f"cells without m: {miss[:5]} ({len(miss)})"
    out, sha = {}, {}
    for k, v in m.items():
        arm, tgt, d = NAME.match(k).groups()
        out.setdefault(arm, {}).setdefault(tgt, {})[K2D[d]] = v["m"]
        sha.setdefault((tgt, d), set()).add(v["pool_row_sha"])
    # every comparison pairs cells of one (target, D): the same test rows in the same order across its arms (the rows
    # differ between D, so a curve across D is not paired event by event)
    bad = {t: len(s) for t, s in sha.items() if len(s) != 1}
    assert not bad, f"cells of one (target, D) read on different test rows: {bad}"
    return out


def boot_targets(x, rng, n=10000):
    """x: (targets, D) log10 ratios; 95% interval of the median over cells, targets resampled with their D cells"""
    i = rng.integers(0, len(x), (n, len(x)))
    return [float(v) for v in np.percentile(np.median(x[i].reshape(n, -1), axis=1), [2.5, 97.5])]


def compare(m, a, b, tgts, rng):
    x = np.array([[np.log10(m[a][t][d] / m[b][t][d]) for d in DS] for t in tgts])
    lo, hi = boot_targets(x, rng)
    v = "WORSE" if lo - BAND > 0 else "BETTER" if hi + BAND < 0 else "LEVEL"
    return {"n_targets": len(tgts), "D": float(np.median(x)), "ci95": [lo, hi], "verdict": v,
            "per_D": {str(d): float(np.median(x[:, j])) for j, d in enumerate(DS)}}


def saving(ms, mf, d):
    """D_scratch/D for a fine-tune of m mf at d against scratch {D: m}: ('=', f), ('>', f) a lower bound, ('<', f) an
    upper bound (scratch at 10 already below mf), None when m_scratch/m_ft at d is within the band"""
    if ms[d] / mf <= 1.44:
        return None
    if mf < ms[DS[-1]]:
        return (">", DS[-1] / d)
    if mf > ms[DS[0]]:
        return ("<", DS[0] / d)
    y, lm = np.log10(mf), [np.log10(ms[x]) for x in DS]
    for (x0, y0), (x1, y1) in zip(zip(DS, lm), zip(DS[1:], lm[1:])):   # the first segment that crosses mf
        if min(y0, y1) <= y <= max(y0, y1) and y0 != y1:
            return ("=", float(10 ** (np.log10(x0) + (y - y0) / (y1 - y0) * (np.log10(x1) - np.log10(x0))) / d))
    return ("=", float(DS[int(np.argmin([abs(v - y) for v in lm]))] / d))   # a flat segment at mf


def analyse(m, fam_of, rng=None):
    rng = rng or np.random.default_rng(0)
    res = {"a": {}, "b": {}, "band": BAND}
    for f in ("tth", "multih"):
        tg = sorted(t for t in m["qn"] if fam_of.get(t) == f)
        assert all(set(m[a]) >= set(tg) and all(set(m[a][t]) == set(DS) for t in tg) for a in QN_SIDE + PID_SIDE), f
        med = {a: float(np.median([m[a][t][d] for t in tg for d in DS])) for a in QN_SIDE + PID_SIDE}
        bq, bp = min(QN_SIDE, key=med.get), min(PID_SIDE, key=med.get)
        res["a"][f] = {"targets": tg, "median_m": med,
                       "compare": {f"{a}/{b}": compare(m, a, b, tg, rng) for a, b in A.COMPARE[:6] + [(bq, bp)]},
                       "best_qn_vs_best_pid": f"{bq}/{bp}"}
    for t in sorted(m["scr_qn"]):
        res["b"][t] = {}
        for s, side in SCRATCH.items():
            for a in side:
                res["b"][t][a] = {str(d): {"m_ft": m[a][t][d], "m_scr": m[s][t][d], "ratio": m[s][t][d] / m[a][t][d],
                                           "saving": saving(m[s][t], m[a][t][d], d)} for d in DS}
    return res


def draw(m, res, zs):
    from tools.plot import draw as pdraw
    from interp_read import YL
    figs = os.path.join(HERE, "figs")
    st = {a: dict(A.ARMS[a]) for a in QN_SIDE + PID_SIDE}
    st["no_BL"]["line"] = "--"; st["species_mass"]["color"] = "grey"   # as storyline4b's figures (cold reads 2026-12-14/15)
    order = sorted(res["a"], key=lambda f: res["a"][f]["median_m"]["qn"])   # best to worst
    groups, recs = [], []
    for f in order:
        tg = res["a"][f]["targets"]
        for d in (0,) + DS:   # 0: zero shot, step 2's read of the same parents on the same test events
            groups.append(f"{S.FAMILIES[f]}, " + ("zero shot" if d == 0 else f"$D={d}$"))
            recs += [{"arm": a, "group": len(groups) - 1, "y": (zs[f][a][t][0] if d == 0 else m[a][t][d])} for a in st for t in tg]
    for tag, grp in S.ARM_SPLIT.items():
        pdraw({"kind": "box", "out": f"{figs}/s4bft_box{tag}", "records": [r for r in recs if r["arm"] in grp],
               "arms": {a: st[a] for a in grp}, "groups": groups, "xscale": "log", "xlabel": YL,
               "legend": "upper right", "row_in": 0.45})


def selftest():
    ms = {10: 1.0, 100: 0.1, 1000: 0.01}
    assert saving(ms, 0.1, 10) == ("=", 10.0)
    assert saving(ms, 0.001, 100) == (">", 10.0)
    assert saving(ms, 0.95, 10) is None
    assert saving(ms, 0.01 ** 0.5 * 0.1 ** 0.5, 10)[0] == "="   # between grid points, log-linear
    rng = np.random.default_rng(1)
    m = {a: {f"v4_t{i}": {d: 1.0 * (2 if a == "no_BL_spin" else 1) * (1 + 0.01 * i) for d in DS} for i in range(19)}
         for a in QN_SIDE + PID_SIDE}
    m["scr_qn"] = m["scr_pid"] = {"v4_t0": ms}
    x = compare(m, "no_BL_spin", "qn", sorted(m["qn"]), rng)
    assert x["verdict"] == "WORSE" and abs(x["D"] - np.log10(2)) < 1e-9, x
    print("selftest ok")


def main():
    if sys.argv[1:] == ["selftest"]:
        return selftest()
    o = json.load(open(os.path.join(DATA, "storyline4b.json")))
    fam_of = {p: f for f, g in o["families"].items() for p in g["qn"]}
    m = load()
    res = analyse(m, fam_of)
    json.dump(res, open(os.path.join(DATA, "s4bft_read.json"), "w"), indent=1)
    for f, r in res["a"].items():
        print(f, {a: round(v, 3) for a, v in r["median_m"].items()})
        for k, c in r["compare"].items():
            print(f"  {k:24s} D {c['D']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] {c['verdict']}  per D", {d: round(v, 3) for d, v in c["per_D"].items()})
    for t, r in res["b"].items():
        print(t, {a: {d: (round(v["ratio"], 2), v["saving"]) for d, v in x.items()} for a, x in r.items()})
    draw(m, res, o["families"])


if __name__ == "__main__":
    main()
