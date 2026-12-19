#!/usr/bin/env python3
"""extrap_explain step 11 part C (design analysis/extrap_explain/step11_copy_design.txt, reviewed 2026-12-18): the
fine-tuned error distributions and per-region errors, from data/s4b_build.json (each best trial's preds_test.npz on
the target's 10000 test events, s4b_copy.py build) beside step 2's zero shot (data/storyline4b.json) on the same events.

  figs/s4b_delta_<target>_<set>   per drawn target, the density (1/N) dN/dDelta of Delta = ln(|M|^2_pred/|M|^2_true),
                                  the sets of s4bft_dsigma.arm_sets (all QN: zero shot, D = 100, 1000; the three key
                                  pretrainings at D = 10; all QN at D = 10 against both from-scratch arms). The zero
                                  shot is binned on step 2's edges, the fine-tunes on s4b_copy.HEDGES: a density, so the
                                  two bin widths compare
  figs/s4b_thirds<split>          per family and third of sqrt(s_hat) (step 2's third_edges), the median over the
                                  family's 19 targets of m = med|Delta| in that third against D (zero shot at the left)
  data/s4b_partc.json             the plotted medians
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import storyline4b as S  # noqa: E402
from s4b_copy import HEDGES, parse  # noqa: E402
from s4bft_dsigma import arm_sets  # noqa: E402

DATA = os.path.join(HERE, "data")
DS = ("d10", "d100", "d1000")
XD = {"zs": 1, "d10": 10, "d100": 100, "d1000": 1000}   # zero shot drawn at D = 1, labelled "zero shot"
DELTA_LAB = r"$\frac{1}{N}\,dN/d\Delta$"
OVER = {}   # per figure and arm: events beyond -3 / +3 (the fine-tunes' edge bins), for the captions


def density(counts, edges):
    c, e = np.asarray(counts, float), np.asarray(edges, float)
    return c / c.sum() / np.diff(e), e


FLOOR = 1e-6   # an empty bin's drawn density: below the axis (YMIN), so the line drops to the frame


def step_recs(arm, counts, edges, clipped=False):
    """a 'panels' step arm: x the left edges and the last right edge, y repeated there, over the arm's own support;
    an empty bin drawn at FLOOR (to the frame; cold read 2026-12-19: a floor inside the axis read as events); with
    clipped (s4b_copy.cell_stats clips Delta into HEDGES) the two edge bins are overflow, left out, returned apart"""
    c = np.asarray(counts, float)
    over = [int(c[0]), int(c[-1])] if clipped else [0, 0]
    y, e = density(c, edges)
    if clipped:
        y, e = y[1:-1], e[1:-1]
    k = np.flatnonzero(y > 0)
    lo, hi = k.min(), k.max() + 1          # the arm's own support
    y, e = y[lo:hi], e[lo:hi + 1]
    y = np.where(y > 0, y, FLOOR)
    return [{"panel": 0, "arm": arm, "x": float(x), "y": float(v)} for x, v in zip(e, list(y) + [y[-1]])], over


def load():
    b = json.load(open(os.path.join(DATA, "s4b_build.json")))
    cells = {}
    for k, v in b.items():
        if "error" in v:
            raise ValueError(f"{k}: {v['error']}")   # the build had none (714 cells); a new one is listed, never dropped
        arm, t, D = parse(k)
        cells[(arm, t, D)] = v
    return cells, json.load(open(os.path.join(DATA, "storyline4b.json")))


def deltas(cells, o, pdraw, figs):
    from catcase_dist import tex
    st6, seq, sets = arm_sets()
    out = []
    for h in o["hists"]:
        t = h["probe"]
        if h.get("sqrts") not in (None, 365.0):   # the e-e+ target's test pool once (its histograms repeat per energy)
            continue
        zs = {d["arm"]: d for d in h["delta"]}
        fin = sorted(h["pdg"][2:], key=lambda i: abs(i) == 25)
        proc = tex(h["pdg"][:2] + fin)
        for tag, arms in sets.items():
            recs = []
            for a in arms:
                arm, D = a.rsplit("_", 1)
                r, ov = (step_recs(a, zs[arm]["counts"], zs[arm]["edges"]) if D == "zs"
                         else step_recs(a, cells[(arm, t, D)]["hist"], HEDGES, clipped=True))
                recs += r
                OVER[f"{t}/{tag}/{a}"] = ov
            n = 10000   # every arm's test events (s4b_build n; step 2's read of the same events)
            wmax = max([float(np.diff(HEDGES).max())] + [float(np.diff(zs[x.rsplit("_", 1)[0]]["edges"]).max())
                                                          for x in arms if x.endswith("_zs")])
            ymin = 0.5 / (n * wmax)   # half an event in the widest drawn bin: a lone zero-shot event stays above the axis (repo review)
            ymax = max(x["y"] for x in recs)
            ytop = ymax * (ymax / ymin) ** 0.75   # the data in the lower ~57% of the log axis, the legend above it (cold read: 0.5 put peaks through it)
            base = f"{figs}/s4b_delta_{t}_{tag}"
            pdraw({"kind": "panels", "out": base, "records": recs,
                   "arms": {a: {**s, "step": True, "marker": None} for a, s in arms.items()},
                   "panels": [{"label": ""}], "ylim": [ymin, ytop], "legend_title": proc + ("" if tag == "qn" else r", $D=10$"),
                   "legend": "upper right", "fixed_y": True,
                   "yscale": "log", "xlabel": r"$\Delta=\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})$",
                   "ylabel": DELTA_LAB})
            out.append(os.path.basename(base))
    return out


def thirds(cells, o):
    """per family, arm, state and third: the median over the family's targets of m in that third"""
    res = {}
    for fam, g in o["families"].items():
        tg = sorted(g["qn"])
        for arm in S.ARMS6:
            for D in ("zs",) + DS:
                v = [[o["thirds"][t][arm][j][0] for j in range(3)] if D == "zs"
                     else [cells[(arm, t, D)]["thirds"][j]["m"] for j in range(3)] for t in tg]
                res[f"{fam}/{arm}/{D}"] = {"n": len(tg), "median_m": np.median(np.array(v), 0).tolist()}
    return res


def draw_thirds(res, pdraw, figs):
    st6 = arm_sets()[0]
    names = ("lowest", "middle", "highest")
    out = []
    for tag, grp in S.ARM_SPLIT.items():
        recs = [{"panel": 3 * i + j, "arm": a, "x": XD[D], "y": res[f"{fam}/{a}/{D}"]["median_m"][j]}
                for i, fam in enumerate(("tth", "multih")) for j in range(3) for a in grp for D in XD]
        base = f"{figs}/s4b_thirds{tag}"
        pdraw({"kind": "panels", "out": base, "records": recs,
               "arms": {a: {**st6[a], "marker": st6[a].get("marker", "o")} for a in grp},
               "panels": [{"label": f"{S.FAMILIES[fam]}, {names[j]} third", "xticks": list(XD.values()),
                           "xticklabels": ["zero\nshot", "10", "100", "1000"]}
                          for fam in ("tth", "multih") for j in range(3)],
               "ncols": 3, "panel_loc": "lower left", "xscale": "log", "yscale": "log",
               "xlabel": r"$D$, training events of the target",
               "ylabel": r"$\mathrm{median}_{\rm targets}\,\mathrm{med}\,|\Delta|$ in the third"})
        out.append(os.path.basename(base))
    return out


def selftest():
    y, e = density([0, 2, 2, 0], [0, 1, 2, 4, 5])
    assert np.allclose(y, [0, 0.5, 0.25, 0]) and np.isclose((y * np.diff(e)).sum(), 1)
    r, ov = step_recs("a", [0, 2, 2, 0], [0, 1, 2, 4, 5])
    assert [x["x"] for x in r] == [1, 2, 4] and [x["y"] for x in r] == [0.5, 0.25, 0.25] and ov == [0, 0]
    r, ov = step_recs("a", [3, 2, 0, 2, 1], [0, 1, 2, 3, 4, 5], clipped=True)
    assert ov == [3, 1] and [x["x"] for x in r] == [1, 2, 3, 4] and r[1]["y"] == FLOOR
    print("selftest ok")


def main():
    if sys.argv[1:] == ["selftest"]:
        return selftest()
    from tools.plot import draw as pdraw
    figs = os.path.join(HERE, "figs")
    cells, o = load()
    res = thirds(cells, o)
    for k, v in res.items():
        print(f"{k:30s}", [round(x, 3) for x in v["median_m"]])
    figs_out = deltas(cells, o, pdraw, figs) + draw_thirds(res, pdraw, figs)
    json.dump({"src": "data/s4b_build.json, data/storyline4b.json", "thirds": res, "overflow": OVER},
              open(os.path.join(DATA, "s4b_partc.json"), "w"), indent=1)
    print(len(figs_out), "figures:", " ".join(figs_out))


if __name__ == "__main__":
    main()
