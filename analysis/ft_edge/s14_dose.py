"""Plan ft_edge step 14 (design 2026-12-15): the width dose of the target standardization on e+e- -> t t~ one loop (V/B).

Reads data/step14r_read.json (step2_read.py, FTEDGE_STEP=14r): per run, test median |ln((V/B)_pred/(V/B)_true)| at the
best checkpoint (val_loss_no_reg, then the sigma stage, D276), all events and the four regions, MSE(ln V/B) beside it.
Arms: the target y = (ln(V/B) - mu)/sigma at its own mean (mu 3.256) with sigma in {0.146 (its own spread, at trial
1915's HPs), 0.361, 0.894, 2.21, 5.474 (each at its own search's pick)}, and at the parent's mean (0.220) with the
parent's sigma 5.474 (step 13's search pick). Every arm at seeds 42-44.
    python3 analysis/ft_edge/s14_dose.py   -> data/step14_dose.json, data/s14_dose{,_regions}_spec.json, drawn by tools/plot.py
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

OWN_SD = 0.1459   # trial 1915's data_stats.json prepd_std (the design's prior field)
WIDTH = {"S": OWN_SD, "sd0p3611": 0.3611, "sd0p8938": 0.8938, "sd2p212": 2.212, "sd5p474": 5.474}
PARENT = "SP"     # the parent's mean 0.220 and sigma 5.474
FT = "F"          # fine-tuned from the parent (its standardization), step 11
REGS = {"top10_M2": ("10% largest $V/B$", "vermillion"), "bottom50_M2": ("50% smallest $V/B$", "green"),
        "singular10_ymin": (r"10% smallest $\mathrm{min}_{ij}s_{ij}/\hat s$", "blue"), "rest": ("all other events", "purple")}
PROC = r"$e^{+}e^{-}\to t\bar t$, one loop"
MED = r"$\mathrm{med}_{\rm test}\,|\ln((V/B)_{\rm pred}/(V/B)_{\rm true})|$"
XL = r"$\sigma$ in $y=(\ln(V/B)-\mu)/\sigma$"
XT = {"xticks": list(WIDTH.values()), "xticklabels": ["0.146", "0.361", "0.894", "2.21", "5.47"]}   # the doses, no minor labels
g = lambda x: float(np.exp(np.mean(np.log(x))))


def cells(read):
    """{arm: {measure: [per seed]}} from step2_read's per_run (keys '<set>|<target>|<D>|<arm>_t<idx>|s<seed>')"""
    out = {}
    for t, v in sorted(read["ee_ttbar_nlo"]["arms"]["per_run"].items()):
        a = t.split("|")[3].split("_t")[0]
        for k in ("all", "mse") + tuple(REGS):
            out.setdefault(a, {}).setdefault(k, []).append(v[k])
    return out


def cls(G, band):
    """the design's class of a ratio arm / reference (above 1: the arm worse) against readout.band(3162)"""
    return "beyond, worse" if G > band else "beyond, better" if G < 1 / band else "within"


def summary(c):
    """per arm and measure: seeds, 3-seed geometric mean, G = arm / own standardization and its class against the
    design's band (readout.band(3162) = 2.38), beside it G_median_seed (median seed over S's median seed: one seed far
    off moves the geometric mean, not the median; both kept, nothing dropped); M = parent's mean / own mean at sigma
    5.474 (the design's mean ratio); the design's reading (a)-(f) on the all-events median"""
    sys.path.insert(0, HERE)
    import readout
    band = readout.band(3162)
    s = {a: {k: {"per_seed": x, "gmean": g(x), "spread": max(x) / min(x)} for k, x in m.items()} for a, m in c.items()}
    for a in list(s):
        for k in s[a]:
            s[a][k]["G"] = s[a][k]["gmean"] / s["S"][k]["gmean"]
            s[a][k]["G_median_seed"] = float(np.median(s[a][k]["per_seed"]) / np.median(s["S"][k]["per_seed"]))
            s[a][k]["class"] = cls(s[a][k]["G"], band)
    s["M"] = {k: s[PARENT][k]["gmean"] / s["sd5p474"][k]["gmean"] for k in s[PARENT]}
    s["M_class"] = {k: cls(v, band) for k, v in s["M"].items()}
    s["band"] = band
    s["reading"] = reading(s, band)
    return s


def reading(s, band):
    """the design's outcome field (plan ft_edge step 14), on the all-events median at 3 seeds"""
    w = [a for a in WIDTH if a != "S"]
    beyond = [s[a]["all"]["G"] > band for a in w]
    m_in = s["M_class"]["all"] == "within"
    first = beyond.index(True) if any(beyond) else None
    monotone = first is None or all(beyond[first:])
    if not monotone:
        r = "(f) non-monotone: no width effect resolvable"
    elif first == 0:
        r = "(b) beyond already at the narrowest widening"
    elif first is None:
        r = "(c) the mean shift costs" if not m_in else "(e) only width and mean together cost"
    elif m_in:
        r = "(a) the width costs, the mean shift does not"
    else:
        r = "(d) width and mean both cost"
    return {"outcome": r, "last_within": WIDTH[w[first - 1]] if first else None,
            "first_beyond": WIDTH[w[first]] if first is not None else None}


def specs(s):
    """the dose and its regions: each arm its 3-seed geometric mean with a min-max bar over the seeds (D254; the
    fine-tune 2 seeds, seed 42 listed apart), no per-seed markers; one panel per measure, then one per region"""
    own = list(WIDTH)
    arms = {"own": {"label": r"from scratch, target's own $\mu$", "color": "blue", "marker": "o"},
            "par": {"label": r"from scratch, parent's $\mu$", "color": "vermillion", "marker": "s", "line": ""},
            "ft": {"label": r"fine-tuned from the parent (parent's $\mu$, $\sigma$)", "color": "black", "marker": "^",
                   "line": ""}}
    xp, xf = 5.474 * 1.15, 5.474 * 1.32   # dodged right of sigma = 5.474 (all three at it), so no bar hides another
    bar = lambda c: {"y": c["gmean"], "yerr": [c["gmean"] - min(c["per_seed"]), max(c["per_seed"]) - c["gmean"]]}
    def rec(p, k):
        return ([{"panel": p, "arm": "own", "x": WIDTH[a], **bar(s[a][k])} for a in own]
                + [{"panel": p, "arm": "par", "x": xp, **bar(s[PARENT][k])},
                   {"panel": p, "arm": "ft", "x": xf, **bar(s[FT][k])}])
    a = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_s14_dose", "arms": arms,
         "records": rec(0, "all") + rec(1, "mse"), "sharey": False, "xscale": "log", "yscale": "log", "xlabel": XL,
         "process": PROC, "process_loc": "lower right",
         "panels": [{"label": "", "ylabel": MED, **XT}, {"label": "", "ylabel": r"$\mathrm{MSE}_{\rm test}(\ln V/B)$", **XT}]}
    b = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_s14_dose_regions", "arms": arms,
         "records": [r for i, k in enumerate(REGS) for r in rec(i, k)], "xscale": "log", "yscale": "log", "xlabel": XL,
         "ylabel": MED, "process": PROC, "process_loc": "lower right", "ncols": 3, "legend_spare": True,
         "panels": [{"label": lab, **XT} for lab, _ in REGS.values()]}
    return a, b


def main():
    read = json.load(open(os.path.join(HERE, "data", "step14r_read.json")))
    c = cells(read)
    # the fine-tune from the parent at its own search's pick (step 11, data/step11_read.json): seed 42 blew up at step
    # 879 (FA-jeanzay-5f288c64, listed apart), seeds 43 and 44 read
    c[FT] = cells(json.load(open(os.path.join(HERE, "data", "step11_read.json"))))["F"]
    s = summary(c)
    json.dump(s, open(os.path.join(HERE, "data", "step14_dose.json"), "w"), indent=1)
    if "--claims" not in sys.argv:
        for name, sp in zip(("s14_dose_spec.json", "s14_dose_regions_spec.json"), specs(s)):
            p = os.path.join(HERE, "data", name)
            json.dump(sp, open(p, "w"), indent=1)
            subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)
    r = lambda x: float("%.3g" % x)
    print(json.dumps({a: {k: {"gmean": r(s[a][k]["gmean"]), "G": r(s[a][k]["G"]), "spread": r(s[a][k]["spread"]),
                              "G_median_seed": r(s[a][k]["G_median_seed"]), "class": s[a][k]["class"],
                              "seeds": [r(y) for y in s[a][k]["per_seed"]]} for k in s[a]}
                      for a in list(WIDTH) + [PARENT, FT]} | {"M": {k: r(v) for k, v in s["M"].items()},
                      "M_class": s["M_class"], "band": r(s["band"]), "reading": s["reading"],
                      # the parent's standardization's share of the fine-tune's loss on a log scale, ln G_SP / ln G_F
                      "log_share": r(np.log(s[PARENT]["all"]["G"]) / np.log(s[FT]["all"]["G"]))}))


if __name__ == "__main__":
    main()
