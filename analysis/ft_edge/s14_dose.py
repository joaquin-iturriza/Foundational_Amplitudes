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


def summary(c):
    """per arm and measure: seeds, 3-seed geometric mean, G = arm / own standardization; M = parent's mean / own mean at
    sigma 5.474 (the design's mean ratio)"""
    s = {a: {k: {"per_seed": x, "gmean": g(x), "spread": max(x) / min(x)} for k, x in m.items()} for a, m in c.items()}
    for a in list(s):
        for k in s[a]:
            s[a][k]["G"] = s[a][k]["gmean"] / s["S"][k]["gmean"]
    s["M"] = {k: s[PARENT][k]["gmean"] / s["sd5p474"][k]["gmean"] for k in s[PARENT]}
    return s


def specs(s):
    own = list(WIDTH)
    arms = {"own": {"label": "own mean, 3-seed\ngeometric mean", "color": "blue", "marker": "o"},
            "own_s": {"label": "own mean, each seed", "color": "blue", "marker": "o", "line": "", "open": True},
            "par": {"label": "parent's mean, 3-seed\ngeometric mean", "color": "vermillion", "marker": "s", "line": ""},
            "par_s": {"label": "parent's mean, each seed", "color": "vermillion", "marker": "s", "line": "", "open": True}}
    rec = []
    for p, k in enumerate(("all", "mse")):
        rec += [{"panel": p, "arm": "own", "x": WIDTH[a], "y": s[a][k]["gmean"]} for a in own]
        rec += [{"panel": p, "arm": "own_s", "x": WIDTH[a], "y": y} for a in own for y in s[a][k]["per_seed"]]
        rec += [{"panel": p, "arm": "par", "x": 5.474, "y": s[PARENT][k]["gmean"]}]
        rec += [{"panel": p, "arm": "par_s", "x": 5.474, "y": y} for y in s[PARENT][k]["per_seed"]]
    a = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_s14_dose", "arms": arms, "records": rec,
         "sharey": False, "xscale": "log", "yscale": "log", "xlabel": XL, "process": PROC, "process_loc": "lower right",
         "panels": [{"label": "", "ylabel": MED, **XT}, {"label": "", "ylabel": r"$\mathrm{MSE}_{\rm test}(\ln V/B)$", **XT}]}
    arms_r, rec_r = {}, []
    for k, (lab, col) in REGS.items():
        arms_r[k] = {"label": lab, "color": col, "marker": "o"}
        arms_r[k + "_p"] = {"label": None, "color": col, "marker": "s", "line": ""}
        rec_r += [{"arm": k, "x": WIDTH[x], "y": s[x][k]["gmean"]} for x in own]
        rec_r += [{"arm": k + "_p", "x": 5.474, "y": s[PARENT][k]["gmean"]}]
    arms_r["key_p"] = {"label": "parent's mean", "color": "black", "marker": "s", "line": "", "key": True}
    b = {"kind": "metric", "out": "analysis/ft_edge/figs/ft_edge_s14_dose_regions", "arms": arms_r, "records": rec_r,
         "xscale": "log", "yscale": "log", "xlabel": XL, "ylabel": MED, "process": PROC, "process_loc": "lower right",
         "room": True, **XT}
    return a, b


def main():
    read = json.load(open(os.path.join(HERE, "data", "step14r_read.json")))
    s = summary(cells(read))
    json.dump(s, open(os.path.join(HERE, "data", "step14_dose.json"), "w"), indent=1)
    for name, sp in zip(("s14_dose_spec.json", "s14_dose_regions_spec.json"), specs(s)):
        p = os.path.join(HERE, "data", name)
        json.dump(sp, open(p, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)
    for a in list(WIDTH) + [PARENT]:
        print(a, {k: "%.3g (G %.2f, spread %.2f)" % (s[a][k]["gmean"], s[a][k]["G"], s[a][k]["spread"])
                  for k in ("all", "mse") + tuple(REGS)})
    print("M", {k: round(v, 2) for k, v in s["M"].items()})


if __name__ == "__main__":
    main()
