"""ft_edge step 21 figure (data/s21_read.json and the trajectory reads): does the end gap shrink with 4x the steps?
  left    val median along k/T, T = 34000 (solid, filled) and T = 8500 (dashed, open), seed geometric mean, band min-max
  second  test median at theta_sel per arm and horizon (the headline read; three 34000-step runs select early)
  third   val median at the final step k = T per arm and horizon (the final weights)
  right   each arm over from scratch at the target's own standardization, X/S, at both horizons, on the two reads
Arms: step 17's names, colours and markers (s17_read.ARMS); SPatS green diamonds.
    python3 analysis/ft_edge/s21_fig.py   -> data/s21_fig_spec.json, figs/ft_edge_s21_horizon.{png,pdf}
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import s21_read as S  # noqa: E402
from s17_read import ARMS as A17  # noqa: E402

LAB = {**{a: A17[a] for a in ("S", "SP", "LP", "C")},
       "SPatS": ("from scratch, parent's $\\mu$, $\\sigma$,\nthe first arm's HPs", "green", "D")}
LAB["SP"] = ("from scratch, parent's $\\mu$, $\\sigma$,\nits own HPs", *A17["SP"][1:])
LAB["S"] = ("from scratch, target's own\n$\\mu$, $\\sigma$ (the first arm)", *A17["S"][1:])
LAB["LP"] = ("fine-tuned, head fitted\non frozen parent", *A17["LP"][1:])
H = {34: ("34k", 34000, "-", False), 8: ("8.5k", 8500, "--", True)}
pos = lambda i: 10.0 ** (i / 10)
gm = lambda v: float(np.exp(np.mean(np.log(v))))
MED = r"|\ln((V/B)_{\rm pred}/(V/B)_{\rm true})|"


def pt(panel, arm, x, v):
    m = gm(v)
    return {"panel": panel, "arm": arm, "x": x, "y": m, "yerr": [m - min(v), max(v) - m]}


def main():
    arms = {f"key_{a}": {"label": LAB[a][0], "color": LAB[a][1], "marker": LAB[a][2], "ms": 3, "key": True} for a in S.ARMS}
    arms["key_34"] = {"label": r"$T=34000$ steps", "color": "black", "marker": "None", "key": True}   # line only: a marker hid the dashes (cold read)
    arms["key_8"] = {"label": r"$T=8500$ steps", "color": "black", "marker": "None", "line": "--", "key": True}
    rec = []
    dx = {a: 1 + 0.02 * (i - 2) for i, a in enumerate(S.ARMS)}
    for a in S.ARMS:
        for h, (tag, T, ls, op) in H.items():
            arms[f"{a}{h}"] = {"label": None, "color": LAB[a][1], "marker": LAB[a][2], "ms": 4, "line": ls, **({"open": True} if op else {})}
            arms[f"{a}{h}b"] = {"label": None, "color": LAB[a][1], "band": True}
            arms[f"{a}{h}c"] = dict(arms[f"{a}{h}"], line="")
            tr = S.traj("21", a) if h == 34 else S.traj(*S.ONE_X[a])
            for k in sorted(set.intersection(*(set(s) for s in tr.values())) - {0}):
                v = [s[k]["val"]["med_r"] for s in tr.values()]
                rec += [{"panel": 0, "arm": f"{a}{h}", "x": k / T, "y": gm(v)},
                        {"panel": 0, "arm": f"{a}{h}b", "x": k / T, "lo": min(v), "hi": max(v)}]
    d = json.load(open(os.path.join(HERE, "data", "s21_read.json")))
    for i, a in enumerate(S.ARMS):
        for h, (tag, T, ls, op) in H.items():
            off = 0.97 if h == 8 else 1.03
            for p, key in ((1, "all"), (3, "val_T")):
                rec.append(pt(p, f"{a}{h}c", pos(i) * off, d["R1"][a][key]["seeds_" + tag]))
        if a != "S":   # X/S of the seed geometric means against the horizon T (bars: 2 standard errors of ln(X/S))
            arms[f"{a}r"] = {"label": None, "color": LAB[a][1], "marker": LAB[a][2], "ms": 3, "line": "-"}
            for p, key in ((2, "all"), (4, "val_T")):
                for h, (tag, T, ls, op) in H.items():
                    r = d["R1"][a][key][tag] / d["R1"]["S"][key][tag]
                    # 2 standard errors of ln(X/S) from both arms' seeds (s21_read's band rule)
                    b = float(np.exp(2 * np.sqrt(S.se2(d["R1"][a][key]["seeds_" + tag]) + S.se2(d["R1"]["S"][key]["seeds_" + tag]))))
                    rec.append({"panel": p, "arm": f"{a}r", "x": T * dx[a], "y": r, "yerr": [r - r / b, r * b - r]})
    cat = {"xticks": [pos(i) for i in range(5)], "xticklabels": [""] * 5, "xlabel": "arm (legend)"}
    hz = {"xticks": [8500, 34000], "xticklabels": ["8500", "34000"], "xlabel": r"steps $T$", "hlines": [1],
          "yticks": [1, 2, 3, 5, 10, 30], "yticklabels": ["1", "2", "3", "5", "10", "30"]}
    spec = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_s21_horizon", "arms": arms, "records": rec,
            "sharey": False, "ncols": 6, "legend_spare": True, "xscale": "log", "xlabel": " ",
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left",
            "panels": [{"label": "", "ylabel": r"$\mathrm{med}_{\rm val}" + MED + "$", "yscale": "log",
                        "xlabel": r"$k/T$, $k$ the step"},
                       {"label": "", "ylabel": r"$\mathrm{med}_{\rm test}" + MED + r"$ at $\theta_{\rm sel}$", "yscale": "log", **cat},
                       {"label": "", "ylabel": r"its ratio to the first arm's", "yscale": "log", **hz},
                       {"label": "", "ylabel": r"$\mathrm{med}_{\rm val}" + MED + r"$ at $k=T$", "yscale": "log", **cat},
                       {"label": "", "ylabel": r"its ratio to the first arm's", "yscale": "log", **hz}]}
    p = os.path.join(HERE, "data", "s21_fig_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


if __name__ == "__main__":
    main()
