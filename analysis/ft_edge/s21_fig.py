"""ft_edge step 21 figure (data/s21_read.json and the trajectory reads): does the end gap shrink with 4x the steps?
  (the val median along k/T is fig. ft_edge_s21_traj, one row per horizon: s21_traj_fig.py; cold read 2: crowded here)
  left    test median at theta_sel per arm and horizon (the headline read; three 34000-step runs select early)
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
MED = r"|\ln r|"   # r = (V/B)_pred/(V/B)_true, defined in the caption (cold read 2: the long label overflowed)


def pt(panel, arm, x, v):
    m = gm(v)
    return {"panel": panel, "arm": arm, "x": x, "y": m, "yerr": [m - min(v), max(v) - m]}


def main():
    arms = {f"key_{a}": {"label": LAB[a][0], "color": LAB[a][1], "marker": LAB[a][2], "ms": 3, "key": True} for a in S.ARMS}
    # the horizon is the marker's fill in the arm panels (the trajectory, where dashes keyed it, is fig. ft_edge_s21_traj)
    arms["key_34"] = {"label": r"$T=34000$ steps", "color": "black", "marker": "o", "ms": 3, "line": "", "key": True}
    arms["key_8"] = {"label": r"$T=8500$ steps", "color": "black", "marker": "o", "ms": 3, "line": "", "open": True, "key": True}
    rec = []
    dx = {a: 1 + 0.02 * (i - 2) for i, a in enumerate(S.ARMS)}
    for a in S.ARMS:
        for h, (tag, T, ls, op) in H.items():
            arms[f"{a}{h}"] = {"label": None, "color": LAB[a][1], "marker": LAB[a][2], "ms": 4, "line": ls, **({"open": True} if op else {})}
            arms[f"{a}{h}c"] = dict(arms[f"{a}{h}"], line="")
    d = json.load(open(os.path.join(HERE, "data", "s21_read.json")))
    for i, a in enumerate(S.ARMS):
        for h, (tag, T, ls, op) in H.items():
            off = 0.97 if h == 8 else 1.03
            for p, key in ((0, "all"), (2, "val_T")):
                rec.append(pt(p, f"{a}{h}c", pos(i) * off, d["R1"][a][key]["seeds_" + tag]))
        if a != "S":   # X/S of the seed geometric means against the horizon T (bars: 2 standard errors of ln(X/S))
            # the line alone, and each horizon's point with the arm panels' fill key (open at 8500; cold read 5)
            arms[f"{a}r"] = {"label": None, "color": LAB[a][1], "marker": None, "line": "-"}
            for h, (tag, T, ls, op) in H.items():
                arms[f"{a}r{h}"] = {"label": None, "color": LAB[a][1], "marker": LAB[a][2], "ms": 3, "line": "", **({"open": True} if op else {})}
            for p, key in ((1, "all"), (3, "val_T")):
                for h, (tag, T, ls, op) in H.items():
                    r = d["R1"][a][key][tag] / d["R1"]["S"][key][tag]
                    # 2 standard errors of ln(X/S) from both arms' seeds (s21_read's band rule)
                    b = float(np.exp(2 * np.sqrt(S.se2(d["R1"][a][key]["seeds_" + tag]) + S.se2(d["R1"]["S"][key]["seeds_" + tag]))))
                    rec.append({"panel": p, "arm": f"{a}r", "x": T * dx[a], "y": r})
                    rec.append({"panel": p, "arm": f"{a}r{h}", "x": T * dx[a], "y": r, "yerr": [r - r / b, r * b - r]})
    cat = {"xticks": [pos(i) for i in range(5)], "xticklabels": [""] * 5, "xlabel": "arm (legend)"}
    hz = {"xticks": [8500, 34000], "xticklabels": ["8500", "34000"], "xlabel": r"steps $T$", "hlines": [1],
          "yticks": [1, 2, 3, 5, 10, 30], "yticklabels": ["1", "2", "3", "5", "10", "30"]}
    spec = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_s21_horizon", "arms": arms, "records": rec,
            "sharey": False, "ncols": 5, "legend_spare": True, "xscale": "log", "xlabel": " ",
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left",
            "panels": [{"label": "", "ylabel": r"$\mathrm{med}_{\rm test}" + MED + r"$ at $\theta_{\rm sel}$", "yscale": "log", **cat},
                       {"label": "", "ylabel": r"$\mathrm{med}_{\rm test}" + MED + r"\,/\,\mathrm{med}_{\rm test}" + MED + r"_{\rm first\ arm}$", "yscale": "log", **hz},
                       {"label": "", "ylabel": r"$\mathrm{med}_{\rm val}" + MED + r"$ at $k=T$", "yscale": "log", **cat},
                       {"label": "", "ylabel": r"$\mathrm{med}_{\rm val}" + MED + r"\,/\,\mathrm{med}_{\rm val}" + MED + r"_{\rm first\ arm}$", "yscale": "log", **hz, "ylim": [0.8, None]}]}   # 1 in view (cold read 4); y labels as formulas (send check 2026-12-22)
    p = os.path.join(HERE, "data", "s21_fig_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


if __name__ == "__main__":
    main()
