"""ft_edge step 21: the training trajectory and the weights along k/T at both horizons (R4, R5 of step21_design.txt),
from the trajectory reads (data/step21_traj.json, step17r_traj.json, step11_traj.json), seed geometric mean, band the
lowest and highest seed. One row per horizon (T = 8500, T = 34000), the arms of fig. ft_edge_s21_horizon.
  traj     val median, val/train median, val/refit median (the output over the ridge refit on its last representation),
           block distance (median over blocks 0-7 of |theta_g(k) - theta_g(0)|/|theta_g(0)|), the head's distance,
           update size (median over groups of |theta_g(k) - theta_g(k')|/|theta_g(k')|, k' the previous checkpoint),
           Muon's momentum norm
  regions  the val median in the four regions (10% largest V/B, 50% smallest V/B, 10% smallest y_min, the rest)
    python3 analysis/ft_edge/s21_traj_fig.py [--claims]   -> figs/ft_edge_s21_{traj,regions}.{png,pdf}, data/s21_traj_fig.json
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import s21_read as S  # noqa: E402
from s21_fig import LAB  # noqa: E402

gm = lambda v: float(np.exp(np.mean(np.log(v))))
r3 = lambda x: float("%.3g" % x)
HOR = ((8500, lambda a: S.traj(*S.ONE_X[a])), (34000, lambda a: S.traj("21", a)))
BLOCKS = [f"block{i}" for i in range(8)]
QTY = (("val", r"$\mathrm{med}_{\rm val}|\ln r|$", lambda s: s["val"]["med_r"]),
       ("val_train", r"$\mathrm{med}_{\rm val}|\ln r|/\mathrm{med}_{\rm train}|\ln r|$", lambda s: s["val"]["med_r"] / s["train"]["med_r"]),
       ("gap", r"$\mathrm{med}_{\rm val}|\ln r|/\mathrm{med}_{\rm val}|\ln r_{\rm refit}|$", lambda s: s["val"]["med_r"] / s["refit_val"]["med_r"]),
       ("dist_blocks", r"blocks' $\mathrm{med}_g|\theta_g(k)-\theta_g(0)|/|\theta_g(0)|$", lambda s: float(np.median([s["dist_rel"][b] for b in BLOCKS]))),
       ("dist_head", r"head's $|\theta(k)-\theta(0)|/|\theta(0)|$", lambda s: s["dist_rel"]["head"]),
       ("step", r"$\mathrm{med}_g|\theta_g(k)-\theta_g(k')|/|\theta_g(k')|$", lambda s: float(np.median([v for v in s["step_rel"].values() if v]))),
       ("momentum", r"Muon momentum norm", lambda s: S._onorm(s)))
REG = (("top10_M2", "10% largest $V/B$"), ("bottom50_M2", "50% smallest $V/B$"), ("singular10_ymin", r"10% smallest $y_{\min}$"), ("rest", "the rest"))


def series(tr, f, T):
    """{k/T: [per-seed values]} over the steps every seed has (k > 0)"""
    ks = sorted(set.intersection(*(set(s) for s in tr.values())) - {0})
    return {k / T: [f(s[k]) for s in tr.values()] for k in ks}


def draw(name, qty, ncols):
    arms, rec, claims = {}, [], {}
    for a in S.ARMS:
        arms[a] = {"label": LAB[a][0], "color": LAB[a][1], "marker": LAB[a][2], "ms": 2.5, "line": "-"}
        arms[a + "b"] = {"label": None, "color": LAB[a][1], "band": True}
    panels = []
    for row, (T, get) in enumerate(HOR):
        for j, (key, ylab, f) in enumerate(qty):
            p = row * len(qty) + j
            panels.append({"label": f"$T={T}$" if j == 0 else "", "ylabel": ylab, "yscale": "linear" if key == "val_train" else "log",
                           "xlabel": r"$k/T$, $k$ the step"})
            for a in S.ARMS:
                for x, v in series(get(a), f, T).items():
                    rec += [{"panel": p, "arm": a, "x": x, "y": gm(v)}, {"panel": p, "arm": a + "b", "x": x, "lo": min(v), "hi": max(v)}]
                    claims.setdefault(key, {}).setdefault(a, {}).setdefault(str(T), {})[f"{x:.3g}"] = r3(gm(v))
    spec = {"kind": "panels", "out": f"analysis/ft_edge/figs/ft_edge_s21_{name}", "arms": arms, "records": rec,
            "sharey": False, "ncols": ncols, "legend_spare": True, "xscale": "log", "panels": panels,
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left"}
    p = os.path.join(HERE, "data", f"s21_{name}_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)
    return claims


def summary(out):
    """the numbers the text cites: per arm and horizon, val/train's largest value before and at k = T, val/refit's
    smallest before k = T and its value at k = T, the block and head distance at k = T; per region X/S at k = T"""
    sm = {}
    for a in S.ARMS:
        for T in ("8500", "34000"):
            vt, gp = out["traj"]["val_train"][a][T], out["traj"]["gap"][a][T]
            last = max(vt, key=float)
            sm.setdefault(a, {})[T] = {"val_train_max_before_T": max(v for k, v in vt.items() if k != last),
                                       "val_train_T": vt[last], "gap_min_before_T": min(v for k, v in gp.items() if k != last),
                                       "gap_T": gp[last], "dist_blocks_T": out["traj"]["dist_blocks"][a][T][last],
                                       "dist_head_T": out["traj"]["dist_head"][a][T][last]}
            for reg in REG:
                rv = out["regions"][reg[0]]
                sm[a][T]["regionT_over_S_" + reg[0]] = r3(rv[a][T][last] / rv["S"][T][last])
    return sm


def main():
    out = {"traj": draw("traj", QTY, len(QTY)),
           "regions": draw("regions", tuple((k, r"$\mathrm{med}_{\rm val}|\ln r|$, " + lab, (lambda s, k=k: s["val"]["regions"][k]))
                                            for k, lab in REG), len(REG))}
    out["summary"] = summary(out)
    json.dump(out, open(os.path.join(HERE, "data", "s21_traj_fig.json"), "w"), indent=1)
    if "--claims" in sys.argv:   # the last {...} line, read by tools/verify_claims.py
        print(json.dumps(out))


if __name__ == "__main__":
    main()
