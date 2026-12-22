"""ft_edge step 21: the training trajectory and the weights along k/T at both horizons (R4, R5 of step21_design.txt),
from the trajectory reads (data/step21_traj.json, step17r_traj.json, step11_traj.json), seed geometric mean, band the
lowest and highest seed. One row per horizon (T = 8500, T = 34000), the arms of fig. ft_edge_s21_horizon.
  traj     val median, val/train median, val/refit median (the output over the ridge refit on its last representation),
           block distance (median over blocks 0-7 of |theta_g(k) - theta_g(0)|/|theta_g(0)|), the head's distance,
           update size (median over groups of |theta_g(k) - theta_g(k')|/|theta_g(k')|, k' the previous checkpoint),
           Muon's momentum norm
  regions  per region (10% largest V/B, 50% smallest V/B, 10% smallest y_min, the rest) X/S of the val median at
           k = T, and below it the first arm's own val median at k = T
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
# f(row at k, k, k' the previous checkpoint); cold read 3: two figures (output side, weights side), not seven panels a row
OUT = (("val", r"$\mathrm{med}_{\rm val}|\ln r|$", lambda s, k, kp: s["val"]["med_r"]),
       ("val_train", r"$\mathrm{med}_{\rm val}|\ln r|\,/\,\mathrm{med}_{\rm train}|\ln r|$", lambda s, k, kp: s["val"]["med_r"] / s["train"]["med_r"]),
       ("gap", r"$\mathrm{med}_{\rm val}|\ln r|\,/\,\mathrm{med}_{\rm val}|\ln r_{\rm refit}|$", lambda s, k, kp: s["val"]["med_r"] / s["refit_val"]["med_r"]))
# the change between checkpoints per step in between: log-spaced checkpoints made the raw change follow the spacing
STEP = lambda s, k, kp: float(np.median([v for v in s["step_rel"].values() if v])) / (k - kp)
WTS = (("dist_blocks", r"$\mathrm{med}_{g\in{\rm blocks}}\,\Delta_g(k,0)$", lambda s, k, kp: float(np.median([s["dist_rel"][b] for b in BLOCKS]))),
       ("dist_head", r"$\Delta_{\rm head}(k,0)$", lambda s, k, kp: s["dist_rel"]["head"]),
       ("step", r"$\mathrm{med}_g\,\Delta_g(k,k')/(k-k')$", STEP),
       ("momentum", r"$|m|$, Muon's momentum", lambda s, k, kp: S._onorm(s)))
QTY = OUT + WTS
REG = (("top10_M2", "10% largest $V/B$"), ("bottom50_M2", "50% smallest $V/B$"), ("singular10_ymin", r"10% smallest $y_{\min}$"), ("rest", "the rest"))


def series(tr, f, T):
    """{k/T: [per-seed values]} over the steps every seed has (k > 0)"""
    ks = sorted(set.intersection(*(set(s) for s in tr.values())))
    return {k / T: [f(s[k], k, kp) for s in tr.values()] for kp, k in zip(ks, ks[1:]) if kp > 0 or f is not STEP}


def draw(name, qty, ncols):
    arms, rec, claims = {}, [], {}
    for a in S.ARMS:
        arms[a] = {"label": LAB[a][0], "color": LAB[a][1], "marker": LAB[a][2], "ms": 2.5, "line": "-"}
        arms[a + "b"] = {"label": None, "color": LAB[a][1], "band": True}
    panels = []
    for row, (T, get) in enumerate(HOR):
        for j, (key, ylab, f) in enumerate(qty):
            p = row * len(qty) + j
            loc = {"step": "upper left", "dist_blocks": "lower right"}.get(key)   # off the peak (cold read 5), off the curves (6)
            panels.append({"label": f"$T={T}$", **({"loc": loc} if loc else {}),
                           "xspan": {"lo": 0.686, "hi": 1.0},   # no checkpoint in k/T 0.686-1 (cold read 6)
                           "ylabel": ylab, "yscale": "linear" if key == "val_train" else "log",
                           "xlabel": r"$k/T$, $k$ the step", "vlines": [0.1],   # the warmup's end (cosanneal_warmup_frac 0.1)
                           **({"hlines": [1]} if key in ("val_train", "gap") else {})})   # ratio panels: 1 marked (cold read 4)
            for a in S.ARMS:
                for x, v in series(get(a), f, T).items():
                    claims.setdefault(key, {}).setdefault(a, {}).setdefault(str(T), {})[f"{x:.3g}"] = r3(gm(v))
                    if key != "val_train" and min(v) <= 0:   # Delta = 0 at k = 1 of T = 8500 (the warmup's first lr is 0):
                        continue                              # no place on a log axis, named in the caption (cold read 4)
                    rec += [{"panel": p, "arm": a, "x": x, "y": gm(v)}, {"panel": p, "arm": a + "b", "x": x, "lo": min(v), "hi": max(v)}]
    spec = {"kind": "panels", "out": f"analysis/ft_edge/figs/ft_edge_s21_{name}", "arms": arms, "records": rec,
            "sharey": False, "ncols": ncols, "legend_spare": True, "spare_h_mult": 0.7, "xscale": "log", "panels": panels,
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left"}
    p = os.path.join(HERE, "data", f"s21_{name}_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)
    return claims


def regions_fig():
    """per region, X/S of the val median at k = T against T, bars 2 standard errors of ln(X/S) from both arms' seeds
    (s21_fig's ratio panels); returns {region: {arm: {T: {ratio, band}}}}, the first arm's {T: {med, lo, hi}}
    and SPatS/SP's q2, q2_band, q2_class"""
    arms, rec, res = {}, [], {}
    dx = {a: 1 + 0.02 * (i - 2) for i, a in enumerate(S.ARMS)}
    for a in S.ARMS:   # the first arm drawn only in the bottom row, its own median (cold read 5)
        arms[a] = {"label": LAB[a][0], "color": LAB[a][1], "marker": LAB[a][2], "ms": 3, "line": "-"}
    fin = {(a, T): get(a) for a in S.ARMS for T, get in HOR}
    for p, (reg, lab) in enumerate(REG):
        for T, _ in HOR:
            v = {a: [s[max(s)]["val"]["regions"][reg] for s in fin[(a, T)].values()] for a in S.ARMS}
            for a in S.ARMS[1:]:
                r = gm(v[a]) / gm(v["S"])
                b = float(np.exp(2 * np.sqrt(S.se2(v[a]) + S.se2(v["S"]))))
                rec.append({"panel": p, "arm": a, "x": T * dx[a], "y": r, "yerr": [r - r / b, r * b - r]})
                res.setdefault(reg, {}).setdefault(a, {})[str(T)] = {"ratio": r3(r), "band": r3(b)}
            m = gm(v["S"])   # the bottom row: the first arm's own val median, bars the lowest and highest seed
            rec.append({"panel": len(REG) + p, "arm": "S", "x": T, "y": m, "yerr": [m - min(v["S"]), max(v["S"]) - m]})
            res[reg].setdefault("S", {})[str(T)] = {"med": r3(m), "lo": r3(min(v["S"])), "hi": r3(max(v["S"]))}
        for a in ("SPatS", "SP"):   # the cost's change between horizons: q2 against its band (s21_read's R2 rule)
            vv = {(y, T): [s[max(s)]["val"]["regions"][reg] for s in fin[(y, T)].values()] for y in (a, "S") for T, _ in HOR}
            q2 = (gm(vv[(a, 34000)]) / gm(vv[("S", 34000)])) / (gm(vv[(a, 8500)]) / gm(vv[("S", 8500)]))   # unrounded (repo review)
            b = float(np.exp(2 * np.sqrt(sum(S.se2(z) for z in vv.values()))))
            res[reg][a].update(q2=r3(q2), q2_band=r3(b), q2_class="falls" if q2 < 1 / b else "rises" if q2 > b else "within")
    panels = [{"label": lab, "ylabel": r"$\mathrm{med}_{\rm val}|\ln r|$ at $k=T$ / first arm's",
               "yscale": "log", "xticks": [8500, 34000], "xticklabels": ["8500", "34000"], "xlabel": r"steps $T$",
               "ylim": [0.5, 30], "hlines": [1], "yticks": [1, 2, 5, 10, 20], "yticklabels": ["1", "2", "5", "10", "20"]} for p, (_, lab) in enumerate(REG)]
    panels += [{"label": lab, "ylabel": r"$\mathrm{med}_{\rm val}|\ln r|$ at $k=T$", "yscale": "log",
                "xticks": [8500, 34000], "xticklabels": ["8500", "34000"], "xlabel": r"steps $T$"} for _, lab in REG]
    spec = {"kind": "panels", "out": "analysis/ft_edge/figs/ft_edge_s21_regions", "arms": arms, "records": rec,
            "sharey": False, "ncols": 4, "legend_spare": True, "spare_h_mult": 0.7, "xscale": "log", "panels": panels, "panel_loc": "upper right",
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower left"}
    p = os.path.join(HERE, "data", "s21_regions_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)
    return res


def summary(out):
    """the numbers the text cites: per arm and horizon, val/train's largest value before and at k = T, val/refit's
    smallest before k = T and its value at k = T, the block and head distance at k = T, the momentum norm at the
    checkpoint before k = T and at k = T, the k/T of the largest update per step, the warmup's largest val and the distances there; per region X/S at k = T"""
    sm = {}
    for a in S.ARMS:
        for T in ("8500", "34000"):
            vt, gp = out["traj"]["val_train"][a][T], out["traj"]["gap"][a][T]
            last = max(vt, key=float)
            sm.setdefault(a, {})[T] = {"val_train_max_before_T": max(v for k, v in vt.items() if k != last),
                                       "val_train_T": vt[last], "gap_min_before_T": min(v for k, v in gp.items() if k != last),
                                       "gap_T": gp[last], "dist_blocks_T": out["traj"]["dist_blocks"][a][T][last],
                                       "dist_head_T": out["traj"]["dist_head"][a][T][last],
                                       "momentum_before_T": out["traj"]["momentum"][a][T][max((k for k in vt if k != last), key=float)],
                                       "momentum_T": out["traj"]["momentum"][a][T][last],
                                       "step_peak_kT": float(max(out["traj"]["step"][a][T], key=lambda k: out["traj"]["step"][a][T][k]))}
            # the warmup's worst val point (where the fitted-head fine-tune's start is lost) and the weights there (cold read 6)
            vv = out["traj"]["val"][a][T]
            kw = max((k for k in vv if float(k) <= 0.1), key=lambda k: vv[k])
            sm[a][T].update(warm_val_peak_kT=float(kw), warm_val_peak=vv[kw], dist_head_at_warm_peak=out["traj"]["dist_head"][a][T][kw],
                            dist_blocks_at_warm_peak=out["traj"]["dist_blocks"][a][T][kw])
    return sm


def main():
    out = {"traj": {**draw("traj", OUT, len(OUT)), **draw("weights", WTS, len(WTS))}, "regions": regions_fig()}
    out["summary"] = summary(out)
    json.dump(out, open(os.path.join(HERE, "data", "s21_traj_fig.json"), "w"), indent=1)
    if "--claims" in sys.argv:   # the last {...} line, read by tools/verify_claims.py
        print(json.dumps(out))


if __name__ == "__main__":
    main()
