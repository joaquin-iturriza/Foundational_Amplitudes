"""Plan ft_edge step 1, the home half: is the fine-tune's lost edge over scratch an artefact of MSE(ln|M|^2)?

Per run of data/cells.json (reread.py on CC brings its per-event test predictions at the best checkpoint), with
r = ln(|M|^2_pred / |M|^2_true) and Delta = e^r - 1:
  med_r      median |r|, the symmetric relative error (Joaquin 2026-11-28: median |Delta| is asymmetric, a 100x
             undershoot gives 0.99, a 100x overshoot 99)
  med_delta  median |Delta| (D627)
  mse        mean r^2 = MSE(ln|M|^2), the measure the cells were first read in (checked against the recorded value)
each on all test events and per region: the events with the 10% largest true |M|^2, the 50% smallest, the 10% of
smallest y_min = min over every pair of legs of |s_ij| / s_hat (reread.features: 2->2's t and u
included; the most singular), and the rest. A cell's edge is the ratio fine-tune /
scratch of a measure (below 1: the fine-tune is better).

    python3 analysis/ft_edge/readout.py collect <set>   # reads the CC job's output (reread.py) -> data/reread_<set>.npz
    python3 analysis/ft_edge/readout.py                 # -> data/readout.json, figs/ft_edge_*
"""
import base64, io, json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
DATA = os.path.join(HERE, "data")


def collect(s, site="ccin2p3", text=None):
    """`text`: the output of an earlier call (a file), else the site is asked (CC: the CPU job's output)."""
    cmd = ["python", "analysis/ft_edge/reread.py", s] + (["--site", site] if site != "ccin2p3" else [])
    job = ["--job"] if site == "ccin2p3" else []
    r = subprocess.run(["site", "--timeout", "3600", "run", *job, "--item", "ft_edge", "--allow-stale", site, "FA",
                        "--", *cmd], capture_output=True, text=True) if text is None else None
    stdout = open(text).read() if text else r.stdout
    line = next((l for l in stdout.splitlines() if l.startswith("FTEDGE ")), None)
    if line is None:
        sys.exit("no FTEDGE line: " + stdout[-400:])
    d, arr, meta = json.loads(line[7:]), {}, {}
    for t, v in d.items():
        meta[t] = {"run_dir": v["run_dir"], "missing": v.get("missing")}
        for sp in ("val", "test"):
            x = v.get(sp)
            if not x:
                continue
            meta[t][sp] = {k: x[k] for k in x if k != "arrays"}
            z = np.load(io.BytesIO(base64.b64decode(x["arrays"])))
            for k in z.files:
                arr[f"{t}/{sp}/{k}"] = z[k]
    np.savez_compressed(os.path.join(DATA, f"reread_{s}_{site}.npz"), _meta=np.array(json.dumps(meta)), **arr)
    print(f"{s}: {sum(1 for m in meta.values() if not m['missing'])} of {len(meta)} runs with predictions")


def measures(r):
    a = np.abs(r)
    return {"med_r": float(np.median(a)), "med_delta": float(np.median(np.abs(np.expm1(r)))),
            "mse": float(np.mean(r ** 2)), "n": int(len(r))}


def load(s, split="test"):
    import glob
    meta, runs = {}, {}
    for f in sorted(glob.glob(os.path.join(DATA, f"reread_{s}_*.npz"))):
        z = np.load(f)
        for t, m in json.loads(str(z["_meta"])).items():
            if f"{t}/{split}/r" in z.files:
                runs[t] = {k: z[f"{t}/{split}/{k}"] for k in ("lnt", "r", "ymin", "sqrts", "row", "mom_ids")
                           if f"{t}/{split}/{k}" in z.files}
            meta[t] = m
    return meta, runs


TARGETS = {"ee_uu": r"$e^+e^-\to u\bar u$", "epem_ttx": r"$e^+e^-\to t\bar t$", "bbx_zz": r"$b\bar b\to ZZ$",
           "ee_uu_nlo": r"$e^+e^-\to u\bar u$, one loop", "ee_ttbar_nlo": r"$e^+e^-\to t\bar t$, one loop",
           "bbx_zz_nlo": r"$b\bar b\to ZZ$, one loop"}
REG = {"top10_M2": r"10% largest $|\mathcal{M}|^2$", "singular10_ymin": r"10% smallest $y_{\min}$",
       "rest": "the rest"}
YR = r"median $|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$"
ARM = {"ft": ("fine-tuned", "vermillion", "o"), "scr": ("from scratch", "blue", "s")}


# Regions (D613/D614: "performance in different kinematic regions"). source of 10%: par:ladder_nlo_hists's split of
# the 10% largest |M|^2 (the pole events that dominate MSE), kept for comparability; the 10% smallest y_min the same
# share so the two tails weigh alike; 50%: the median split of |M|^2 (below and above the median event).
TOP, SING, LOW = 0.1, 0.1, 0.5
YCOVER = 0.99     # y_min used only where known for >99% of events, so a region drops <1% (each unmatched event listed)
REBUILD_TOL = 0.01  # source: the 89 sigma-stage re-reads reproduce the recorded MSE to 7e-8; the one eval_delta rebuild that is off is off
                    # 255x; 1% separates the two by orders of magnitude either side


def regions(lnt, r, ymin):
    """All events and a partition: the 10% largest true |M|^2, of the others the 10% smallest y_min (where y_min
    is known for > 99% of the events), the rest."""
    hi = np.quantile(lnt, 1 - TOP)
    top = lnt >= hi
    out = {"all": measures(r), "top10_M2": measures(r[top]), "bottom50_M2": measures(r[lnt <= np.quantile(lnt, LOW)])}
    if ymin is not None and np.isfinite(ymin).mean() > YCOVER:
        q = np.nanquantile(ymin[~top], SING)
        sing = ~top & (ymin <= q)
        out["singular10_ymin"] = measures(r[sing])
        out["rest"] = measures(r[~top & ~sing & np.isfinite(ymin)])
    return out


def dsave_table(cells):
    """{target: {D: {arm: regions}}}"""
    T = {}
    for t, v in cells.items():
        _, tg, D, arm, _ = t.split("|")
        T.setdefault(tg, {}).setdefault(float(D), {})[arm] = v
    return T


def summary(T):
    """Per target and D range (D <= 316, D >= 1000): the geometric mean over D of fine-tune / scratch per measure,
    and the cells where the fine-tune is worse, per measure."""
    out = {}
    for tg, byD in T.items():
        pairs = {D: v for D, v in byD.items() if "ft" in v and "scr" in v}
        o = {}
        # D <= 316 / D >= 1000: the grid's midpoint in log10 D (10..1e5); a geometric mean because the summed
        # quantities are ratios (the log-scale mean); the per-D ratios are kept in per_D
        for lab, sel in (("small_D", lambda D: D <= 316.3), ("large_D", lambda D: D >= 999)):
            Ds = sorted(D for D in pairs if sel(D))
            o[lab] = {"D": Ds}
            for m in ("med_r", "med_delta", "mse"):
                rr = [pairs[D]["ft"]["all"][m] / pairs[D]["scr"]["all"][m] for D in Ds]
                o[lab][m] = {"gmean": float(np.exp(np.mean(np.log(rr)))) if rr else None, "ft_worse": int(sum(x > 1 for x in rr)),
                             "per_D": [float(x) for x in rr]}
            for reg in REG:
                rr = [pairs[D]["ft"][reg]["med_r"] / pairs[D]["scr"][reg]["med_r"] for D in Ds if reg in pairs[D]["ft"]]
                o[lab][reg] = {"gmean": float(np.exp(np.mean(np.log(rr)))) if rr else None, "ft_worse": int(sum(x > 1 for x in rr))}
        flips = [D for D in pairs if (pairs[D]["ft"]["all"]["mse"] > pairs[D]["scr"]["all"]["mse"])
                 != (pairs[D]["ft"]["all"]["med_r"] > pairs[D]["scr"]["all"]["med_r"])]
        o["mse_vs_med_r_disagree"] = sorted(flips)
        o["n_pairs"] = len(pairs)
        out[tg] = o
    return out


def seed_spread(cells):
    """Z+4g: per arm, max / min over its three seeds of median |r| (the seed-to-seed spread of one cell)."""
    by = {}
    for t, v in cells.items():
        by.setdefault(t.split("|")[3], []).append(v["all"]["med_r"])
    return {a: {"vals": x, "max_over_min": float(max(x) / min(x))} for a, x in by.items() if len(x) > 1}


def fig_dsave(T, ps):
    order = [t for t in TARGETS if t in T]
    for kind in ("abs", "ratio", "regions"):
        fig, axs = ps.figure(2, 3)
        for ax, tg in zip(axs.ravel(), order):
            byD = T[tg]
            Ds = sorted(byD)
            if kind == "abs":
                for arm, (lab, col, mk) in ARM.items():
                    x = [D for D in Ds if arm in byD[D]]
                    ax.plot(x, [byD[D][arm]["all"]["med_r"] for D in x], marker=mk, color=getattr(ps.C, col), label=lab)
                ax.set_ylabel(YR)
            elif kind == "ratio":
                x = [D for D in Ds if "ft" in byD[D] and "scr" in byD[D]]
                for m, lab, col, mk in (("med_r", r"median $|\ln(\cdot)|$", "vermillion", "o"),
                                        ("med_delta", r"median $|\Delta|$", "green", "^"),
                                        ("mse", r"MSE$(\ln|\mathcal{M}|^2)$", "blue", "s")):
                    ax.plot(x, [byD[D]["ft"]["all"][m] / byD[D]["scr"]["all"][m] for D in x], marker=mk,
                            color=getattr(ps.C, col), label=lab)
                ax.axhline(1, color="k", ls=":", label="equal error")
                lo, hi = ax.get_ylim()
                ax.set_ylim(min(lo, 0.5), max(hi, 2))   # the equal-error line always in the frame
                ax.set_ylabel("fine-tuned / from scratch")
            else:
                for (reg, lab), col in zip(REG.items(), ("vermillion", "blue", "green")):
                    for arm, ls in (("ft", "-"), ("scr", "--")):
                        x = [D for D in Ds if arm in byD[D] and reg in byD[D][arm]]
                        ax.plot(x, [byD[D][arm][reg]["med_r"] for D in x], ls=ls, marker="o" if arm == "ft" else "s",
                                color=getattr(ps.C, col))
                ax.set_ylabel(YR)
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlabel(r"training events $D_{\rm train}$")
            ps.process_label(ax, TARGETS[tg])
        if kind == "regions":   # colour = region, line = arm: one legend, in the panel whose lower left is empty
            from matplotlib.lines import Line2D
            h = [Line2D([], [], color=getattr(ps.C, c), label=l) for l, c in zip(REG.values(), ("vermillion", "blue", "green"))]
            h += [Line2D([], [], color="k", marker="o", label="fine-tuned"),
                  Line2D([], [], color="k", ls="--", marker="s", label="from scratch")]
            ps.legend(axs.ravel()[-1], "lower left", handles=h)
        else:
            ps.legend(axs.ravel()[0], "lower left")
        ps.save(fig, os.path.join(HERE, "figs", f"ft_edge_dsave_{kind}"))


FLOOR = 2.0 ** -24   # float32 resolution of the saved predictions: a smaller |ln ratio| is drawn at it


def fig_delta(R, ps, D=10000.0):
    """Delta plots: the distribution of log10 |ln(pred/true)| of every test event, fine-tuned and from scratch,
    at one D_train per target."""
    fig, axs = ps.figure(2, 3)
    for ax, tg in zip(axs.ravel(), [t for t in TARGETS]):
        vs = {arm: R.get(f"dsave|{tg}|{D:g}|{arm}|s42") for arm in ARM}
        vs = {a: np.log10(np.maximum(np.abs(v["r"].astype(float)), FLOOR)) for a, v in vs.items() if v is not None}
        if not vs:
            continue
        lo, hi = min(v.min() for v in vs.values()), max(v.max() for v in vs.values())
        e = np.linspace(lo, hi, 41)
        for arm, v in vs.items():
            lab, col, _ = ARM[arm]
            ax.stairs(np.histogram(v, e)[0], e, color=getattr(ps.C, col), label=lab)
        ax.set_xlabel(r"$\log_{10}|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$")
        ax.set_ylabel("test events")
        ps.process_label(ax, TARGETS[tg])
    ps.legend(axs.ravel()[0], "upper left")
    ps.save(fig, os.path.join(HERE, "figs", f"ft_edge_dsave_delta_d{int(np.log10(D))}"))


def fig_kin(R, ps, D=1000.0):
    """True against predicted: sum of |M|^2 per bin of sqrt(s_hat) (log bins on the union of the events), each event
    weighted by its true or its predicted |M|^2, fine-tuned and from scratch on the same test events, one D_train."""
    fig, axs = ps.figure(2, 3)
    for k, (ax, tg) in enumerate(zip(axs.ravel(), TARGETS)):
        vs = {a: R.get(f"dsave|{tg}|{D:g}|{a}|s42") for a in ARM}
        vs = {a: v for a, v in vs.items() if v is not None and np.isfinite(v.get("sqrts", [np.nan])).all()}
        if not vs:
            ax.set_axis_off()
            continue
        x0 = next(iter(vs.values()))["sqrts"].astype(float)
        e = np.geomspace(x0.min(), x0.max() * 1.0001, 31)
        models = []
        for a, v in vs.items():
            x, t = v["sqrts"].astype(float), np.exp(v["lnt"].astype(float))
            lab, col, _ = ARM[a]
            models.append(dict(label=lab, edges=e, truth=np.histogram(x, e, weights=t)[0],
                               pred=np.histogram(x, e, weights=t * np.exp(v["r"].astype(float)))[0],
                               style=dict(color=getattr(ps.C, col))))
        ps.true_pred_hist(ax, models, xlabel=r"$\sqrt{\hat s}$ [GeV]",
                          ratio_label=r"$\frac{\rm pred}{\rm true}$" if k % 2 == 0 else None)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_ylabel(r"$\sum|\mathcal{M}|^2$ per bin")
        ps.process_label(ax, TARGETS[tg])
    ps.legend(axs.ravel()[0], "lower left")
    ps.save(fig, os.path.join(HERE, "figs", f"ft_edge_dsave_kin_d{int(np.log10(D))}"))


RESTART = {"S": ("from scratch", "blue", "s"),
           "C'": ("cosine parent, final model", "vermillion", "o"),
           "Oc": ("cosine parent, end of main stage", "orange", "v"),
           "O": ("same, with its optimizer state", "purple", "^"),
           "W'": ("WSD parent, final model", "green", "D"),
           "Bc": ("WSD parent, before cooldown", "sky", "<"),
           "B": ("same, its optimizer state, no warmup", "grey", ">")}


def fig_restart(cells, ps):
    fig, axs = ps.figure(2, 1)
    for ax, m, yl in zip(axs, ("med_r", "mse"), (YR, r"MSE$(\ln|\mathcal{M}|^2)$")):
        for arm, (lab, col, mk) in RESTART.items():
            pts = sorted((float(t.split("|")[2]), v["all"][m]) for t, v in cells.items() if t.split("|")[3] == arm)
            ax.plot(*zip(*pts), marker=mk, color=getattr(ps.C, col), label=lab)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"training events $D_{\rm train}$"); ax.set_ylabel(yl)
        ps.process_label(ax, TARGETS["bbx_zz"])
    ps.legend(axs[0], "lower left")
    ps.save(fig, os.path.join(HERE, "figs", "ft_edge_restart"))


ZARM = {"S": ("from scratch", "blue", "s"), "F": ("fine-tuned", "vermillion", "o"),
        "Fn": ("fine-tuned, parent without\nthe two input settings", "green", "^"),
        "Sf": ("from scratch with\nthe two input settings", "orange", "v")}


def fig_zng4g(cells, ps):
    fig, axs = ps.figure(2, 2)
    for j, b in enumerate(("2048", "128")):
        for i, (m, yl) in enumerate((("med_r", YR), ("mse", r"MSE$(\ln|\mathcal{M}|^2)$"))):
            ax = axs[i][j]
            for k, (arm, (lab, col, mk)) in enumerate(ZARM.items()):
                y = [v["all"][m] for t, v in cells.items() if t.split("|")[3] == f"{arm}_b{b}"]
                ax.plot([k] * len(y), y, ls="none", marker=mk, color=getattr(ps.C, col), label=lab)
            ax.set_yscale("log"); ax.set_xticks(range(len(ZARM)), list(ZARM)); ax.set_xlim(-0.5, len(ZARM) - 0.5)
            ax.set_xticks([])
            ax.set_xlabel(f"arm, batch {b}"); ax.set_ylabel(yl)
            ps.process_label(ax, r"$q\bar q\to Z+4g$")
    ps.legend(axs[0][0], "lower right")
    ps.save(fig, os.path.join(HERE, "figs", "ft_edge_zng4g"))


if __name__ == "__main__":
    if sys.argv[1:2] == ["collect"]:   # collect <set> [<site> [<output file>]]
        collect(*sys.argv[2:5])
        sys.exit()
    out = {}
    for s in ("dsave", "restart", "zng4g"):
        meta, runs = load(s)
        out[s] = {"missing": {t: m["missing"] for t, m in meta.items() if m["missing"]},
                  "cells": {t: regions(v["lnt"], v["r"], v.get("ymin")) for t, v in runs.items()}}
    # every re-read checked against the MSE the cell recorded (test split, stage2_readout.json): a rebuild that
    # disagrees by more than 1% scores another model than the run's and is listed apart, never used
    rec = {(c["target"], round(c["D"]), c["arm"]): c["test_ln"]
           for c in json.load(open(os.path.join(ROOT, "analysis/data_saving/data/stage2_readout.json")))["cells"]}
    off = {}
    for t in list(out["dsave"]["cells"]):
        _, tg, D, arm, _ = t.split("|")
        m, r0 = out["dsave"]["cells"][t]["all"]["mse"], rec[(tg, round(float(D)), arm)]
        if abs(m / r0 - 1) > REBUILD_TOL:
            off[t] = {"mse_reread": m, "mse_recorded": r0}
            del out["dsave"]["cells"][t]
    out["dsave"]["rebuild_off"] = off
    T = dsave_table(out["dsave"]["cells"])
    out["summary"] = summary(T)
    out["zng4g_seed_spread"] = seed_spread(out["zng4g"]["cells"])
    json.dump(out, open(os.path.join(DATA, "readout.json"), "w"), indent=1)
    for s, o in out.items():
        if "cells" in o:
            print(s, len(o["cells"]), "read,", len(o["missing"]), "missing:", sorted(o["missing"]))
    print(json.dumps(out["summary"], indent=0)[:3000])
    print(json.dumps(out["zng4g_seed_spread"]))
    if "--figs" in sys.argv:
        import plot_style as ps
        fig_dsave(T, ps)
        _, R = load("dsave")
        R = {t: v for t, v in R.items() if t not in out["dsave"]["rebuild_off"]}
        for D in (1000.0, 10000.0):
            fig_delta(R, ps, D)
            fig_kin(R, ps, D)
        fig_restart(out["restart"]["cells"], ps)
        fig_zng4g(out["zng4g"]["cells"], ps)
