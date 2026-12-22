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
    job = [] if site == "lxplus" else ["--job"]   # a Slurm site reads as a CPU job (D544: step 14's 33 Jean Zay trials, minutes)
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
    # a run read before and missing now (moved off the site, D759's CC move of 2026-12-04) keeps its earlier read
    old = os.path.join(DATA, f"reread_{s}_{site}.npz")
    if os.path.exists(old):
        z = np.load(old)
        for t, m in json.loads(str(z["_meta"])).items():
            if meta.get(t, {}).get("missing") and not m.get("missing"):
                meta[t] = {**m, "kept_from_earlier_read": meta[t]["missing"]}
                arr.update({k: z[k] for k in z.files if k.startswith(t + "/")})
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


TARGETS = {"ee_uu": r"$e^{+}e^{-}\to u\bar u$", "epem_ttx": r"$e^{+}e^{-}\to t\bar t$", "bbx_zz": r"$b\bar b\to ZZ$",
           "ee_uu_nlo": r"$e^{+}e^{-}\to u\bar u$, one loop", "ee_ttbar_nlo": r"$e^{+}e^{-}\to t\bar t$, one loop",
           "bbx_zz_nlo": r"$b\bar b\to ZZ$, one loop"}
REG = {"top10_M2": r"10% largest $|\mathcal{M}|^2$", "singular10_ymin": r"10% smallest $\mathrm{min}_{ij}|s_{ij}|/\hat s$",
       "rest": "all other events", "bottom50_M2": r"50% smallest $|\mathcal{M}|^2$"}
REGC = ("vermillion", "blue", "green", "purple")
YR = r"median $|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$"
ARM = {"ft": ("fine-tuned", "vermillion", "o"), "scr": ("from scratch", "blue", "s")}


# Regions (D613/D614: "performance in different kinematic regions"). source of 10%: par:ladder_nlo_hists's split of
# the 10% largest |M|^2 (the pole events that dominate MSE), kept for comparability; the 10% smallest y_min the same
# share so the two tails weigh alike; 50%: the median split of |M|^2 (below and above the median event).
TOP, SING, LOW = 0.1, 0.1, 0.5
YCOVER = 0.99     # source: measured match share 0.9994-1.0 on every target (reread.py, readout.json); y_min used only where known
                  # for >99% of events, so a region drops <1% (each unmatched event listed)
REBUILD_TOL = 0.2   # source: transfer_relmeasure's 1.2x (the measured spread of 108 re-scorings of the same model at
                    # another precision, 98 within 1.2x); seen here: re-reads of the run's own saved predictions reproduce
                    # the recorded test MSE exactly and the training-time validation to < 1%, a re-read of another model
                    # (the failed first attempt of a requeued trial) is 255x off
# The noise band of a fine-tune / scratch ratio of median |ln| (design of plan entry ft_edge, as transfer_relmeasure):
# S = max(s_seed, s_search) at D_k = 10^(k/2), from transfer_relmeasure's same-measure reads: s_seed the median over its
# probes of the fresh-seed max/min at fixed HPs, s_search the ratio of its two independent e+e- -> nu nu~ search bests.
# Assumed: these targets share those probes' spreads (not measured here), D above 10^4 shares D = 10^4's, the fine-tune
# arm shares scratch's.
RELM = os.path.join(ROOT, "analysis/transfer/relmeasure_cells.json")


def band(D):
    rel = json.load(open(RELM))
    k = min(int(round(2 * np.log10(D))), max(int(x[1:]) for x in rel["search_spread"]))
    pooled = [v for key, v in rel["seed_spread"].items() if key.endswith(f" d{k}")]
    return float(max(np.median(pooled), rel["search_spread"][f"d{k}"]))


def pair_class(q, s, D=3162.0):
    """A pair's class, the study's criterion: ratio q = A / B of a measure (above 1: A worse) against t = max(s, band(D)),
    s the larger of the two arms' seed spreads (max/min)"""
    t = max(s, band(D))
    return "A worse" if q > t else "A better" if q < 1 / t else "within"


def cls(G, S):
    """G = scratch / fine-tune of a measure (above 1: the fine-tune better), S its band."""
    return "gain" if G > S else "loss" if G < 1 / S else "within"


def majority(cl):
    """transfer_relmeasure's rule (D627's 'conclusive ... beyond the seed spread'): kept if most cells gain and none
    loses, lost if most lose and none gains, else inconclusive."""
    n = len(cl)
    if n and cl.count("gain") > n / 2 and "loss" not in cl:
        return "kept"
    if n and cl.count("loss") > n / 2 and "gain" not in cl:
        return "lost"
    return "inconclusive"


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
        for lab, sel in (("small_D", lambda D: D <= 316.3), ("large_D", lambda D: D >= 999)):
            for m in ("med_r", "mse"):
                cl = {D: cls(pairs[D]["scr"]["all"][m] / pairs[D]["ft"]["all"][m], band(D)) for D in sorted(pairs) if sel(D)}
                o[lab][m]["class"] = [cl[D] for D in sorted(cl)]
                o[lab][m]["verdict"] = majority(list(cl.values()))
            o[lab]["band"] = [band(D) for D in o[lab]["D"]]
        flips = [D for D in pairs if (pairs[D]["ft"]["all"]["mse"] > pairs[D]["scr"]["all"]["mse"])
                 != (pairs[D]["ft"]["all"]["med_r"] > pairs[D]["scr"]["all"]["med_r"])]
        o["mse_vs_med_r_disagree"] = sorted(flips)
        o["n_pairs"] = len(pairs)
        out[tg] = o
    return out


SETS = ("dsave", "restart", "zng4g", "nullp", "s2", "s2r", "s2srch", "s3", "s2rsrch")
STEP = os.environ.get("FTEDGE_STEP", "2")   # 6: step 6's runs (data/step6_runs.json), set s6
TRAJ = os.path.join(DATA, f"step{STEP}_traj.json")


def collect_traj():
    """Step 2's per-run trajectory.json files (analysis/ft_edge/trajectory.py, written in each run's job) from CC, as
    one CPU job: first call submits, a later one reads -> data/step2_traj.json {run_dir: trajectory, or missing}."""
    from analysis.common.readers import site_python
    script = ("import glob, json, os\n"
              "out = {}\n"
              f"for r in json.load(open('analysis/ft_edge/data/step{STEP}_runs.json')):\n"
              "    f = os.path.join(r['run_dir'], 'trajectory.json')\n"
              "    out[r['run_dir']] = json.load(open(f)) if os.path.exists(f) else {'missing': 'no trajectory.json'}\n"
              "print('FTTRAJ ' + json.dumps(out))\n")
    d = site_python(script, [], "FTTRAJ", timeout=1800)
    json.dump(d, open(TRAJ, "w"))
    print(f"{sum('missing' not in v for v in d.values())} of {len(d)} trajectories")


def collect_traj_cat():
    """collect_traj without a CPU job (CC's CPU queue held step 17's for over a day): each run's trajectory.json read by
    `cat` on the login node (a read, no script), the same {run_dir: trajectory, or missing} -> data/step<STEP>_traj.json"""
    import subprocess
    runs = [r["run_dir"] for r in json.load(open(os.path.join(DATA, f"step{STEP}_runs.json")))]
    cmd = "for d in " + " ".join(runs) + "; do echo \"FTTRAJ $d\"; cat $d/trajectory.json 2>/dev/null || echo MISSING; echo; done"
    r = subprocess.run(["site", "run", "ccin2p3", "FA", "--", cmd], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    d = {}
    for b in r.stdout.split("\nFTTRAJ ")[1:]:
        rd, body = b.split("\n", 1)
        body = body.strip()
        d[rd] = {"missing": "no trajectory.json"} if body.startswith("MISSING") else json.loads(body)
    assert set(d) == set(runs), sorted(set(runs) - set(d))
    json.dump(d, open(TRAJ, "w"))
    print(f"{sum('missing' not in v for v in d.values())} of {len(d)} trajectories")


def nullp_read(cells, dsave):
    """The null-parent 2x2 in median |ln| (ft_edge step 2's design-review point 1): per target and D, null (the fine-tune
    path, a fresh init), pre (the parent's weights) and scr (dsave's scratch cell, same HPs) on all test events and per
    region, the ratios null/scr (the path), pre/null (the weights) and pre/scr, each classed against the band."""
    T = dsave_table(dsave)
    out = {}
    for t, v in cells.items():
        _, tg, D, arm, _ = t.split("|")
        out.setdefault(tg, {}).setdefault(float(D), {})[arm] = v
    res = {}
    for tg, byD in out.items():
        for D, a in sorted(byD.items()):
            scr = T.get(tg, {}).get(D, {}).get("scr")
            if scr is not None:
                a["scr"] = scr
            row = {"band": band(D)}
            for num, den in (("null", "scr"), ("pre", "null"), ("pre", "scr")):
                if num in a and den in a:
                    q = {reg: a[num][reg]["med_r"] / a[den][reg]["med_r"] for reg in a[num] if reg in a[den]}
                    row[f"{num}/{den}"] = {"med_r": q, "class": cls(1 / q["all"], row["band"]),
                                           "mse": a[num]["all"]["mse"] / a[den]["all"]["mse"]}
            row["med_r"] = {arm: a[arm]["all"]["med_r"] for arm in a}
            res.setdefault(tg, {})[f"{D:g}"] = row
    return res


def restart_read(cells):
    """Each restart arm against WSD scratch (S) at each D in median |ln|, with the band, and its majority over D."""
    by = {}
    for t, v in cells.items():
        _, _, D, arm, _ = t.split("|")
        by.setdefault(arm, {})[float(D)] = v["all"]["med_r"]
    out = {}
    for arm, x in by.items():
        if arm == "S":
            continue
        rows = [{"D": D, "G": by["S"][D] / x[D], "band": band(D), "class": cls(by["S"][D] / x[D], band(D))}
                for D in sorted(x) if D in by["S"]]
        out[arm] = {"cells": rows, "verdict": majority([r["class"] for r in rows])}
    return out


def zng4g_read(cells):
    """Per batch, each arm against scratch S: G = geometric mean over S's seeds / over the arm's, band the larger of
    the two arms' seed max/min (measured here) and transfer_relmeasure's search-to-search ratio at D = 10^4."""
    by = {}
    for t, v in cells.items():
        by.setdefault(t.split("|")[3], []).append(v["all"]["med_r"])
    g = lambda x: float(np.exp(np.mean(np.log(x))))
    sp = lambda x: max(x) / min(x)
    out = {}
    for b in ("2048", "128"):
        S = by.get(f"S_b{b}")
        for arm in ("F", "Fn", "Sf"):
            x = by.get(f"{arm}_b{b}")
            if not (S and x):
                continue
            # its own seeds measured: no pooled seed spread, only the search-to-search term at D = 10^4
            Sb = max(sp(S), sp(x), json.load(open(RELM))["search_spread"]["d8"])
            out[f"{arm}_b{b}"] = {"G": g(S) / g(x), "band": Sb, "class": cls(g(S) / g(x), Sb), "n_seeds": [len(x), len(S)]}
    return out


def seed_spread(cells):
    """Z+4g: per arm, max / min over its three seeds of median |r| (the seed-to-seed spread of one cell)."""
    by = {}
    for t, v in cells.items():
        by.setdefault(t.split("|")[3], []).append(v["all"]["med_r"])
    return {a: {"vals": x, "max_over_min": float(max(x) / min(x))} for a, x in by.items() if len(x) > 1}


def _handles_ax(handles):
    """A throwaway axes-like holder of `handles` for ps.legend_cell, which reads get_legend_handles_labels."""
    class H:
        def get_legend_handles_labels(self):
            return handles, [x.get_label() for x in handles]
    return H()


def legend_room(fig, ax, loc, ps, **kw):
    """The figure's one legend in corner `loc` of `ax`, its y range grown until the legend is clear of the data (at
    the final layout, before ps.save; make_room's default 1.8x cap leaves these tall legends on the data)."""
    ps.layout(fig); ps.apply_headroom(fig)
    ps.legend(ax, loc, **kw)
    ps.make_room(ax, max_iter=40, max_growth=2.5)   # source: display only (no number is read from it)


def fig_dsave(T, ps):
    order = [t for t in TARGETS if t in T]
    for kind in ("abs", "ratio", "regions"):
        # ratio and regions: legends of 5-6 entries cover data in every corner of these panels, so a 2x4 grid holds
        # them in its two spare cells (the halves of one legend); abs: the 2 entries fit b b~ -> Z Z's lower left
        fig, axs = ps.figure(2, 3 if kind == "abs" else 4)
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
                for m, lab, col, mk in (("med_r", "median $|\\ln r|$,\n$r=|\\mathcal{M}|^2_{\\rm pred}/|\\mathcal{M}|^2_{\\rm true}$",
                                         "vermillion", "o"),
                                        ("med_delta", r"median $|r-1|$", "green", "^"),
                                        ("mse", r"MSE$(\ln|\mathcal{M}|^2)$", "blue", "s")):
                    ax.plot(x, [byD[D]["ft"]["all"][m] / byD[D]["scr"]["all"][m] for D in x], marker=mk,
                            color=getattr(ps.C, col), label=lab)
                ax.axhline(1, color="k", ls=":", label="equal error of both arms")
                S = np.array([band(D) for D in x])
                ax.fill_between(x, 1 / S, S, color="0.85", lw=0, zorder=0, label="spread between seeds\nand between searches")
                ax.set_yscale("log")   # before reading the limits: a linear autoscale can give lo <= 0
                lo, hi = ax.get_ylim()
                ax.set_ylim(min(lo, 0.5), max(hi, 2))   # the equal-error line always in the frame
                ax.set_ylabel("error fine-tuned / from scratch")
            else:
                for (reg, lab), col in zip(REG.items(), REGC):
                    for arm, ls in (("ft", "-"), ("scr", "--")):
                        x = [D for D in Ds if arm in byD[D] and reg in byD[D][arm]]
                        ax.plot(x, [byD[D][arm][reg]["med_r"] for D in x], ls=ls, marker="o" if arm == "ft" else "s",
                                color=getattr(ps.C, col))
                ax.set_ylabel(YR)
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlabel(r"training events $D_{\rm train}$")
            ps.process_label(ax, TARGETS[tg])
        cells = axs.ravel()
        if kind == "abs":
            legend_room(fig, cells[2], "lower left", ps)
        else:
            from matplotlib.lines import Line2D
            if kind == "regions":   # colour = region, line = arm: the regions in one cell, the arms in the other
                h1 = [Line2D([], [], color=getattr(ps.C, c), label=l) for l, c in zip(REG.values(), REGC)]
                h2 = [Line2D([], [], color="k", marker="o", label="fine-tuned"),
                      Line2D([], [], color="k", ls="--", marker="s", label="from scratch")]
            else:                   # the three measures in one cell, the equal-error line and the spread in the other
                h, _ = cells[0].get_legend_handles_labels()
                h1, h2 = h[:3], h[3:]
            for c in cells[6:]:
                c.set_axis_off()
            ps.layout(fig)   # the cells at their final size before each legend font is fitted to its cell
            for c, hh in zip(cells[6:], (h1, h2)):
                ps.legend_cell(c, _handles_ax(hh))
        ps.save(fig, os.path.join(HERE, "figs", f"ft_edge_dsave_{kind}"))
    for i in range(0, len(order), 2):   # abs, each row its own 1x2 figure, for slides (the 2x3 is unreadable there)
        fig, axs = ps.figure(ncols=2)
        for ax, tg in zip(axs, order[i:i + 2]):
            for arm, (lab, col, mk) in ARM.items():
                x = [D for D in sorted(T[tg]) if arm in T[tg][D]]
                ax.plot(x, [T[tg][D][arm]["all"]["med_r"] for D in x], marker=mk, color=getattr(ps.C, col), label=lab)
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlabel(r"training events $D_{\rm train}$"); ax.set_ylabel(YR)
            ps.process_label(ax, TARGETS[tg])
        legend_room(fig, axs[0], "lower left", ps)
        ps.save(fig, os.path.join(HERE, "figs", f"ft_edge_dsave_abs_row{i // 2 + 1}"))


FLOOR = 2.0 ** -24   # float32 resolution of the saved predictions: a smaller |ln ratio| is drawn at it


def fig_delta(R, ps, D=10000.0):
    """Delta plots: the distribution of log10 |ln(pred/true)| of every test event, fine-tuned and from scratch,
    at one D_train per target."""
    fig, axs = ps.figure(2, 3)
    rows = [ps.figure(ncols=2) for _ in range((len(TARGETS) + 1) // 2)]   # each row its own 1x2 figure, for slides (as fig_dsave's abs)
    for ax, ax1, tg in zip(axs.ravel(), [a for _, r in rows for a in r], [t for t in TARGETS]):
      for ax in (ax, ax1):
        vs = {arm: R.get(f"dsave|{tg}|{D:g}|{arm}|s42") for arm in ARM}
        vs = {a: np.log10(np.maximum(np.abs(v["r"].astype(float)), FLOOR)) for a, v in vs.items() if v is not None}
        if not vs:
            continue
        lo, hi = min(v.min() for v in vs.values()), max(v.max() for v in vs.values())
        e = np.linspace(lo, hi, 41)   # source: display only (no number is read from it): 40 bins keep ~250 of 1e4 events per bin
        for arm, v in vs.items():
            lab, col, _ = ARM[arm]
            ax.stairs(np.histogram(v, e)[0], e, color=getattr(ps.C, col), label=lab)
        ax.set_xlabel(r"$\log_{10}|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$")
        ax.set_ylabel("test events")
        ps.process_label(ax, TARGETS[tg])
    ps.legend(axs.ravel()[0], "upper left")
    ps.save(fig, os.path.join(HERE, "figs", f"ft_edge_dsave_delta_d{int(np.log10(D))}"))
    for i, (f1, r) in enumerate(rows):
        ps.legend(r[0], "upper left", bbox_to_anchor=(0, 0.88))   # under the process label's line: the one-loop labels span the panel
        ps.save(f1, os.path.join(HERE, "figs", f"ft_edge_dsave_delta_d{int(np.log10(D))}_row{i + 1}"))


def fig_kin(R, ps, D=1000.0):
    """True against predicted: sum of |M|^2 per bin of sqrt(s_hat) (log bins on the union of the events), each event
    weighted by its true or its predicted |M|^2, fine-tuned and from scratch on the same test events, one D_train."""
    fig, axs = ps.figure(2, 3)
    for k, (ax, tg) in enumerate(zip(axs.ravel(), TARGETS)):
        vs = {a: R.get(f"dsave|{tg}|{D:g}|{a}|s42") for a in ARM}
        vs = {a: v for a, v in vs.items() if v is not None and "sqrts" in v}
        # the events whose sqrt(s_hat) is known in every arm (b b~ -> Z Z tree: 99.94%), drawn where >YCOVER of them are
        ok = np.logical_and.reduce([np.isfinite(v["sqrts"]) for v in vs.values()]) if vs else None
        if not vs or ok.mean() <= YCOVER:
            ax.set_axis_off()
            continue
        x0 = next(iter(vs.values()))["sqrts"][ok].astype(float)
        # source: display only (no number is read from it): 30 log bins keep ~170-330 of the 5e3-1e4 test events per
        # bin; 1.0001 puts the largest event inside the last bin (np.histogram's closed right edge aside)
        e = np.geomspace(x0.min(), x0.max() * 1.0001, 31)
        models = []
        for a, v in vs.items():
            x, t = v["sqrts"][ok].astype(float), np.exp(v["lnt"][ok].astype(float))
            lab, col, _ = ARM[a]
            models.append(dict(label=lab, edges=e, truth=np.histogram(x, e, weights=t)[0],
                               pred=np.histogram(x, e, weights=t * np.exp(v["r"][ok].astype(float)))[0],
                               style=dict(color=getattr(ps.C, col))))
        rax = ps.true_pred_hist(ax, models, xlabel=r"$\sqrt{\hat s}$ [GeV]",
                                ratio_label=r"$\frac{\rm pred}{\rm true}$" if k % 2 == 0 else None)
        ax.set_xscale("log"); ax.set_yscale("log")
        y = np.concatenate([np.r_[m["truth"], m["pred"]] for m in models])
        # sums of |M|^2, not counts: true_pred_hist's 0.5-event floor does not apply; source of x2: display headroom only
        ax.set_ylim(y[y > 0].min() / 2, y.max() * 2)
        from matplotlib.ticker import NullFormatter
        rax.xaxis.set_minor_formatter(NullFormatter())   # a decade-short range otherwise labels every minor tick
        ax.set_ylabel(r"$\sum|\mathcal{M}|^2$ per bin")
        ps.process_label(ax, TARGETS[tg])
    ps.legend(axs.ravel()[0], "lower left")   # the panel with the empty lower left (e+e- -> u u~: pole far above)
    ps.save(fig, os.path.join(HERE, "figs", f"ft_edge_dsave_kin_d{int(np.log10(D))}"))


RESTART = {"S": ("from scratch", "blue", "s"),
           "C'": ("cosine-schedule parent, final model", "vermillion", "o"),
           "Oc": ("cosine-schedule parent, before its\nuncertainty stage, fresh optimizer", "orange", "v"),
           "O": ("cosine-schedule parent, before its\nuncertainty stage, its optimizer", "purple", "^"),
           "W'": ("warmup-stable-decay parent, final model", "green", "D"),
           "Bc": ("warmup-stable-decay parent, before\ncooldown, fresh optimizer", "sky", "<"),
           "B": ("warmup-stable-decay parent, before\ncooldown, its optimizer, no warmup", "grey", ">")}


def fig_restart(cells, ps):
    fig, axs = ps.figure(1, 3)   # two panels and the legend in the third cell: seven entries, five of two lines
    for ax, m, yl in zip(axs, ("med_r", "mse"), (YR, r"MSE$(\ln|\mathcal{M}|^2)$")):
        for arm, (lab, col, mk) in RESTART.items():
            pts = sorted((float(t.split("|")[2]), v["all"][m]) for t, v in cells.items() if t.split("|")[3] == arm)
            ax.plot(*zip(*pts), marker=mk, color=getattr(ps.C, col), label=lab)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"training events $D_{\rm train}$"); ax.set_ylabel(yl)
        ps.process_label(ax, TARGETS["bbx_zz"])
    axs[2].set_axis_off(); ps.layout(fig)   # the cells at their final size before the legend font is fitted to its cell
    ps.legend_cell(axs[2], axs[0])
    ps.save(fig, os.path.join(HERE, "figs", "ft_edge_restart"))


ZARM = {"S": ("from scratch", "blue", "s"),
        "F": ("fine-tuned, parent with log\nmomenta and log pair invariants", "vermillion", "o"),
        "Fn": ("fine-tuned, parent without log\nmomenta and log pair invariants", "green", "^"),
        "Sf": ("from scratch with log momenta\nand log pair invariants", "orange", "v")}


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
            ax.set_xlabel(f"batch size {b}, one point per seed"); ax.set_ylabel(yl)
            ps.process_label(ax, r"$q\bar q\to Z+4g$")
    legend_room(fig, axs[0][0], "lower right", ps)
    ps.save(fig, os.path.join(HERE, "figs", "ft_edge_zng4g"))


if __name__ == "__main__":
    if sys.argv[1:2] == ["collect"]:   # collect <set> [<site> [<output file>]]
        collect(*sys.argv[2:5])
        sys.exit()
    if sys.argv[1:3] == ["traj", "--cat"]:
        collect_traj_cat()
        sys.exit()
    if sys.argv[1:2] == ["traj"]:
        collect_traj()
        sys.exit()
    out = {}
    for s in SETS:
        meta, runs = load(s)
        out[s] = {"missing": {t: m["missing"] for t, m in meta.items() if m["missing"]},
                  "cells": {t: regions(v["lnt"], v["r"], v.get("ymin")) for t, v in runs.items()}}
    # every re-read checked against the number its study recorded for the run (cells.json `recorded`, on the whole
    # split): a re-read off by more than REBUILD_TOL scores another model than the run's and is listed apart, never used
    rec = {f"{c['set']}|{c['target']}|{c['D']:g}|{c['arm']}|s{c['seed']}": c["recorded"]
           for c in json.load(open(os.path.join(DATA, "cells.json")))}
    for s in SETS:
        meta, _ = load(s)
        off, worst = {}, 0.0
        for t in list(out[s]["cells"]):
            for key, r0 in rec[t].items():
                sp, q = key.split("_", 1)
                q = {"mse_ln": "mse_ln", "mse_std": "mse_std", "med_delta": "med_delta"}[q]
                m = meta[t][sp]["full"][q]
                worst = max(worst, abs(m / r0 - 1))
                lo = m
                if q != "med_delta":
                    # an MSE carried by one event (one t t~ one-loop val event holds 94% of trial_1877's) moves with
                    # that event's float32 evaluation in each pass's random frame: the recorded value bracketed by the
                    # re-read with and without its largest error is the same model (seen: trial_1877 15.9x / 0.94x,
                    # trial_1678 1.77x / 0.90x, F_t9511 1.22x / 0.38x); another model moves the bulk (255x, above)
                    r = load(s, sp)[1].get(t, {}).get("r")
                    if r is not None and len(r) > 1:
                        e = np.sort(r.astype(np.float64) ** 2)
                        lo = m * e[:-1].mean() / e.mean()
                if not min(m, lo) / (1 + REBUILD_TOL) <= r0 <= max(m, lo) * (1 + REBUILD_TOL):
                    off.setdefault(t, {})[key] = {"reread": m, "reread_without_largest": lo, "recorded": r0}
        for t in off:
            out[s]["cells"].pop(t, None)
        if s == "s2":   # the design's reproduction check against the stage-2 cell: reported, the cell kept
            rp = {f"{c['set']}|{c['target']}|{c['D']:g}|{c['arm']}|s{c['seed']}": c.get("repro")
                  for c in json.load(open(os.path.join(DATA, "cells.json"))) if c["set"] == "s2"}
            out[s]["repro"] = {t: {"test_mse_ln": meta[t]["test"]["full"]["mse_ln"], "stage2": r0["test_mse_ln"],
                                   "ratio": meta[t]["test"]["full"]["mse_ln"] / r0["test_mse_ln"]}
                               if t in meta and meta[t].get("test") else {"stage2": r0["test_mse_ln"], "missing": True}
                               for t, r0 in rp.items() if r0}
        out[s]["rebuild_off"] = off
        out[s]["check_worst_rel"] = worst
    T = dsave_table(out["dsave"]["cells"])
    out["summary"] = summary(T)
    out["zng4g_seed_spread"] = seed_spread(out["zng4g"]["cells"])
    out["restart_read"] = restart_read(out["restart"]["cells"])
    out["zng4g_read"] = zng4g_read(out["zng4g"]["cells"])
    out["nullp_read"] = nullp_read(out["nullp"]["cells"], out["dsave"]["cells"])
    json.dump(out, open(os.path.join(DATA, "readout.json"), "w"), indent=1)
    for s, o in out.items():
        if "cells" in o:
            print(s, len(o["cells"]), "read,", len(o["missing"]), "missing:", sorted(o["missing"]))
    print(json.dumps(out["summary"], indent=0)[:3000])
    print(json.dumps(out["zng4g_seed_spread"]))
    for s in SETS:
        print(s, "check: worst relative difference", out[s]["check_worst_rel"], "off:", out[s]["rebuild_off"])
    for tg, o in out["summary"].items():
        print(tg, {lab: (o[lab]["med_r"]["verdict"], o[lab]["med_r"]["class"], "MSE:", o[lab]["mse"]["verdict"])
                   for lab in ("small_D", "large_D")})
    print(json.dumps(out["restart_read"])); print(json.dumps(out["zng4g_read"])); print(json.dumps(out["nullp_read"]))
    if "--figs" in sys.argv:
        import plot_style as ps
        fig_dsave(T, ps)
        _, R = load("dsave")
        R = {t: v for t, v in R.items() if t in out["dsave"]["cells"]}
        for D in (1000.0, 10000.0):   # source: the design's measure field (delta plots at 1e4, sqrt(s_hat) at 1e3), both drawn at both
            fig_delta(R, ps, D)
            fig_kin(R, ps, D)
        fig_restart(out["restart"]["cells"], ps)
        fig_zng4g(out["zng4g"]["cells"], ps)
