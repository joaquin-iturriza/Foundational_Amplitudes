"""catalog_case step 3 (D629, D646): zero shot on catalog_v4's held-out axes, the LLoCa pretrained on Daniel's published
catalogue (llm_compare part (c)'s best, runs/llmcmp_c_qperp/trial_1860, sigma stage; job_catalog_v3_short.sh dan_c_best)
against the one pretrained on catalog_v4 (trial 1262, sigma stage; FA-ccin2p3-6f8a1eed), on the same probes and split.
Probes with an external b are out (D646): the Daniel side's reads exclude them, so the probes read are those both
folders hold. Per probe, d = q - t (log|M|^2 residual, natural log): median |d| (primary), MSE, median |Delta|,
Delta = exp(d) - 1. Per axis: each model's median over probes; the per-probe ratio Daniel's over ours of median |d|,
its median, the share below 1 and the gap = median |log10 ratio| (MOVES above the measured seed spread, see --seed-spread).
Figures: figs/dan_on_v4_axes (per-axis medians), figs/dan_on_v4_delta_<axis> (pooled residuals), figs/dan_on_v4_dist_<axis>
(true against predicted log|M|^2 on the axis's largest-gap probe). Runs on CC (the reads sit in SCRATCH):
    python analysis/catalog_case/dan_on_v4.py [--dan DIR] [--v4 DIR]
"""
import argparse, glob, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import plot_style as ps  # noqa: E402

AXES = ["H1", "H2", "H2p5", "H3", "H5", "H6", "H7E", "H7c", "PP4", "EE4", "HD4", "HD5"]
NAMES = {"H1": "new combinations", "H2": r"$2\to4$", "H2p5": r"$2\to5$", "H3": "top at other masses",
         "H5": "one loop", "H6": r"$\alpha_s=0.13$", "H7E": r"$\sqrt{\hat s}$ 6-20 TeV", "H7c": r"$p_T\geq30$ GeV",
         "PP4": r"catalogue classes, 13 TeV $pp$ test", "EE4": r"catalogue classes, $e^+e^-$ test", "HD4": "held-out classes, MadEvent",
         "HD5": "one loop, MadEvent"}
DAN, OURS = "pretrained on\nDaniel's catalogue", "pretrained on\nSec. 5.1 catalogue"   # D690: our catalogue named by its draft section (paper.toc 5.1, The pretraining processes)
S = os.environ.get("SCRATCH", "")
ap = argparse.ArgumentParser()
ap.add_argument("--dan", default=f"{S}/zz_v4_short_dan_c_best")
ap.add_argument("--v4", default=f"{S}/zz_v4_long_best_cov_v4_long_hpo8_cc_68224_trial_1262")
ap.add_argument("--seed-spread", action="store_true",
                help="the bar instead (local, no site): per catalog, the median over b-free probes of |log10| of seed 43's "
                     "per-probe median |log(pred/true)| over seed 42's, on the short runs' own-axis reads that "
                     "analysis/catalog_v4/compare_v3.py uses -> data/dan_on_v4_seed_spread.json")
ap.add_argument("--seen", action="store_true",
                help="local, from data/dan_on_v4.json: each axis's probes split by whether Daniel's training recipe "
                     "(recipes/catalog_daniel_train.yaml) holds a process with the same external particles (beams and "
                     "finals as multisets; tree pools, his default coupling orders) -> data/dan_on_v4_seen.json")
ap.add_argument("--axes-only", action="store_true",
                help="local: redraw figs/dan_on_v4_axes (with its error bars) from data/dan_on_v4.json")
ap.add_argument("--pp4-read", action="store_true",
                help="on CC: read PP4's events and print their histograms on a fine grid as JSON (between PP4_JSON markers); "
                     "save it as data/dan_on_v4_pp4_hist.json")
ap.add_argument("--pp4-draw", action="store_true",
                help="local: redraw only figs/dan_on_v4_{delta,dist}_PP4 from data/dan_on_v4_pp4_hist.json; never writes "
                     "data/dan_on_v4.json")
a = ap.parse_args()


def read(f):
    z = np.load(f)
    t, q = z["t"].astype(float), z["q"].astype(float)
    lf = z["logF"].astype(float) if len(z["logF"]) == len(t) else np.zeros_like(t)
    return t - lf, q - lf


def meas(t, q):
    d = q - t
    return {"med_abs_log": float(np.median(np.abs(d))), "mse": float(np.mean(d ** 2)),
            "med_abs_delta": float(np.median(np.abs(np.expm1(d))))}


def seed_spread():
    import yaml
    import mg5_pipeline_final as mg
    sr = os.path.join(os.path.dirname(HERE), "catalog_v3", "data", "short_reads")
    pairs = {"v3": ("dimensionless_muon_best", "dimensionless_muon_best_seed2"),
             "v4": ("v4_dimensionless_muon", "v4_dimensionless_muon_seed2")}
    res = {}
    for cat, (r42, r43) in pairs.items():
        per, alln = {}, []
        for ax_ in AXES[:8]:
            g = []
            for f in sorted(glob.glob(f"{sr}/{r42}/{ax_}/*.npz")):
                f2 = f.replace(f"/{r42}/", f"/{r43}/")
                n = os.path.basename(f)[:-4]
                if not os.path.exists(f2) or any(abs(int(x)) == 5 for x in (mg.PROCESSES.get(n) or mg.PROCESSES[n.split("__")[0]])["pdg_ids"]):
                    continue
                m = [np.median(np.abs(np.load(x)["q"].astype(float) - np.load(x)["t"].astype(float))) for x in (f, f2)]
                g.append(abs(np.log10(m[1] / m[0])))
            if g:
                per[ax_] = {"n": len(g), "spread": float(np.median(g))}
                alln += g
        res[cat] = {"runs": [r42, r43], "all": {"n": len(alln), "spread": float(np.median(alln))}, "axes": per}
        print(cat, res[cat]["all"], {k: round(v["spread"], 3) for k, v in per.items()})
    res["bar"] = max(res[c]["all"]["spread"] for c in pairs)
    print("bar (larger catalogue's spread):", round(res["bar"], 4))
    json.dump(res, open(os.path.join(HERE, "data", "dan_on_v4_seed_spread.json"), "w"), indent=1)


def seen_split():
    import yaml
    import mg5_pipeline_final as mg

    def key(n):
        p = [int(x) for x in (mg.PROCESSES.get(n) or mg.PROCESSES[n.split("__")[0]])["pdg_ids"]]
        return tuple(sorted(p[:2])), tuple(sorted(p[2:]))
    dk = {key(p["name"]) for p in yaml.safe_load(open(os.path.join(HERE, "..", "..", "recipes", "catalog_daniel_train.yaml")))["processes"]}
    d = json.load(open(os.path.join(HERE, "data", "dan_on_v4.json")))
    res = {}
    for ax_, A in d["axes"].items():
        g = {}
        for n, v in A["probes"].items():
            g.setdefault("in_dan_train" if key(n) in dk else "not_in_dan_train", []).append(
                (v["dan"]["med_abs_log"], v["v4"]["med_abs_log"]))
        res[ax_] = {s_: {"n": len(x), "median_dan": float(np.median([u for u, _ in x])),
                         "median_v4": float(np.median([w for _, w in x]))} for s_, x in g.items()}
        print(ax_, {s_: (r["n"], round(r["median_dan"], 3), round(r["median_v4"], 3)) for s_, r in res[ax_].items()})
    json.dump(res, open(os.path.join(HERE, "data", "dan_on_v4_seen.json"), "w"), indent=1)


def draw_axes(out):
    """per-axis medians over probes, axes ordered by the ratio (ours most ahead first); thick bar: 95% bootstrap interval of
    the median (probes resampled, 10000 draws); thin bar: the 16-84% quantiles of the per-probe values (Joaquin 2026-12-02:
    'could you put some error bars to the results?')"""
    from matplotlib.ticker import NullFormatter
    rng = np.random.default_rng(0)

    def bars(v):
        v = np.asarray(v)
        b = np.median(v[rng.integers(0, len(v), (10000, len(v)))], axis=1)
        return np.median(v), np.quantile(b, [0.025, 0.975]), np.quantile(v, [0.16, 0.84])

    st = {k: {c: bars([p[c]["med_abs_log"] for p in out["axes"][k]["probes"].values()]) for c in ("dan", "v4")}
          for k in out["axes"]}
    order = sorted(out["axes"], key=lambda k: -out["axes"][k]["summary"]["ratio_median"])
    # one row per axis, named in plain words (12 names do not fit unrotated under an x axis); top panel the catalogue's
    # own held-out axes (val pools, our sampling), bottom the test pools: HD4/HD5 held-out classes (MadEvent-sampled),
    # PP4/EE4 the default-sampled test splits of trained and held-out classes alike (not zero-shot for our model)
    fig, axs = ps.figure(nrows=2)
    groups = [[k for k in order if k in AXES[:8]], [k for k in order if k not in AXES[:8]]]
    allv = [x for k in order for c in ("dan", "v4") for x in st[k][c][2]]
    for ax, g in zip(axs, groups):
        y = np.arange(len(g))[::-1].astype(float)
        for c, dy, mk, col, lab in (("dan", 0.17, "s", ps.C.vermillion, DAN), ("v4", -0.17, "o", ps.C.blue, OURS)):
            m = np.array([st[k][c][0] for k in g])
            ci = np.array([st[k][c][1] for k in g]).T
            qq = np.array([st[k][c][2] for k in g]).T
            ax.errorbar(m, y + dy, xerr=np.abs(qq - m), fmt="none", ecolor=col, elinewidth=0.8, capsize=2.5)
            ax.errorbar(m, y + dy, xerr=np.abs(ci - m), fmt=mk, color=col, elinewidth=3.5, capsize=0, label=lab)
        ax.set_xscale("log")
        ax.set_xlim(min(allv) / 1.6, max(allv) * 1.6)     # one x range for both panels
        ax.xaxis.set_minor_formatter(NullFormatter())     # decade labels only
        ax.set_yticks(y)
        ax.set_yticklabels([NAMES[k] for k in g])
        ax.set_ylim(-0.6, len(g) - 0.4 + (2.6 if ax is axs[1] else 0))   # room for the legend inside the lower panel
    axs[1].set_xlabel(r"median $|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$")
    ps.legend(axs[1], "upper right")
    ps.save(fig, os.path.join(HERE, "figs", "dan_on_v4_axes"))
    json.dump({k: {c: {"median": v[0], "boot95": list(v[1]), "q16_84": list(v[2])} for c, v in d.items()}
               for k, d in st.items()}, open(os.path.join(HERE, "data", "dan_on_v4_axes_bars.json"), "w"), indent=1,
              default=float)
    for k in order:
        print(k, out["axes"][k]["summary"]["n"], {c: np.round(np.r_[v[0], v[1], v[2]], 3).tolist() for c, v in st[k].items()})



FINE = 100   # fine bins per drawn bin: the drawn edges nest in the stored grid, so the redraw is exact


def pp4_read():
    """PP4's pooled residual and its largest-gap probe's log|M|^2, as counts on a fine grid (the drawn bins are FINE-fold
    sums of them) plus the numbers the caption quotes."""
    ax_, d = "PP4", json.load(open(os.path.join(HERE, "data", "dan_on_v4.json")))
    pr = d["axes"][ax_]["summary"]["largest_gap_probe"]
    fd = {os.path.basename(f): f for f in glob.glob(f"{a.dan}/{ax_}/*.npz")}
    fv = {os.path.basename(f): f for f in glob.glob(f"{a.v4}/{ax_}/*.npz")}
    both = sorted(set(fd) & set(fv))
    assert len(both) == d["axes"][ax_]["summary"]["n"], (len(both), "probes differ from data/dan_on_v4.json")
    ev = {n: (read(fd[n]), read(fv[n])) for n in both}
    dd = np.concatenate([e[0][1] - e[0][0] for e in ev.values()])
    dv = np.concatenate([e[1][1] - e[1][0] for e in ev.values()])
    lo, hi = float(min(dd.min(), dv.min())), float(max(dd.max(), dv.max()))
    ed = np.linspace(lo, hi, 60 * FINE + 1)
    (t, qd), (_, qv) = ev[pr + ".npz"]
    lo2, hi2 = float(min(t.min(), qd.min(), qv.min())), float(max(t.max(), qd.max(), qv.max()))
    e2 = np.linspace(lo2, hi2, 40 * FINE + 1)
    h = lambda x, e: np.histogram(x, e)[0].tolist()
    print("PP4_JSON" + json.dumps({
        "probe": pr, "n_probes": len(both), "n_pooled": int(len(dd)), "n_events_probe": int(len(t)),
        "delta": {"lo": lo, "hi": hi, "dan": h(dd, ed), "v4": h(dv, ed)},
        "dist": {"lo": lo2, "hi": hi2, "truth": h(t, e2), "dan": h(qd, e2), "v4": h(qv, e2)},
        "probe_med_abs": {n[:-4]: [float(np.median(np.abs(e[0][1] - e[0][0]))), float(np.median(np.abs(e[1][1] - e[1][0])))]
                          for n, e in ev.items()},
        "probe_stats": {"median_shift_dan": float(np.median(qd - t)), "median_abs_dan": float(np.median(np.abs(qd - t))),
                        "median_abs_v4": float(np.median(np.abs(qv - t)))}}) + "PP4_JSON")


def pp4_change(h, d):
    """Per model, the median and largest |new/stored - 1| of the PP4 probes' median |log ratio|: the re-read against
    data/dan_on_v4.json (the 2026-11-30 reads, before the Laplacian PE basis fix 3a5ebbffe)."""
    P = d["axes"]["PP4"]["probes"]
    out = {}
    for i, c in enumerate(("dan", "v4")):
        r = np.array([abs(v[i] / P[n][c]["med_abs_log"] - 1) for n, v in h["probe_med_abs"].items() if n in P])
        out[c] = {"n": int(len(r)), "median": float(np.median(r)), "max": float(r.max())}
    return out


def pp4_draw():
    h = json.load(open(os.path.join(HERE, "data", "dan_on_v4_pp4_hist.json")))
    if "probe_med_abs" in h:
        print("PP4_CHANGE", json.dumps(pp4_change(h, json.load(open(os.path.join(HERE, "data", "dan_on_v4.json"))))))
    fold = lambda c, n: np.asarray(c).reshape(n, FINE).sum(1)
    D, T = h["delta"], h["dist"]
    e = np.linspace(D["lo"], D["hi"], 61)
    fig, ax = ps.figure()
    ax.stairs(fold(D["dan"], 60), e, color=ps.C.vermillion, label=DAN)
    ax.stairs(fold(D["v4"], 60), e, color=ps.C.blue, label=OURS)
    ax.set_yscale("log")
    pad = 0.06 * (D["hi"] - D["lo"])
    ax.set_xlim(D["lo"] - pad, D["hi"] + pad)
    ax.set_ylim(0.5, 1e8)     # the legend sits over the empty upper left; no decades above it
    ax.set_xlabel(r"$\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})$")
    ax.set_ylabel("events")
    ps.legend(ax, "upper left")
    ps.save(fig, os.path.join(HERE, "figs", "dan_on_v4_delta_PP4"))
    e = np.linspace(T["lo"], T["hi"], 41)
    tc = fold(T["truth"], 40)
    fig, ax = ps.figure()
    ps.true_pred_hist(ax, [{"label": lab, "edges": e, "pred": fold(T[k], 40), "truth": tc, "style": st}
                           for lab, k, st in ((DAN, "dan", {"color": ps.C.vermillion}),
                                              (OURS, "v4", {"color": ps.C.blue, "ls": "--", "lw": 1.6}))],
                      xlabel=r"$\log|\mathcal{M}|^2$")
    ax.set_ylim(top=ax.get_ylim()[1] * 300)
    pad = 0.06 * (T["hi"] - T["lo"])
    ax.set_xlim(T["lo"] - pad, T["hi"] + pad)   # every bin of every arm inside the frame
    ps.legend(ax, "upper left")
    ps.save(fig, os.path.join(HERE, "figs", "dan_on_v4_dist_PP4"))


if a.pp4_draw:
    pp4_draw()
    sys.exit(0)
if a.pp4_read:
    pp4_read()
    sys.exit(0)
if a.seed_spread:
    seed_spread()
    sys.exit(0)
if a.seen:
    seen_split()
    sys.exit(0)
if a.axes_only:
    draw_axes(json.load(open(os.path.join(HERE, "data", "dan_on_v4.json"))))
    sys.exit(0)
# the bar per axis: the larger catalogue's measured seed spread on that axis, else over all axes (source: the measured
# seed spread of data/dan_on_v4_seed_spread.json, made by --seed-spread @57f44e8a7 from the short runs' seed pairs;
# design of plan catalog_case step 3, passed 2026-11-30); no hard-coded threshold
sp = json.load(open(os.path.join(HERE, "data", "dan_on_v4_seed_spread.json")))
out = {"axes": {}, "dan": a.dan, "v4": a.v4}
data = {}
for ax_ in AXES:
    fd = {os.path.basename(f): f for f in glob.glob(f"{a.dan}/{ax_}/*.npz")}
    fv = {os.path.basename(f): f for f in glob.glob(f"{a.v4}/{ax_}/*.npz")}
    both = sorted(set(fd) & set(fv))
    if not both:
        print(f"{ax_}: no probe read by both ({len(fd)} Daniel's, {len(fv)} ours)")
        continue
    ev = {n: (read(fd[n]), read(fv[n])) for n in both}
    rec = {n[:-4]: {"dan": meas(*ev[n][0]), "v4": meas(*ev[n][1])} for n in both}
    r = np.array([v["dan"]["med_abs_log"] / v["v4"]["med_abs_log"] for v in rec.values()])
    rm = np.array([v["dan"]["mse"] / v["v4"]["mse"] for v in rec.values()])
    s = {"n": len(both), "only_dan": sorted(set(fd) - set(fv)), "only_v4_count": len(set(fv) - set(fd)),
         "median_dan": float(np.median([v["dan"]["med_abs_log"] for v in rec.values()])),
         "median_v4": float(np.median([v["v4"]["med_abs_log"] for v in rec.values()])),
         "ratio_median": float(np.median(r)), "share_dan_below": float(np.mean(r < 1)),
         "gap": float(np.median(np.abs(np.log10(r)))), "gap_mse": float(np.median(np.abs(np.log10(rm)))),
         "median_delta_dan": float(np.median([v["dan"]["med_abs_delta"] for v in rec.values()])),
         "median_delta_v4": float(np.median([v["v4"]["med_abs_delta"] for v in rec.values()]))}
    s["bar"] = max([sp[c]["axes"][ax_]["spread"] for c in ("v3", "v4") if ax_ in sp[c]["axes"]] or [sp["bar"]])
    s["verdict"] = "MOVES" if s["gap"] > s["bar"] else "LEVEL"
    s["largest_gap_probe"] = both[int(np.argmax(np.abs(np.log10(r))))][:-4]
    out["axes"][ax_] = {"summary": s, "probes": rec}
    data[ax_] = ev
    print(f"{ax_:5s} n={s['n']:4d} median|log| Daniel's {s['median_dan']:.3g} ours {s['median_v4']:.3g} "
          f"ratio {s['ratio_median']:.3g} gap {s['gap']:.3f} (MSE {s['gap_mse']:.3f}) Daniel's lower on "
          f"{100 * s['share_dan_below']:.0f}% -> {s['verdict']}")
if not out["axes"]:   # a run with no reads (SCRATCH unset, folders gone) never overwrites the stored result (2026-12-15)
    sys.exit("dan_on_v4: no axis read by both models: data/dan_on_v4.json left as it is")
os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "data", "dan_on_v4.json"), "w"), indent=1)

draw_axes(out)

for k, ev in data.items():
    dd = np.concatenate([e[0][1] - e[0][0] for e in ev.values()])
    dv = np.concatenate([e[1][1] - e[1][0] for e in ev.values()])
    lo, hi = min(dd.min(), dv.min()), max(dd.max(), dv.max())
    e = np.linspace(lo, hi, 61)
    fig, ax = ps.figure()
    ax.hist(dd, e, histtype="step", color=ps.C.vermillion, label=DAN)
    ax.hist(dv, e, histtype="step", color=ps.C.blue, label=OURS)
    ax.set_yscale("log")
    pad = 0.06 * (hi - lo)        # the edge tick labels stay on the canvas (every event is inside the bins)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_xlabel(r"$\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})$")
    ax.set_ylabel("events")
    ps.legend(ax, "upper left")
    ps.save(fig, os.path.join(HERE, "figs", f"dan_on_v4_delta_{k}"))
    n = out["axes"][k]["summary"]["largest_gap_probe"] + ".npz"
    (t, qd), (_, qv) = ev[n]
    e = np.linspace(min(t.min(), qd.min(), qv.min()), max(t.max(), qd.max(), qv.max()), 41)
    tc = np.histogram(t, e)[0]
    fig, ax = ps.figure()
    ps.true_pred_hist(ax, [{"label": lab, "edges": e, "pred": np.histogram(q, e)[0], "truth": tc, "style": {"color": c}}
                           for lab, q, c in ((DAN, qd, ps.C.vermillion), (OURS, qv, ps.C.blue))],
                      xlabel=r"$\log|\mathcal{M}|^2$")
    ax.set_ylim(top=ax.get_ylim()[1] * 300)     # room for the legend above the histograms (log y)
    ps.legend(ax, "upper left")
    ps.save(fig, os.path.join(HERE, "figs", f"dan_on_v4_dist_{k}"))
