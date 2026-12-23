#!/usr/bin/env python3
"""Figures of the KIT hard phase-space benchmark: per process, each arm's KIT log10-MSE per hard_test stratum and its
median predicted log10|M|^2 against the truth's, along the stratum family's singular variable.

    python tools/kit_figures.py collect <run dir>[=<KIT run name>] ... > out.txt     (on the site: reads the runs and the KIT files)
    python tools/kit_figures.py scores <run dir> ... --commit <sha> | sed -n 's/^KITSCORES //p' > analysis/kit_benchmark/data/rerun_final/kit_result_seeds34.json   (on the site: the benchmark's own scores)
    python tools/kit_figures.py plot <collected.json> [--out analysis/kit_benchmark/figs]
    python tools/kit_figures.py protocolB <collected.json> --out <base>   (protocol B vs bulk-only, slide-8 layout)

collect, per run dir (runs/kit/kit_<mode>_<file>_<target>_n<N>_t<T>[_tag]): its kit_benchmark/kit_result.json
(KIT's src/evaluate.py numbers, through tools/kit_predict.py) and predictions.h5, and the KIT file's truth and
singular_var per hard_test event. Per stratum: log-MSE, bias, the median of singular_var (the x of the MSE figure).
Per family (stratum name without its two bin edges), events of all its strata in bins of 4 per decade of
singular_var: the median truth and median prediction of log10|M|^2. Per process: the reference line, the log10-MSE of
the truth clipped to its bulk_train [0.5%, 99.5%] range (tools/kit_target_slope.py's plain_edge): a model exact inside
the training range and flat at its edge outside it (zero in a bin whose truth stays inside the range); and the same
binned truth median. Prints one line 'KITFIG <json>'.

plot: one file per process and figure kind, one panel per family and the legend in a spare cell:
  kit_mse_<file>_<target>_{a,b,...}     log10-MSE per stratum against the median singular_var, one curve per arm,
                                        Bakar's reference MLP (slide 9) at its deepest bin, the reference line
  kit_median_<file>_<target>_{a,b,...}  median log10|M|^2 per bin, truth and each arm
"""
import argparse
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Off-scale rule of the KIT figures (Joaquin 2026-11-17: a bad model far off must not squash the good ones): an
# MSE(log10|M|^2) axis stops at YCAP (an error of 10 decades); a value beyond an axis limit is drawn on the edge as a
# hollow triangle pointing the way the value lies, the most extreme of each curve printed beside it, and the legend gets an "off the scale" entry
YCAP = 1e2
OFF = "off the scale, value printed"
# one name, colour (a plot_style C name, or matplotlib's), marker and line style per model in every KIT figure
# (Joaquin 2026-11-26: the deck's figures coherent); tools/kit_vs_mlp.py and tools/kit_bakar_figs.py draw from it
MODELS = {"truth": ("truth", "k", None, "-"),
          "factor": ("transformer + asymptotic factor", "blue", "o", "-"),
          "scratch": ("transformer", "vermillion", "s", "-"),
          # the transformer on the emission-scale target (target_physics_factor, dim_ref qperp; kit_zoom, D598)
          "emission": ("transformer, eikonal factor", "orange", "D", "-"),
          # the same target at the factor runs' inputs and HPs (step 38, D600: the factor's one-change control)
          "emis_m": ("transformer, eikonal factor,\nthe factor's hyperparameters", "sky", "P", "--"),
          "MLP thr": ("MLP, log invariants\n" + r"and $\log(s_{t\bar t}-4m_t^2)$", "purple", "^", "--"),
          "MLP log": ("MLP, log invariants", "green", "^", "--"),
          "MLP raw": ("MLP, raw invariants", "grey", "x", ":"),
          "B": ("hard points added", "green", "D", "-"),        # protocol B (KIT_FROM = an A2 run, hard_train added)
          "B_bulk": ("bulk only", "orange", "o", "--"),       # its control: the same continuation, bulk only
          # the fair one-loop protocol (kit_benchmark step 24): the A2 model fine-tuned from the fair pretraining, the
          # same model from scratch, and Bakar's baseline (the transformer without the factor on V/B, exact Born)
          "FT": ("fine-tuned", "sky", "v", "-"),
          "FTlr": (r"fine-tuned, lr scale $0.126$", "sky", "*", "none"),  # fair one-loop D=1e3 rerun
          "FT01": (r"fine-tuned, lr scale $0.1$", "purple", "v", "--"),   # the same fine-tune at a tenth of the lr
          "FT05": (r"fine-tuned, lr scale $0.5$", "orange", "v", "--"),   # held-out uug: the half-lr rerun (step 34)
          "FTS": ("fine-tuned, searched", "green", "*", "-"),  # held-out qqg: the best of the 16-trial FT search (steps 34b/36)
          "SCR": ("from scratch", "blue", "o", "-"),
          "VB": ("from scratch on $V/B$,\nexact Born", "vermillion", "s", "--")}


def model_style(key):
    """(name, colour, marker, line style) of a MODELS key"""
    import plot_style as ps
    name, c, mk, ls = MODELS[key]
    return name, getattr(ps.C, c, c), mk, ls


def clip_plot(ax, x, y, lo, hi, fmt, **kw):
    """ax.plot(x, y, **kw) with y clipped to [lo, hi]; clipped points hollow, the most extreme one labelled fmt(value)
    (fmt None: no label, the paper's figures carry no in-panel text and the caption gives the value). True when a point
    was clipped."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    yc = np.clip(y, lo, hi)
    line, = ax.plot(x, yc, **kw)
    out = np.flatnonzero(y != yc)
    if not out.size:
        return False
    for side, mk in ((y > hi, "^"), (y < lo, "v")):   # the arrow's way: where the value lies
        if side.any():
            ax.plot(x[side], yc[side], ls="", marker=mk, color=line.get_color(), mfc="white", zorder=line.get_zorder() + 1)
    if fmt is None:
        return True
    i = out[np.argmax(np.abs(np.log10(y[out] / yc[out]) if ax.get_yscale() == "log" else y[out] - yc[out]))]
    top = y[i] > hi
    ax.annotate(fmt(y[i]), (x[i], yc[i]), textcoords="offset points", xytext=(-4, -12 if top else 4), ha="right",
                color=line.get_color())
    return True


def off_entry(ax, label=OFF):
    """the legend entry of clip_plot's hollow markers (an empty line: no data)"""
    ax.plot([], [], ls="", marker="^", color="0.4", mfc="white", label=label)


def sci(v):
    """a value as a power of ten in mathtext, e.g. 3x10^4"""
    e = int(np.floor(np.log10(v)))
    return rf"${v / 10 ** e:.0f}\times10^{{{e}}}$"


RUN_RE = re.compile(r"kit_(?P<mode>A_ft|A|B_bulk|B)_(?P<file>(?:fa_)?ee_[a-z]+)_(?P<target>[a-z0-9_]+?)_n(?P<n>\d+)_t(?P<t>\d+)"
                    r"(?:_(?P<tag>.+))?$")

# Bakar's reference MLP (3 x 128, 1e5 bulk events), slide 9 of the KIT benchmark slides: log-MSE of log10|M|^2 in the
# deepest bin of a family, log-invariant and raw-invariant inputs; {(file, target, family): (bin lo, bin hi, log, raw)}
MLP = {("ee_uug", "me2", "soft_x"): (1e-7, 1e-6, 0.32, 89.0),
       ("ee_uug", "me2", "coll_y"): (1e-7, 1e-6, 0.11, 18.0),
       ("ee_uugg", "me2", "soft_x"): (1e-7, 1e-6, 0.40, 97.0),
       ("ee_uugg", "me2", "coll_qg_y"): (1e-7, 1e-6, 0.08, 17.0),
       ("ee_uugg", "me2", "coll_gg_y"): (1e-7, 1e-6, 0.05, 18.0),
       ("ee_tt", "virt_finite", "threshold_beta"): (1e-4, 1e-3, 7.8, 8.0),
       ("ee_tt", "virt_finite", "sudakov_sqrts"): (15e3, 50e3, 0.05, 4.2e4)}


def _split(stratum):
    """(family, [bin edges]) of a stratum name: its trailing numeric tokens are the edges (one for a fixed-y set)"""
    tok = stratum.split("_")
    k = len(tok)
    while k > 0:
        try:
            float(tok[k - 1])
        except ValueError:
            break
        k -= 1
    return "_".join(tok[:k]), [float(t) for t in tok[k:]]


def family(stratum):
    return _split(stratum)[0]


def edges(stratum):
    e = _split(stratum)[1]
    return e[0], e[-1]


def truth(g, ds, target):
    """log10 truth of a KIT group: the dataset the prediction is named after, else log10|raw target|"""
    if ds in g:
        return np.asarray(g[ds][:], np.float64)
    return np.log10(np.abs(np.asarray(g[target][:], np.float64)))


def scores(run_dirs, commit):
    """the benchmark's own scores of every run as its evaluate.py wrote them (kit_result.json: strata and slopes), one
    'KITSCORES <json>' line; analysis/kit_benchmark/final_scalars.py reads it"""
    runs = {}
    for rd in run_dirs:
        res = json.load(open(os.path.join(rd, "kit_benchmark", "kit_result.json")))
        runs[os.path.basename(rd.rstrip("/"))] = {k: res[k] for k in ("strata", "slopes")}
    print("KITSCORES " + json.dumps({"command": f"python tools/kit_figures.py scores {' '.join(run_dirs)} @{commit}", "runs": runs}))


def collect(run_dirs):
    import h5py
    from tools import kit_hardps as kh
    out = {"runs": {}, "truth": {}}
    for rd in run_dirs:
        # <dir>=<name>: a run dir not named as a KIT run (a kit_hpo trial scored as a control) under a KIT run name
        rd, _, alias = rd.partition("=")
        alias = alias or os.path.basename(rd.rstrip("/"))
        m = RUN_RE.match(alias)
        if not m:
            raise SystemExit(f"not a KIT run dir: {rd}")
        stem, target = m["file"], m["target"]
        res = json.load(open(os.path.join(rd, "kit_benchmark", "kit_result.json")))
        h5 = kh.h5_path(stem)
        key = f"{stem}/{target}"
        fams = {}
        strata = {}
        with h5py.File(h5, "r") as f, h5py.File(os.path.join(rd, "kit_benchmark", "predictions.h5"), "r") as p:
            for name, r in res["strata"].items():
                split, st, ds = name.split("/")
                if split != "hard_test":
                    strata[name] = dict(r)
                    continue
                g = f[f"hard_test/{st}"]
                t = truth(g, ds, target)
                dsname = ds
                y = np.asarray(p[f"hard_test/{st}/{ds}"][:], np.float64)
                sv = (np.asarray(g["singular_var"][:], np.float64) if "singular_var" in g
                      else np.full(len(t), np.sqrt(np.prod(edges(st)))))
                # med: median signed error (prediction - truth, log10|M|^2), the kit_benchmark design's outcome measure
                strata[name] = dict(r, x=float(np.median(sv)), lo=edges(st)[0], hi=edges(st)[1],
                                    med=float(np.median(y - t)))
                assert len(t) == len(y), (name, len(t), len(y))
                fams.setdefault(family(st), []).append((sv, t, y, st))
            if key not in out["truth"]:
                b = f["bulk_train/bulk"]
                tb = truth(b, dsname, target)[:200000]
                lo, hi = np.quantile(tb, [0.005, 0.995])
                floor, tmed = {}, {}
                for fam, parts in fams.items():
                    for sv, t, _, st in parts:
                        floor[st] = {"x": float(np.median(sv)), "mse": float(np.mean((np.clip(t, lo, hi) - t) ** 2))}
                out["truth"][key] = {"bulk_range": [float(lo), float(hi)], "floor": floor, "median": tmed}
        meds = {}
        for fam, parts in fams.items():
            sv = np.concatenate([q[0] for q in parts])
            t = np.concatenate([q[1] for q in parts])
            y = np.concatenate([q[2] for q in parts])
            lx = np.log10(sv)
            bins = np.arange(np.floor(lx.min() * 4) / 4, lx.max() + 0.25, 0.25)
            idx = np.digitize(lx, bins)
            rows = []
            for i in np.unique(idx):
                s = idx == i
                if s.sum() >= 50:
                    rows.append([float(np.median(sv[s])), float(np.median(t[s])), float(np.median(y[s])),
                                 int(s.sum())])
            meds[fam] = rows
            out["truth"][key]["median"].setdefault(fam, [[r[0], r[1]] for r in rows])
        out["runs"][alias] = {
            "mode": m["mode"], "file": stem, "target": target, "n": int(m["n"]), "steps": int(m["t"]),
            "tag": m["tag"] or "", "strata": strata, "slopes": res.get("slopes", {}), "medians": meds}
    print("KITFIG " + json.dumps(out))


PROC = {("ee_tt", "virt_finite"): r"$t\bar t$ virtual", ("ee_tt", "born"): r"$t\bar t$ Born",
        ("ee_uug", "me2"): r"$u\bar u g$", ("ee_uugg", "me2"): r"$u\bar u gg$"}
XLAB = {"threshold_beta": r"top velocity $\beta$", "sudakov_sqrts": r"$\sqrt{s}$ [GeV]",
        "soft_x": r"soft gluon $x=2E_g/\sqrt{s}$", "coll_y": r"collinear $y=s_{qg}/s$",
        "coll_qg_y": r"quark-gluon collinear $y=s_{qg}/s$", "coll_gg_y": r"gluon-gluon collinear $y=s_{gg}/s$",
        "azimuth_gg_y": r"$g\to gg$ collinear $y=s_{gg}/s$"}


# input-representation arms (D374, model.input_*): tag -> legend symbol, one line, defined in the caption
# (soft: soft log rescale; log s_ij: log(s_ij/s) pair inputs; log beta^2: of massive pairs; factor: the asymptotic
# factor A of log|M|^2 = log A + g; plain: plain target; P_k(L): the learned log-invariant polynomial on the output;
# FT: fine-tuned from the held-out catalog parent, +LO / +1L: with LO / one-loop tops near threshold)
INPUT_ARMS = {"pairlogs": r"$\log s_{ij}$", "softrescale": "soft", "locallogs": "local logs",
              "softpair": r"soft, $\log s_{ij}$",
              "softpairthr": r"soft, $\log s_{ij}$, $\log\beta^2$",
              "softpairthr_vbeta": r"$\log\beta^2$, target $V\beta$",
              "softpair_rezero": "ReZero",
              "softpair_scalars": "MLP inputs", "softpairthr_scalars": "MLP inputs",
              "softpair_plain": "plain",
              "softpair_plain_logskip": r"plain, $P_2(L)$", "softpair_plain_logskiplin": r"plain, $P_1(L)$",
              "softpairthr_logskip": r"$\log\beta^2$, $P_2(L)$", "softpairthr_logskiplin": r"$\log\beta^2$, $P_1(L)$",
              "softpair_asym": "factor", "softpair_plain_asym": "factor",
              "softpairthr_asym_plainlog": r"factor, $\log\beta^2$",
              "asym_cont": r"factor, $\gamma\leq4$", "asym_cont_plainlog": r"factor, $\gamma\leq4$",
              # steps 14/19/21 at the kit_hpo chosen HPs (tags hpo_<arm>; the hpo_ prefix is dropped for the legend)
              "asym_cont_sud1": r"factor+log, $\gamma\leq4$",
              "softpair_plain_divform": "div-form", "softpair_plain_rezero": "plain, ReZero",
              "softpairthr_divform": r"div-form, $\log\beta^2$", "softpairthr_rezero": r"ReZero, $\log\beta^2$",
              # step 22: each arm at its own 16-trial search's chosen HPs (best against best)
              "softpairthr_divform_searched": r"div-form searched, $\log\beta^2$",
              "softpairthr_rezero_searched": r"ReZero searched, $\log\beta^2$",
              "ftr5own": "FT", "ftr5thrown": "FT+LO", "ftr5thrbetaown": r"FT+LO+$\beta$",
              "ftr5thrloopown": "FT+1L", "ftr5thrloopbetaown": r"FT+1L+$\beta$"}


# short legend symbols (--short; the caption defines them): steps 14/17/19/21 at the kit_hpo chosen HPs
SHORT = {"softpair_plain": "scratch", "softpair": "scratch", "softpairthr": r"scratch+$\beta$",
         "asym_cont": "factor", "asym_cont_sud1": "factor+log",
         "softpair_plain_divform": "div-form", "softpairthr_divform": "div-form",
         "softpair_plain_rezero": "ReZero", "softpairthr_rezero": "ReZero",
         "softpairthr_divform_searched": "div-form searched", "softpairthr_rezero_searched": "ReZero searched",
         "ftr5own": "FT", "ftr5own_search": "FT searched", "ftr5thrown": "FT+LO", "ftr5thrbetaown": r"FT+LO+$\beta$",
         "ftr5thrloopown": "FT+1L", "ftr5thrloopbetaown": r"FT+1L+$\beta$"}


def arm_label(r, with_n=True, short=False):
    """the legend symbol of a run, one line, defined in the caption: how it was trained, the bulk size (left out when
    every curve of the figure has the same one), its inputs; short: the SHORT symbol"""
    if short:
        return SHORT[r["tag"].removeprefix("hpo_")]
    tag = r["tag"].removeprefix("hpo_")
    lr = tag.endswith("lr0p1")      # the A_ft design's lr-axis check (KIT_LR_SCALE=0.1)
    tag = tag[:-len("lr0p1")].rstrip("_") if lr else tag
    how = {"A": "", "A_ft": "FT", "B": "+hard", "B_bulk": "+bulk"}[r["mode"]]     # from scratch: no prefix
    inputs = {"offoff": "no off-shell", "nooffshell": "no off-shell", "plain": "plain"}.get(tag, INPUT_ARMS.get(tag, ""))
    n = (r"$10^5$" if r["n"] == 100000 else r"$9\times10^5$") if with_n else ""
    parts = [how if not inputs.startswith("FT") else "", n, inputs or ("scratch" if not how else ""), r"lr$\times0.1$" if lr else ""]
    return ", ".join(p for p in parts if p)


def _grid(ps, n):
    """One figure for n family panels plus a spare cell for the legend (one file, legend inside; fa-figures):
    (fig, panel axes, legend cell)."""
    cells = n + 1
    nc = 1 if cells == 3 else min(cells, 2)   # three columns run past the printable width, 2x2 would leave a hole
    nr = -(-cells // nc)
    fig, axs = ps.figure(ncols=nc, nrows=nr)
    axs = list(np.ravel(axs))
    for a in axs[cells:]:
        a.set_axis_off()
    return fig, axs[:n], axs[n]


def plot(path, outdir, prefix="", split_offshell=False, short=False):
    import plot_style as ps
    from matplotlib.ticker import NullFormatter
    d = json.load(open(path))
    os.makedirs(outdir, exist_ok=True)
    colors = [ps.C.blue, ps.C.vermillion, ps.C.green, ps.C.orange, ps.C.purple, ps.C.sky]
    by_proc = {}
    for name, r in sorted(d["runs"].items()):
        off = split_offshell and r["tag"] in ("offoff", "nooffshell")
        by_proc.setdefault((r["file"], r["target"], off), []).append((name, r))
    written = []
    for (stem, target, off), runs in sorted(by_proc.items()):
        tr = d["truth"][f"{stem}/{target}"]
        fams = sorted({family(k.split("/")[1]) for _, r in runs for k in r["strata"] if k.startswith("hard_test/")})
        if off:     # every curve of this figure has the off-shellness input off: the caption says so, not the legend
            runs = [(nm, dict(r, tag="")) for nm, r in runs]
        with_n = len({r["n"] for _, r in runs}) > 1
        arms = [(arm_label(r, with_n, short), colors[i % len(colors)], r) for i, (_, r) in enumerate(runs)]
        ls = {}
        if len(runs) > len(colors):   # colours would repeat: a fine-tune takes its scratch twin's colour, dashed (lr x0.1 dotted)
            twin = {(r["n"], r["tag"]): c for _, c, r in arms if r["mode"] == "A"}
            # yellow only here, as a 7th colour: cycling the six repeated a colour on two arms (11c set, 2026-11-12)
            free = iter([c for c in colors + [ps.C.yellow] if c not in twin.values()] * 2)
            for i, (lab, c, r) in enumerate(arms):
                if r["mode"] == "A_ft":
                    lr = r["tag"].endswith("lr0p1")
                    key = (r["n"], r["tag"][:-len("lr0p1")].rstrip("_") if lr else r["tag"])
                    arms[i] = (lab, twin.get(key) or next(free), r)
                    ls[id(r)] = ":" if lr else "--"
                elif r["mode"] != "A":
                    arms[i] = (lab, next(free), r)
        base = f"{stem}_{target}" + ("_nooffshell" if off else "")
        # (1) log10-MSE per stratum
        fig, axs, cell = _grid(ps, len(fams))
        for ax, fam in zip(axs, fams):
            for lab, c, r in arms:
                pts = sorted((v["x"], v["logmse"]) for k, v in r["strata"].items()
                             if k.startswith("hard_test/") and family(k.split("/")[1]) == fam)
                ax.plot(*zip(*pts), "o", ls=ls.get(id(r), "-"), color=c, label=lab)
            fl = sorted((v["x"], v["mse"]) for st, v in tr["floor"].items() if family(st) == fam)
            if any(m > 0 for _, m in fl):   # zero in every bin (truth inside the training range): not drawn, no entry
                ax.plot(*zip(*fl), "--", color=ps.C.grey, label="truth clipped to its bulk range")
            ref = MLP.get((stem, target, fam))
            if ref:
                x = np.sqrt(ref[0] * ref[1])
                ax.plot([x], [ref[2]], "*", color="k", label="KIT MLP, log inputs")
                ax.plot([x], [ref[3]], "x", color="k", label="KIT MLP, raw inputs")
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_yscale("log")
            ax.set_xlabel(XLAB.get(fam, fam.replace("_", " ")))
            ax.set_ylabel(r"MSE$(\log_{10}|\mathcal{M}|^2)$")
            ps.process_label(ax, PROC.get((stem, target), stem))
        ps.legend_cell(cell, axs, fontsize=ps.LEGEND_MIN_PT)
        written.append(ps.save(fig, os.path.join(outdir, f"kit_mse_{prefix}{base}")))
        # (2) median predicted vs truth log10|M|^2
        fig, axs, cell = _grid(ps, len(fams))
        for ax, fam in zip(axs, fams):
            tm = tr["median"].get(fam, [])
            if tm:
                ax.plot(*zip(*tm), "-", color="k", label="truth")
            for lab, c, r in arms:
                rows = r["medians"].get(fam, [])
                if rows:
                    ax.plot([q[0] for q in rows], [q[2] for q in rows], "o", ls=ls.get(id(r), "-"), color=c, label=lab)
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel(XLAB.get(fam, fam.replace("_", " ")))
            ax.set_ylabel(r"median $\log_{10}|\mathcal{M}|^2$")
            ps.process_label(ax, PROC.get((stem, target), stem))
        ps.legend_cell(cell, axs, fontsize=ps.LEGEND_MIN_PT)
        written.append(ps.save(fig, os.path.join(outdir, f"kit_median_{prefix}{base}")))
    for w in written:
        print(w)


# summary: deepest-bin MSE per family, one panel per process (families grouped by process), one file
FAMS = {("ee_uug", "me2"): [("coll_y", "collinear"), ("soft_x", "soft")],
        ("ee_uugg", "me2"): [("coll_gg_y", "gg coll."), ("coll_qg_y", "qg coll."), ("soft_x", "soft")],
        ("ee_tt", "virt_finite"): [("threshold_beta", "threshold"), ("sudakov_sqrts", "high energy")]}
SUMMARY_PROC = {("ee_uug", "me2"): r"$e^+e^-\to u\bar u g$", ("ee_uugg", "me2"): r"$e^+e^-\to u\bar u gg$",
                ("ee_tt", "virt_finite"): r"$e^+e^-\to t\bar t$, one loop"}
# the fine-tunes in two markers by parent (none fixes a limit): the held-out parent keeps every other top class
# (recipes/gen_datasaving_parent.py), so only e+e- > t t~ is out; the other four add threshold-sampled tops
FT_HELD = "fine-tuned, $e^+e^-\\to t\\bar t$\nnot in pretraining (2 runs)"
FT_TOPS = "fine-tuned, threshold tops\nadded to pretraining (4 runs)"
# each arm in plain words, the same name as in tools/kit_vs_mlp.py (Joaquin 2026-11-17: a figure reads on its own)
WORDS = {"scratch": "transformer", r"scratch+$\beta$": "transformer",
         "scratch-nobeta": r"transformer without $\log\beta^2$ input",
         "factor": "transformer + asymptotic factor", "factor+log": "asymptotic factor + single log",
         "div-form": "divergence-form inputs", "ReZero": "ReZero layers",
         "FT": "fine-tuned", "FT searched": "fine-tuned, searched",
         "FT+LO": "fine-tuned, LO tops in pretraining", r"FT+LO+$\beta$": r"fine-tuned, LO tops, $\log\beta^2$",
         "FT+1L": "fine-tuned, LO and one-loop tops", r"FT+1L+$\beta$": "fine-tuned, LO and one-loop tops,\n"
                                                                         r"$\log\beta^2$"}


def summary(paths, out):
    """the deepest-bin MSE of every arm and control of kit_readout --verdict jsons, per family: one canvas, a panel per
    process and the legend in the spare cell"""
    import plot_style as ps
    d = {k: v for path in paths for k, v in json.load(open(path)).items()}
    vals = {}   # (file, target) -> {tag: {family: logmse}}
    for pair, v in d.items():
        for name, key in zip(pair.split(" vs "), ("logmse", "logmse_ref")):
            m = RUN_RE.match(name)
            for fam, x in v["families"].items():
                vals.setdefault((m["file"], m["target"]), {}).setdefault(m["tag"].removeprefix("hpo_"), {})[fam] = x[key]
    procs = [p for p in FAMS if p in vals]
    # one style per arm across the panels, the transformers' and the MLP's as MODELS; green and purple left to the
    # MLPs; the fine-tunes share hollow black markers, one shape per parent
    C = ps.C
    sty = {"scratch": (C.vermillion, "s"), r"scratch+$\beta$": (C.vermillion, "s"), "scratch-nobeta": (C.orange, "s"),
           "factor": (C.blue, "o"), "factor+log": (C.sky, "o"), "div-form": (C.orange, "D"), "ReZero": (C.sky, "P"),
           "FT": ("k", "v"), "FT searched": ("k", "v"), "FT+LO": ("k", "d"), r"FT+LO+$\beta$": ("k", "d"), "FT+1L": ("k", "d"),
           r"FT+1L+$\beta$": ("k", "d")}
    sym = lambda p, t: "scratch-nobeta" if p[0] == "ee_tt" and t == "softpair" else SHORT[t]
    fig, axs = ps.figure(ncols=2, nrows=2)
    axs = list(np.ravel(axs))
    clipped, labs = False, set()
    for ax, p in zip(axs, procs):
        order = list(sty)
        fams, arms = FAMS[p], sorted(vals[p], key=lambda t: order.index(sym(p, t)))
        w = 0.7 / len(arms)
        for j, t in enumerate(arms):
            xs = [(i - 0.35 + w * (j + 0.5), vals[p][t][f]) for i, (f, _) in enumerate(fams) if f in vals[p][t]]
            c, mk = sty[sym(p, t)]
            ft = sym(p, t).startswith("FT")
            lab = (FT_HELD if sym(p, t) in ("FT", "FT searched") else FT_TOPS) if ft else WORDS[sym(p, t)]
            clipped |= clip_plot(ax, *zip(*xs), 0, YCAP, sci, ls="", marker=mk, color=c, mfc="none" if ft else c,
                                 label=lab if lab not in labs else None)
            labs.add(lab)
            print(f"DEEPEST {p[0]} {WORDS[sym(p, t)]!r}: " + ", ".join(f"{f} {vals[p][t][f]:.3g}" for f, _ in fams
                                                                       if f in vals[p][t]))
        ref = [(i, MLP[(*p, f)][2]) for i, (f, _) in enumerate(fams) if (*p, f) in MLP]
        mlp, mc, _, mls = model_style("MLP log")   # green and dashed, as on every KIT figure (MODELS)
        ax.hlines([y for _, y in ref], [i - 0.4 for i, _ in ref], [i + 0.4 for i, _ in ref], color=mc, ls=mls,
                  label=mlp)
        ax.set_xticks(range(len(fams)), [lab for _, lab in fams])
        ax.set_xlim(-0.6, len(fams) - 0.4)
        ax.set_yscale("log")
        ax.set_ylabel(r"MSE$(\log_{10}|\mathcal{M}|^2)$")
        ps.process_label(ax, SUMMARY_PROC[p])
        # a quarter of the span clear above the highest marker (make_room tests marker centres only)
        ys = [min(y, YCAP) for t in arms for y in vals[p][t].values()] + [y for _, y in ref]
        lo, hi = np.log10(min(ys)), np.log10(max(ys))
        ax.set_ylim(10 ** (lo - 0.1 * (hi - lo)), 10 ** (hi + 0.25 * (hi - lo)))
    if clipped:
        off_entry(axs[len(procs) - 1])   # last in the legend
    ps.legend_cell(axs[3], axs[:3], fontsize=ps.LEGEND_MIN_PT)
    print(ps.save(fig, out))
    # the numbers for % claim: lines (tools/verify_claims.py reads the last JSON line): MSE(log10|M|^2) in the deepest
    # bin, by process, run tag and family
    print(json.dumps({"deepest": {f"{p[0]}_{p[1]}": vals[p] for p in procs},
                      "mlp": {f"{p[0]}_{p[1]}": {f: MLP[(*p, f)][2] for f, _ in FAMS[p] if (*p, f) in MLP} for p in procs}}))


def protocol_b(path, out):
    """Protocol B of the A2 models in the layout of Bakar's slide 8 (the KIT reply deck): one figure per process
    (<out>_<file>), one panel per hard family, log-MSE per stratum against the stratum's median singular variable for
    the continuation with hard points (mode B) and on bulk only (B_bulk); each run's bulk_test log-MSE dotted, same
    colour; the legend inside the first panel."""
    import plot_style as ps
    from matplotlib.ticker import NullFormatter
    fams = {"ee_uug": ("coll_y", "soft_x"), "ee_uugg": ("coll_gg_y", "coll_qg_y", "soft_x", "azimuth_gg_y"),
            "ee_tt": ("threshold_beta", "sudakov_sqrts")}
    runs = {(r["file"], r["mode"]): r for r in d_runs(path) if r["mode"] in ("B", "B_bulk")}
    for stem, fl in fams.items():
        fig, axs = ps.figure(2, len(fl) // 2, squeeze=False)
        for ax, fam in zip(axs.flat, fl):
            for mode in ("B_bulk", "B"):
                r = runs[(stem, mode)]
                name, c, mk, ls = model_style(mode)
                st = sorted((v["x"], v["logmse"]) for k, v in r["strata"].items()
                            if k.startswith("hard_test/") and family(k.split("/")[1]) == fam)
                ax.plot([x for x, _ in st], [y for _, y in st], color=c, marker=mk, ls=ls, label=name)
                ax.axhline(next(v["logmse"] for k, v in r["strata"].items() if k.startswith("bulk_test/")),
                           color=c, ls=":")
            ax.set_xscale("log"); ax.set_yscale("log"); ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel(XLAB[fam]); ax.set_ylabel(r"MSE$(\log_{10}|\mathcal{M}|^2)$")
            ps.process_label(ax, PROC[(stem, "virt_finite" if stem == "ee_tt" else "me2")])
        first = axs.flat[0]
        first.plot([], [], color=ps.C.grey, ls=":", label="bulk test")
        ps.legend(first, "upper left"); ps.make_room(first)
        print("saved", ps.save(fig, f"{out}_{stem}"))


def fairnlo_fig(path, out):
    """The fair one-loop protocol on e+e- -> t t~ virtual (kit_benchmark step 24, design 2026-11-26 02:27): <out>, KIT
    log-MSE against D_train on bulk_test and the deepest threshold and Sudakov strata, fine-tuned (tag fairnlo_ftfix_d<D>,
    step 35's reruns after the asym_sd fix ff4f2e0cf; the void fairnlo_ft_d<D> stay in the data, not drawn),
    from scratch (fairnlo_scra2_d<D>) and V/B with exact Born (fairnlo_vb_d<D>); a fine-tune rerun at another lr scale
    (tag fairnlo_ftfix_d<D>_lsmed) hollow beside its D. <out>_d10000: per stratum against the singular variable at 1e4."""
    import re
    import plot_style as ps
    from matplotlib.ticker import NullFormatter
    from tools.kit_readout import deepest
    runs = {}
    for r in d_runs(path):
        m = re.fullmatch(r"fairnlo_(ftfix|scra2|vb)_d(\d+)(_lsmed)?", r["tag"])
        if m:
            runs[({"ftfix": "FT", "scra2": "SCR", "vb": "VB"}[m[1]], int(m[2]), bool(m[3]))] = r
    bulk = lambda r: next(v["logmse"] for k, v in r["strata"].items() if k.startswith("bulk_test/"))
    cells = (("bulk", r"bulk test", bulk),
             ("threshold_beta", r"threshold, $10^{-4}<\beta<10^{-3}$", lambda r: deepest(r["strata"])["threshold_beta"][2]),
             ("sudakov_sqrts", r"Sudakov, $15<\sqrt{s}<50$ TeV", lambda r: deepest(r["strata"])["sudakov_sqrts"][2]))
    fig, axs = ps.figure(2, 2)
    for ax, (fam, lab, val) in zip(axs.flat, cells):
        for key in ("FT", "SCR", "VB"):
            name, c, mk, ls = model_style(key)
            ds = sorted(d for k, d, x in runs if k == key and not x)
            ax.plot(ds, [val(runs[(key, d, False)]) for d in ds], color=c, marker=mk, ls=ls, label=name)
            for d in sorted(d for k, d, x in runs if k == key and x):
                ax.plot([d], [val(runs[(key, d, True)])], color=c, marker=mk, ls="none", mfc="none",
                        label=name + r", lr scale $0.126$" if fam == "bulk" else None)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"training events $D_{\rm train}$"); ax.set_ylabel(r"MSE$(\log|\mathcal{M}|^2)$")
        ps.process_label(ax, PROC[("ee_tt", "virt_finite")])   # the panel's stratum (lab) goes in the caption
    ps.legend_cell(axs.flat[3], [axs.flat[0]])
    print("saved", ps.save(fig, out))
    fig, axs = ps.figure(2, 1, squeeze=False)
    for ax, fam in zip(axs.flat, ("threshold_beta", "sudakov_sqrts")):
        for key in ("FT", "SCR", "VB"):
            name, c, mk, ls = model_style(key)
            r = runs[(key, 10000, False)]
            st = sorted((v["x"], v["logmse"]) for k, v in r["strata"].items()
                        if k.startswith("hard_test/") and family(k.split("/")[1]) == fam)
            ax.plot([x for x, _ in st], [y for _, y in st], color=c, marker=mk, ls=ls, label=name)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(XLAB[fam]); ax.set_ylabel(r"MSE$(\log|\mathcal{M}|^2)$")
        ps.process_label(ax, PROC[("ee_tt", "virt_finite")])
    ps.legend(axs.flat[0], "upper left"); ps.make_room(axs.flat[0])
    print("saved", ps.save(fig, out + "_d10000"))


def fairnlo_slide10_fig(path, out):
    """Bakar's slide-10 metrics of the fair one-loop protocol on e+e- -> t t~ virtual (step 24's runs, as fairnlo_fig):
    <out>_<stratum> for bulk_test and the deepest threshold and Sudakov strata, one panel per metric (log-MSE, |bias|,
    99th percentile of |pred - truth|, |M|^2-weighted relative error) against D_train, fine-tuned, from scratch and V/B;
    the fine-tune rerun at lr scale 0.126 its own marker; a negative bias hollow at |bias|."""
    import plot_style as ps
    from tools.kit_readout import deepest
    runs = {}
    for r in d_runs(path):
        m = re.fullmatch(r"fairnlo_(ftfix|scra2|vb)_d(\d+)(_lsmed)?", r["tag"])
        if m:
            runs[({"ftfix": "FT", "scra2": "SCR", "vb": "VB"}[m[1]] if not m[3] else "FTlr", int(m[2]))] = r
    key = {"bulk": lambda r: next(k for k in r["strata"] if k.startswith("bulk_test/")),
           "threshold": lambda r: next(k for k in r["strata"] if k.startswith(f"hard_test/{deepest(r['strata'])['threshold_beta'][0]}/")),
           "sudakov": lambda r: next(k for k in r["strata"] if k.startswith(f"hard_test/{deepest(r['strata'])['sudakov_sqrts'][0]}/"))}
    metrics = (("logmse", r"MSE$(\log_{10}|\mathcal{M}|^2)$"), ("bias", r"$|$bias$|$ of $\log_{10}|\mathcal{M}|^2$"),
               ("p99_abs", r"99th percentile of $|\Delta\log_{10}|\mathcal{M}|^2|$"),
               ("me2_weighted_rel_err", r"$|\mathcal{M}|^2$-weighted relative error"))
    for st, kf in key.items():
        fig, axs = ps.figure(2, 2, sharex=True)
        for ax, (m, lab) in zip(axs.flat, metrics):
            for arm in ("FT", "SCR", "VB", "FTlr"):
                name, c, mk, ls = model_style(arm)
                ds = sorted(d for a, d in runs if a == arm)
                if not ds:   # no run of this arm (the lr-scale rerun before it lands): no empty legend entry
                    continue
                v = np.array([runs[(arm, d)]["strata"][kf(runs[(arm, d)])][m] for d in ds])
                ax.plot(ds, np.abs(v), color=c, ls=ls, label=name, marker=mk if arm == "FTlr" else None)
                neg = v < 0
                ax.scatter(np.array(ds)[~neg], np.abs(v[~neg]), color=c, marker=mk, zorder=3)
                if neg.any():
                    ax.scatter(np.array(ds)[neg], np.abs(v[neg]), facecolors="none", edgecolors=c, marker=mk, zorder=3)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylabel(lab)
            ps.process_label(ax, PROC[("ee_tt", "virt_finite")])
        for ax in axs[-1]:
            ax.set_xlabel(r"training events $D_{\rm train}$")
        ps.legend(axs.flat[0], "lower left"); ps.make_room(axs.flat[0])
        print("saved", ps.save(fig, f"{out}_{st}"))


FAMNAME = {"soft_x": "soft", "coll_y": "collinear", "coll_qg_y": r"$q\to qg$", "coll_gg_y": r"$g\to gg$",
           "azimuth_gg_y": "azimuth", "threshold_beta": "threshold", "sudakov_sqrts": "Sudakov"}


# slide10 arm sets: (MODELS key, run key) per arm, the run key (mode, tag or None for any tag)
SLIDE10 = {"a2": ((("factor", ("A", None)), ("B_bulk", ("B_bulk", None)), ("B", ("B", None))),
                  ("ee_uug", "ee_uugg", "ee_tt")),
           # the held-out qqg protocol (steps 30/34): from scratch on the held-out parent's config vs fine-tuned from it
           # (tags _ftfix: the reruns after the asym_sd head-map fix ff4f2e0cf; the void _ft/_ft01 stay in the data)
           "heldout": ((("SCR", ("A", "heldoutqqg_scra2")), ("FT", ("A_ft", "heldoutqqg_ftfix")),
                        ("FT01", ("A_ft", "heldoutqqg_ftfix01")), ("FT05", ("A_ft", "heldoutqqg_ftfix05")),
                        ("FTS", ("A_ft", "heldoutqqg_ftbest"))),
                       ("ee_uug", "ee_uugg"))}


def slide10_fig(path, out, arms="a2"):
    """Bakar's slide-10 metrics (KIT evaluate.py: log-MSE, bias, 99th percentile of |pred - truth|, |M|^2-weighted
    relative error) on bulk_test and the deepest stratum of each hard family, per arm of SLIDE10[arms] (a2: the A2
    model, mode A, and its protocol-B continuations B_bulk, B; heldout: SCR-A2 and its fine-tunes at lr scale 1 and
    0.1): one panel per metric, the bins on the y axis; a negative bias is drawn hollow at |bias|."""
    import plot_style as ps
    from tools.kit_readout import deepest
    arms, stems = SLIDE10[arms]
    runs = {}
    for r in d_runs(path):
        for _, (mode, tag) in arms:
            if r["mode"] == mode and (tag is None or r.get("tag") == tag):
                runs[(r["file"], (mode, tag))] = r
    first = arms[0][1]
    rows = []
    for stem in stems:
        r = runs[(stem, first)]
        pl = PROC[(stem, "virt_finite" if stem == "ee_tt" else "me2")]
        rows.append((stem, next(k for k in r["strata"] if k.startswith("bulk_test/")), pl + " bulk"))
        for fam, (st, _, _) in sorted(deepest(r["strata"]).items()):
            rows.append((stem, next(k for k in r["strata"] if k.startswith(f"hard_test/{st}/")),
                         pl + ", " + FAMNAME[fam]))
    metrics = (("logmse", r"MSE$(\log_{10}|\mathcal{M}|^2)$"), ("bias", r"$|$bias$|$ of $\log_{10}|\mathcal{M}|^2$"),
               ("p99_abs", r"99th percentile of $|\Delta\log_{10}|\mathcal{M}|^2|$"),
               ("me2_weighted_rel_err", r"$|\mathcal{M}|^2$-weighted relative error"))
    fig, axs = ps.figure(2, 2, sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, (m, lab) in zip(axs.flat, metrics):
        for i, (key, rk) in enumerate(arms):
            name, c, mk, _ = model_style(key)
            # an arm without a run on a process (the uug-only half-lr rerun) leaves those rows empty
            v = np.array([runs[(stem, rk)]["strata"][k][m] if (stem, rk) in runs else np.nan for stem, k, _ in rows])
            neg = v < 0
            yy = y + (i - (len(arms) - 1) / 2) * 0.2
            ax.scatter(np.abs(v[~neg]), yy[~neg], color=c, marker=mk, label=name, zorder=3)
            if neg.any():
                ax.scatter(np.abs(v[neg]), yy[neg], facecolors="none", edgecolors=c, marker=mk, zorder=3)
        ax.set_xscale("log"); ax.set_xlabel(lab)
        ax.set_yticks(y); ax.set_yticklabels([t for _, _, t in rows])
    # two columns: a one-column legend of five arms needs more y-range than make_room grants and squeezes the rows
    ps.legend(axs.flat[0], "lower left", ncol=2 if len(arms) > 3 else 1); ps.make_room(axs.flat[0])
    print("saved", ps.save(fig, out))


def d_runs(path):
    return json.load(open(path))["runs"].values()

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("run_dirs", nargs="+")
    k = sub.add_parser("scores", help="kit_result.json's strata and slopes of every run, one json line (on the site)")
    k.add_argument("run_dirs", nargs="+"); k.add_argument("--commit", required=True, help="this checkout's commit, written into the output")
    p = sub.add_parser("plot")
    p.add_argument("data")
    p.add_argument("--out", default=os.path.join(ROOT, "analysis", "kit_benchmark", "figs"))
    p.add_argument("--prefix", default="", help="file name prefix after kit_mse_ / kit_median_ (e.g. B_)")
    p.add_argument("--split-offshell", action="store_true",
                   help="the off-shellness-off runs in their own figures (<base>_nooffshell), not beside the on ones")
    p.add_argument("--short", action="store_true", help="legend symbols of SHORT (the caption defines them)")
    s = sub.add_parser("summary")
    s.add_argument("verdict", nargs="+", help="tools/kit_readout.py --verdict jsons")
    s.add_argument("--out", default=os.path.join(ROOT, "analysis", "kit_benchmark", "figs", "kit_deepest_A_hpo"))
    b = sub.add_parser("protocolB", help="protocol B of the A2 models, slide-8 layout (KIT reply deck)")
    b.add_argument("data"); b.add_argument("--out", required=True)
    t = sub.add_parser("slide10", help="slide-10 metrics of the A2 models and their protocol-B continuations")
    t.add_argument("data"); t.add_argument("--out", required=True)
    t.add_argument("--arms", default="a2", choices=sorted(SLIDE10))
    f = sub.add_parser("fairnlo", help="the fair one-loop protocol on t t~ virtual: FT vs from scratch vs V/B per D")
    f.add_argument("data"); f.add_argument("--out", required=True)
    f.add_argument("--slide10", action="store_true", help="the slide-10 metrics against D_train, one figure per stratum")
    a = ap.parse_args()
    if a.cmd == "fairnlo":
        (fairnlo_slide10_fig if a.slide10 else fairnlo_fig)(a.data, a.out)
    elif a.cmd == "slide10":
        slide10_fig(a.data, a.out, a.arms)
    elif a.cmd == "protocolB":
        protocol_b(a.data, a.out)
    elif a.cmd == "scores":
        scores(a.run_dirs, a.commit)
    elif a.cmd == "collect":
        collect(a.run_dirs)
    elif a.cmd == "summary":
        summary(a.verdict, a.out)
    else:
        plot(a.data, a.out, a.prefix, a.split_offshell, a.short)


if __name__ == "__main__":
    main()
