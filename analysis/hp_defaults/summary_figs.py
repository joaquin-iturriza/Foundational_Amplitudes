#!/usr/bin/env python3
"""Figures v1 of plan entry hp_defaults (design passed 2026-11-30): what every search we have says about the defaults.

  lr_cells_<setting>   per setting (pretraining, from scratch, fine-tuned) and setup, the median best lr of the
                       searches in each half-decade cell of (training steps, D_train); marker size = searches in it
  other_hps            the best value of warm-up fraction, L2 weight, EMA on, EMA decay, Muon weight decay and the
                       fine-tune lr scale, per setting and setup, with median and interquartile range
  optimizer_scheduler  the dedicated pairs: the 4264-step catalog_v3 Muon/AdamW searches, the 68224-step catalog_v4
                       Muon/AdamW pair, the catalog_v4 from-scratch WSD/cosine pair
  lr_outliers          each outlier search's best lr and near-optimal band against its cell's median (lr_figs.outliers)

Rows and setups as lr_figs.load (setups never pooled; a best value within 15 % of its log window from an edge is
hollow and kept out of medians). Tables: data/lr_cells.json, data/other_hps.json, data/pairs.json.

    python analysis/hp_defaults/summary_figs.py
"""
import json, math, os, sys
from collections import defaultdict

import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.ticker import NullFormatter
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, ROOT, os.path.join(ROOT, "analysis", "catalog_v4")]
import plot_style as ps
import lr_figs as L
from collect import edge_frac, EDGE

FIGS, DATA = os.path.join(HERE, "figs"), os.path.join(HERE, "data")
ORDER = list(L.SETUPS)
STYLE = L.SETUPS
NAME = {s: s for s in ORDER}
SETTING_NAME = {"pretraining": "pretraining", "scratch": "from scratch", "fine-tune": "fine-tuned"}
SIZES = [(1, 2, 12), (3, 9, 35), (10, 10 ** 9, 80)]   # searches in a cell -> marker area


def size_of(n):
    return next(s for lo, hi, s in SIZES if lo <= n <= hi)


def cell_table(rows):
    cells = defaultdict(list)
    for r in rows:
        cells[(r["setting"], r["setup_label"], L.hd(r["t_steps"]), L.hd(r["D_per_proc"]))].append(r)
    out = []
    for (st, su, bt, bd), rs in sorted(cells.items()):
        inn = [r["eff"] for r in rs if not r["edge"]]
        l = np.log10(inn) if inn else None
        out.append({"setting": st, "setup": su, "log10_steps": bt, "log10_D": bd, "n": len(rs), "n_interior": len(inn),
                    "median_lr": float(10 ** np.median(l)) if inn else None,
                    "iqr": [float(10 ** q) for q in np.percentile(l, [25, 75])] if inn else None,
                    "processes": sorted({str(r["process"]) for r in rs})[:20]})
    return out


place_legend = L.place_legend


def grid(n):
    return (2, 2) if n == 4 else (2, 1) if n == 2 else (1, n)   # 3 or 5 panels: one column (no hole, no legend cell)


def lr_cells(rows, cells, norm):
    for st in L.SETTINGS:
        st = st[0]
        # a panel per setup with >= 3 cells; the sparser setups' cells are in data/lr_cells.json and the caption
        sus = [s for s in ORDER if sum(c["setting"] == st and c["setup"] == s for c in cells) >= 3]
        nc, nr = grid(len(sus))
        fig, axs = ps.figure(nc, nr)
        axs = np.atleast_1d(axs).ravel()
        for ax, su in zip(axs, sus):
            cs = [c for c in cells if c["setting"] == st and c["setup"] == su]
            full = [c for c in cs if c["median_lr"]]
            sc = ax.scatter([10 ** c["log10_steps"] for c in full], [10 ** c["log10_D"] for c in full],
                            c=[c["median_lr"] for c in full], s=[size_of(c["n_interior"]) for c in full],
                            marker="s", cmap=ps.CMAP, norm=norm, edgecolors="k")
            hol = [c for c in cs if not c["median_lr"]]
            if hol:
                ax.scatter([10 ** c["log10_steps"] for c in hol], [10 ** c["log10_D"] for c in hol],
                           s=[size_of(c["n"]) for c in hol], marker="s", facecolors="none", edgecolors="k")
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlabel(r"$t$")
            ax.set_ylabel(r"$D_{\rm train}$")
            ps.process_label(ax, NAME[su], loc="lower right")
            ps.colorbar(ax, sc, r"$\mathrm{med}\,\eta^*$" if st != "fine-tune" else r"$\mathrm{med}\,(\eta^* s^*)$")
        for lo, hi, s in SIZES:
            axs[0].scatter([], [], s=s, marker="s", color=ps.C.grey, edgecolors="k",
                        label=f"{lo} or {hi} searches" if hi == lo + 1 else f"{lo} to {hi} searches" if hi < 10 ** 9 else f"{lo} or more searches")
        axs[0].scatter([], [], s=35, marker="s", facecolors="none", edgecolors="k", label="only at window edge")
        if len(sus) == 1:   # one panel: the legend in two columns above the data, the y range stretched only as far as it needs
            ps.layout(fig); ps.apply_headroom(fig)
            ax = axs[0]
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi * 10 ** 1.6)   # shortcut: the 4-row legend needs about 3 decades above the top cell; ps.save's make_room grows it if short
            ps.legend(ax, "upper left", ncol=2, fontsize=ps.LEGEND_MIN_PT)
        else:
            place_legend(fig, axs)
        ps.save(fig, os.path.join(FIGS, f"lr_cells_{st.replace('-', '')}"))


OTHER = [   # (inventory key, swept key, axis label, log scale, settings)
    ("warmup_frac", "training.cosanneal_warmup_frac", r"$f^*_{\rm warm}$", False, None),
    ("reg_lambda", "training.regularization_lambda", r"$\lambda^*$", True, None),
    ("ema_on", "ema", r"$P(\mathrm{EMA\ on})$", False, None),
    ("ema_gap", "training.ema_decay", r"$1-\beta^*_{\rm EMA}$", True, None),
    ("muon_wd", "training.muon_weight_decay", r"$w^*_{\rm Muon}$", True, None),
    ("lr_scale", "fine_tune.lr_scale", r"$s^*$", True, ("fine-tune",)),
]


def hp_edge(r, key, val):
    p = edge_frac(r["space"], key, val)
    return p is not None and (p < EDGE or p > 1 - EDGE)


def other_hps(rows):
    sts = [s for s, _ in L.SETTINGS]
    fig, axs = ps.figure(2, 3)
    axs = axs.ravel()
    table = []
    for ax, (k, sk, lab, log, only) in zip(axs, OTHER):
        for i, st in enumerate(sts):
            if only and st not in only:
                continue
            present = [s for s in ORDER if any(r["setting"] == st and r["setup_label"] == s for r in rows)]
            for j, su in enumerate(present):
                y0 = i + (j - (len(present) - 1) / 2) * 0.13
                jj = j - (len(present) - 1) / 2   # dodge index: the median markers of f_warm and lambda panels are shifted in x
                rs = [r for r in rows if r["setting"] == st and r["setup_label"] == su and sk in r["swept"]]
                if k == "ema_on":
                    v = [str(r["ema"]).lower() == "true" for r in rs if str(r["ema"]).lower() in ("true", "false")]
                    if v:
                        ax.scatter([np.mean(v)], [y0], marker=STYLE[su][1], color=STYLE[su][0], edgecolors="k")
                        table.append({"hp": k, "setting": st, "setup": su, "n": len(v), "share_on": float(np.mean(v))})
                    continue
                pts = []
                for r in rs:
                    if k == "ema_gap":
                        if str(r["ema"]).lower() == "false" or r["ema_decay"] is None:
                            continue
                        val, e = 1 - r["ema_decay"], hp_edge(r, sk, r["ema_decay"])
                    else:
                        val = r[k]
                        if val is None or (log and val <= 0):
                            continue
                        e = hp_edge(r, sk, val)
                    pts.append((val, e, r))
                if not pts:
                    continue
                c, m = STYLE[su]
                rng = np.random.default_rng(0)
                for e in (False, True):
                    p = [x for x in pts if x[1] == e]
                    if p:
                        ax.scatter([x[0] for x in p], y0 + rng.uniform(-0.06, 0.06, len(p)), marker=m, alpha=0.35,
                                   facecolors="none" if e else c, edgecolors=c)
                inn = np.array([x[0] for x in pts if not x[1]])
                row = {"hp": k, "setting": st, "setup": su, "n": len(pts), "n_interior": len(inn)}
                if len(inn) >= 3:
                    q1, q2, q3 = np.percentile(inn, [25, 50, 75])
                    sh = (lambda v: v) if st != "fine-tune" else (lambda v: v + 0.02 * jj) if k == "warmup_frac" else (lambda v: v * 10 ** (0.2 * jj)) if k == "reg_lambda" else (lambda v: v)
                    ax.errorbar([sh(q2)], [y0], xerr=[[sh(q2) - sh(q1)], [sh(q3) - sh(q2)]], fmt=m, color="k", mfc=c)   # dodge: marker and bar shifted, the table keeps the true values
                    ir = [x[2] for x in pts if not x[1]]
                    rt = spearmanr([x["t_steps"] for x in ir], inn)[0]
                    rd = spearmanr([x["D_per_proc"] for x in ir], inn)[0]
                    row.update(median=float(q2), iqr=[float(q1), float(q3)],
                               spearman_steps=None if np.isnan(rt) else float(rt),
                               spearman_D=None if np.isnan(rd) else float(rd))
                table.append(row)
        ax.set_yticks(range(len(sts)))
        ax.set_yticklabels([SETTING_NAME[s] for s in sts])
        ax.set_ylim(-0.6, len(sts) - 0.4)
        if log:
            ax.set_xscale("log")
        ax.set_xlabel(lab)
    drawn = {r["setup"] for r in table}
    for su in ORDER:
        if su in drawn:   # a setup with no point in any panel gets no legend entry
            axs[0].scatter([], [], marker=STYLE[su][1], color=STYLE[su][0], label=NAME[su])
    axs[0].scatter([], [], marker="o", facecolors="none", edgecolors=ps.C.grey, label="best at window edge")
    axs[0].errorbar([], [], xerr=[], fmt="o", color="k", mfc=ps.C.grey, label="median and quartiles")
    ps.layout(fig); ps.apply_headroom(fig)
    h, lab = axs[0].get_legend_handles_labels()
    ps.legend(axs[5], "lower right", handles=h, labels=lab, fontsize=ps.LEGEND_MIN_PT)   # the fine-tune lr scale panel has no pretraining or from-scratch data
    ps.save(fig, os.path.join(FIGS, "other_hps"))
    return table


def pairs():
    """The dedicated optimizer and scheduler pairs, read from their analyses' own records."""
    import mixture_ab as m, muon_long as ml
    s = json.load(open(os.path.join(ROOT, "analysis/catalog_v3/data/muon_search.json")))
    long = json.load(open(os.path.join(ROOT, "analysis/catalog_v4/data/muon_long.json")))
    w = json.load(open(os.path.join(ROOT, "analysis/catalog_v4/data/warm_start_S15.json")))
    cls, sched = m.class_of(), {}
    for r in ("PP4", "EE4"):   # per-class level as muon_long.read (median over classes of the class geometric mean)
        a, b = m.read_of(w["B_wsd"], r), m.read_of(w["B_wsd_over_B"]["over"][r], r)
        keys = sorted(set(a) & set(b), key=str)
        sched[r] = {"WSD": float(np.median(list(ml.per_class(a, keys, cls).values()))),
                    "cosine": float(np.median(list(ml.per_class(b, keys, cls).values()))),
                    "R": w["B_wsd_over_B"][r]["R"], "widened": w["B_wsd_over_B"][r]["widened"],
                    "runs": {"WSD": w["B_wsd"], "cosine": w["B_wsd_over_B"]["over"][r]}}
    return {"search_4264": {o: [{"lr": t["lr"], "val_loss_no_reg": t["val_loss_no_reg"]} for t in s[o]["trials"]
                                if t.get("val_loss_no_reg") is not None] for o in ("AdamW", "Muon")},
            "long_68224": {r: {"AdamW": long["level"][r]["adamw"]["median_class_mse"],
                               "Muon": long["level"][r]["muon"]["median_class_mse"],
                               "R": long["reads"][r]["all"]["R"], "widened": long["reads"][r]["all"]["widened"]}
                           for r in ("PP4", "EE4")},
            "scheduler_scratch": sched, "lnmed": lnmed_pairs()}


def lnmed_pairs():
    """{pair: {read: {arm: median over classes of the class median of |ln(|M|^2_pred/|M|^2_true)|}}} of the 68224-step
    optimizer pair and the scheduler pair, from score_pairs.py's scoring of their saved predictions; None when that
    scoring has not been read yet."""
    f = os.path.join(ROOT, "analysis/preproc_settle/data/score_zs_hp_defaults_pairs.json")
    if not os.path.exists(f):
        return None
    agg = json.load(open(f))["agg"]
    arm = lambda a, r: agg[a][r]["axis"]["lnmed"]
    return {"long_68224": {r: {"AdamW": arm("AdamW_68224", r), "Muon": arm("Muon_68224", r)} for r in ("PP4", "EE4")},
            "scheduler_scratch": {r: {"WSD": arm("WSD", r), "cosine": arm("cosine", r)} for r in ("PP4", "EE4")},
            "n_classes": {a: {r: agg[a][r]["n_classes"] for r in agg[a]} for a in agg},
            "ratio": {f"{x} over {y}": {r: ratio_ci(agg, x, y, r) for r in ("PP4", "EE4")}
                      for x, y in (("Muon_68224", "AdamW_68224"), ("WSD", "cosine"))}}


def ratio_ci(agg, x, y, r, n=2000):
    """x's median-over-classes |ln ratio| over y's, its 95% bootstrap over the classes both have, widened by the
    68224-step seed pair's ratio (muon_long.json reads R_seed, read in MSE: no saved predictions of that pair, an
    assumption that the seed scatter is the same in |ln ratio|). A widened interval holding 1 is a tie."""
    cx, cy = agg[x][r]["classes"], agg[y][r]["classes"]
    keys = sorted(set(cx) & set(cy))
    a, b = np.array([cx[k]["lnmed"] for k in keys]), np.array([cy[k]["lnmed"] for k in keys])
    rng = np.random.default_rng(0)
    boot = [np.median(a[i]) / np.median(b[i]) for i in (rng.integers(0, len(keys), len(keys)) for _ in range(n))]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    sd = json.load(open(os.path.join(ROOT, "analysis/catalog_v4/data/muon_long.json")))["reads"][r]["all"]["R_seed"]
    w = max(sd, 1 / sd)
    return {"R": float(np.median(a) / np.median(b)), "boot95": [float(lo), float(hi)],
            "widened": [float(lo / w), float(hi * w)], "seed_widening": w, "n_classes": len(keys)}


def opt_sched(p):
    # the 4264-step searches kept no predictions per trial: MSE only there; the two pairs: median |ln ratio| first
    fig, axs = ps.figure(1, 5)
    a, b, c, b2, c2 = np.ravel(axs)
    col = {"AdamW": ps.C.blue, "Muon": ps.C.vermillion, "cosine": ps.C.green, "WSD": ps.C.orange}
    for o in ("AdamW", "Muon"):
        t = p["search_4264"][o]
        a.scatter([x["lr"] for x in t], [x["val_loss_no_reg"] for x in t], color=col[o], marker="o",
                  label=f"{o} optimizer")
    a.set_xscale("log"); a.set_yscale("log")
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xlabel(r"$\eta$"); a.set_ylabel(r"$\mathrm{MSE}_{\rm val}(\log|\mathcal{M}|^2)$")
    ps.legend(a, "lower right")
    ln = r"$\mathrm{med}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$"   # per class, then over classes: caption
    for ax, src, key, arms, lab, yl in ((b, p["lnmed"], "long_68224", ("AdamW", "Muon"), None, ln),
                                        (c, p["lnmed"], "scheduler_scratch", ("cosine", "WSD"), "schedule", ln),
                                        (b2, p, "long_68224", ("AdamW", "Muon"), None,
                                         r"$\mathrm{med}_{\rm class}\,\mathrm{MSE}(\log|\mathcal{M}|^2)$"),
                                        (c2, p, "scheduler_scratch", ("cosine", "WSD"), None,
                                         r"$\mathrm{med}_{\rm class}\,\mathrm{MSE}(\log|\mathcal{M}|^2)$")):
        if src is None:
            raise SystemExit("optimizer_scheduler: the pairs' |ln ratio| is not scored yet: run score_pairs.py (a CC CPU job) "
                             "until it reads, then redraw")
        for i, r in enumerate(("PP4", "EE4")):
            for j, arm in enumerate(arms):
                ax.scatter([i + (j - 0.5) * 0.25], [src[key][r][arm]], color=col[arm], marker="o",
                           label=(f"{arm} {lab}" if lab else None) if i == 0 else None)
        ax.set_xticks([0, 1]); ax.set_xticklabels([r"$pp$ classes", r"$e^+e^-$ classes"])
        ax.set_xlim(-0.6, 1.6); ax.set_yscale("log")
        ax.set_ylabel(yl)
    ps.legend(c, "lower right")
    ps.save(fig, os.path.join(FIGS, "optimizer_scheduler"))


_TEX = {1: "d", 2: "u", 3: "s", 4: "c", 5: "b", 6: "t", 11: "e^-", -11: "e^+", 12: r"\nu", 21: "g", 22: r"\gamma",
        23: "Z", 24: "W^+", -24: "W^-", 25: "H"}
_ORDER_TAG = (("_nlo_virt_e4", "1-loop virtual"), ("_nlo_virt_ratio", "1-loop/tree"), ("_ew_nlo", "EW 1-loop"),
              ("_nlo", "1-loop"))


_KIT = {"ee_uugg": r"$e^+ e^- \to u \bar u g g$", "uu_tt": r"$u \bar u \to t \bar t$", "gg_tt": r"$g g \to t \bar t$",
        "gg_hh": r"$g g \to H H$"}   # the KIT two-loop sets (kit_ho_<process>__<preprocessing>)


def process_name(proc):
    """A catalog dataset as its process ($e^+e^-\to t\bar t$) and its order; None for a multi-process recipe."""
    import mg5_pipeline_final as mg
    if proc.startswith("kit_ho_"):
        k = proc[len("kit_ho_"):].split("__")[0]
        return _KIT[k] + ", 2-loop" if k in _KIT else None
    base, tag = proc, ""
    for suf, t in _ORDER_TAG:
        if suf in proc:
            base, tag = proc.split(suf)[0] + ("_nlo" if suf != "_ew_nlo" and suf != "_nlo" else ""), t
            break
    base = base.split("_346-")[0]   # the ttbar pool of one sqrt(s) window is the same process
    ids = (mg.PROCESSES.get(proc) or mg.PROCESSES.get(base) or mg.PROCESSES.get(base.replace("_nlo", "")) or {}).get("pdg_ids")
    if not ids:
        return None
    one = lambda i: _TEX[i] if i in _TEX else r"\bar " + _TEX[-i]
    ids = [-11, 11] + list(ids[2:]) if list(ids[:2]) == [11, -11] else ids   # written e+e-, as the field does
    tex = "$" + " ".join(map(one, ids[:2])) + r" \to " + " ".join(map(one, ids[2:])) + "$"
    return tex + (", " + tag if tag else "")


def outlier_fig(rows):
    """The outlier searches by process: eta*/med_cell eta* of each, one row per process (a process with fewer than 3
    outliers in the row of others), e+e- initial states above, hadronic ones and multi-process searches below."""
    out = L.outliers(rows)
    for q in out:
        q["process_name"] = process_name(q["process"]) if q["process"] else None
    many, other = "many processes", "other processes"
    count = defaultdict(int)
    for q in out:
        count[q["process_name"] or many] += 1
    row = lambda q: (q["process_name"] or many) if count[q["process_name"] or many] >= 3 or not q["process_name"] else other
    ee = lambda n: n.startswith("$e^+ e^-")
    fig, axs = ps.figure(1, 2, sharex=True)
    col = {"pretraining": ps.C.green, "scratch": ps.C.blue, "fine-tune": ps.C.vermillion}
    groups = {}
    for q in out:
        r = row(q)
        g = 0 if (r != other and r != many and ee(r)) or (r == other and q["process_name"] and ee(q["process_name"])) else 1
        groups.setdefault((g, r), []).append(q)
    for g, ax in enumerate(axs):
        names = sorted({r for (gg, r) in groups if gg == g}, key=lambda r: (r in (other, many), -len(groups[(g, r)])))
        for i, r in enumerate(names[::-1]):
            for st, _ in L.SETTINGS:
                qs = [q for q in groups[(g, r)] if q["setting"] == st]
                if qs:
                    f = np.array([q["best_lr"] / q["cell_median"] for q in qs])
                    lo = np.array([q["band"][0] / q["cell_median"] for q in qs]); hi = np.array([q["band"][1] / q["cell_median"] for q in qs])
                    yy = i + np.random.default_rng(i).uniform(-0.2, 0.2, len(qs))
                    ax.errorbar(f, yy, xerr=[f - lo, hi - f], fmt="o", ms=3, lw=0.8, color=col[st], alpha=0.6,
                                )
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names[::-1])
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.plot([1, 1], [-0.6, len(names) - 0.4], color="k", lw=1)   # a data line: make_room sees where it is
        ax.set_xscale("log")
    axs[1].set_xlabel(r"$\eta^*/\mathrm{med}_{\rm cell}\,\eta^*$")
    for st, _ in L.SETTINGS:
        axs[1].errorbar([], [], xerr=[], fmt="o", ms=3, color=col[st], label=SETTING_NAME[st])
    axs[1].plot([], [], color="k", lw=1, label=r"$\eta^* = \mathrm{med}_{\rm cell}\,\eta^*$")
    hi = max(q["band"][1] / q["cell_median"] for q in out)
    axs[1].set_xlim(min(q["band"][0] / q["cell_median"] for q in out) / 2, hi * 1e5)   # the legend sits right of every point (its width is about half the box)
    ps.legend(axs[1], "upper right")
    ps.save(fig, os.path.join(FIGS, "lr_outliers"))
    return out


def main():
    L.guard("lr_cells.json", "other_hps.json")
    os.makedirs(FIGS, exist_ok=True)
    rows = L.load()
    cells = cell_table(rows)
    v = [c["median_lr"] for c in cells if c["median_lr"]]
    lr_cells(rows, cells, LogNorm(min(v), max(v)))
    json.dump(cells, open(os.path.join(DATA, "lr_cells.json"), "w"), indent=1)
    json.dump(other_hps(rows), open(os.path.join(DATA, "other_hps.json"), "w"), indent=1)
    p = pairs()
    json.dump(p, open(os.path.join(DATA, "pairs.json"), "w"), indent=1)
    opt_sched(p)
    out = outlier_fig(rows)
    print(f"{len(rows)} searches, {len(cells)} cells, {len(out)} outliers")


if __name__ == "__main__":
    main()
