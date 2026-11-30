"""Transfer study in a relative measure (D627, D636): every cell of fig:ladder_transfer_all, fig:star_arms and
fig:rung_grid_new read in m = median over the test events of |ln(|M|^2_pred / |M|^2_true)|, with median |Delta| and
MSE(log|M|^2) beside, from the test-split Delta = pred/true - 1 of the cell's best trial (tools/eval_delta.py,
packed by collect_delta.py into analysis/transfer/delta_data/*.npz, keyed <sweep>__trial_NNNN).

Cells: the selection of cells.py (scratch / fine-tune best of each search, 8k grid, extended searches folded,
ee->WW steered from 10^2.5) and star_arms.py (W-pole, EW-Sudakov arms and step 1 on their two chosen points). An
evaluation stands for its cell only if its rebuilt validation MSE is within 1.2x of the recorded one (the precision
the run was trained at, delta_plots.pick's rule); the others are listed apart, never read.

Seed band per probe p and D_k (design of plan entry transfer_relmeasure): S = max(s_seed, s_search), s_seed the
max/min of m over the fresh-seed reruns at the cell's best HPs (tp2_calib seed1/2; seeded_ab factor-off seeds for
ee->dd, ee->nunu at 10^3, 10^4), the median over probes at D_k where p has none; s_search the ratio of the two
independent ee->nunu search bests (tp2_scr, tp_scr) at D_k. Verdict per cell: gain if G > S, loss if G < 1/S;
per probe: gain if most cells gain and none loses, loss mirrored, else inconclusive.

Figures (figs/relm_*): gain (2x2, the four probe groups of transfer_all), the cells as m (ee, qcd: 2x3), the
|ln| histograms at D_train = 10^2 and 10^4 (ee, qcd), the star arms (2x3, and ee->dd from every arm), the new probes
(2x2). Prints the table and writes analysis/transfer/relmeasure_cells.json.
    python analysis/transfer/transfer_relmeasure.py
"""
import glob, json, os, re, sys
import numpy as np
from matplotlib.ticker import NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cells import ROOT, S, ARM, STEERED_FROM  # noqa: E402
sys.path.insert(0, ROOT)
import plot_style as ps  # noqa: E402
from rung_grid import curve  # noqa: E402

LAB = {"ee_ddbar": r"$e^+e^-\to d\bar d$", "ee_nnbar": r"$e^+e^-\to\nu_e\bar\nu_e$", "ee_ttbar": r"$e^+e^-\to t\bar t$",
       "ee_WW": r"$e^+e^-\to W^+W^-$", "ee_dd_nlo": r"$e^+e^-\to d\bar d$ (1-loop)",
       "ee_bb_nlo": r"$e^+e^-\to b\bar b$ (1-loop)", "ee_Za": r"$e^+e^-\to Z\gamma$", "ud_ud": r"$ud\to ud$",
       "uubar_gg": r"$u\bar u\to gg$", "uubar_Zg": r"$u\bar u\to Zg$", "uubar_Zgg": r"$u\bar u\to Zgg$",
       "uubar_Zggg": r"$u\bar u\to Zggg$", "ee_ddbarg": r"$e^+e^-\to d\bar dg$", "ee_ttbarg": r"$e^+e^-\to t\bar tg$",
       "ee_ttbar_nlo_thr": r"$e^+e^-\to t\bar t$ (1-loop, thr.)", "udbar_enu": r"$u\bar d\to e^+\nu_e$",
       "ee_dd_ew_nlo": r"$e^+e^-\to d\bar d$ (EW 1-loop)", "ee_dd_nlo_hi": r"$e^+e^-\to d\bar d$ (1-loop, high $\sqrt{s}$)"}
GROUPS = [["ee_ddbar", "ee_nnbar", "ee_ttbar", "ee_WW"], ["ee_dd_nlo", "ee_bb_nlo"],
          ["ee_Za", "ud_ud", "uubar_gg"], ["uubar_Zg", "uubar_Zgg", "uubar_Zggg"]]
P12 = [p for g in GROUPS for p in g]
ARMS = {"soft": ("ee_ddbarg", "soft emission"), "isr": ("uubar_Zg", "initial-state radiation"),
        "deadcone": ("ee_ttbarg", "dead cone"), "threshold": ("ee_ttbar_nlo_thr", r"$t\bar t$ threshold"),
        "wpole": ("udbar_enu", r"$W$ pole"), "sudakovew": ("ee_dd_ew_nlo", "EW Sudakov logs")}
CHOSEN_ONLY = {"wpole", "sudakovew"}
R1C = json.load(open(os.path.join(HERE, "r1_chosen.json")))
KS = range(2, 9)
YLAB = r"median $|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$"
TOL = 1.2
FIG = os.path.join(HERE, "figs")


def load():
    d, meta = {}, {}
    for f in sorted(glob.glob(os.path.join(HERE, "delta_data", "*.npz"))):
        with np.load(f) as z:
            for k in z.files:
                if k == "_meta":
                    meta.update(json.loads(z[k].tobytes().decode()))
                else:
                    d[k] = z[k]
    return d, meta


DELTA, META = load()


def best(names, chosen=None):
    """(recorded MSE of log|M|^2, sweep, hp) of the lowest trial over the searches `names`, None if none."""
    tr = []
    for n in names:
        for t in S.get(n, []) + S.get(n + "_002", []):
            if t.get("val_loss") is not None and t.get("prepd_std") and (chosen is None or t["hp"] in chosen.get(n, [])):
                tr.append((t["val_loss"] * t["prepd_std"] ** 2, n, t["hp"]))
    return min(tr) if tr else None


SKIPPED = []   # (cell, why): evaluations missing or not reproducing their recorded MSE
RERUN = {}     # cell -> the retrained trial's record over the original trial's record


def delta_of(key_base, rec, cell):
    """The test Delta of one run: the evaluation whose rebuilt MSE is nearest the recorded one, None (listed) when
    none exists or none is within TOL."""
    cands = [k for k in DELTA if k == key_base or re.fullmatch(re.escape(key_base) + r"(_rerun\d*)?(_tf32o(n|ff))?", k)]
    if not cands:
        SKIPPED.append((cell, "no evaluation"))
        return None
    with_meta = [k for k in cands if META.get(k)]
    if not with_meta:
        SKIPPED.append((cell, "no rebuilt MSE to check"))
        return None
    k = min(with_meta, key=lambda c: abs(np.log(META[c] / rec)))
    own = META.get(k + "@rec")   # a retrained trial (job_rerun_trial.sh): precision checked against its own record
    if abs(np.log(META[k] / (own or rec))) > np.log(TOL):
        SKIPPED.append((cell, f"rebuilt MSE {META[k]:.3g} against recorded {own or rec:.3g}"))
        return None
    if own:
        RERUN[cell] = own / rec
    return DELTA[k]


def cell_delta(b, cell):
    if b is None:
        SKIPPED.append((cell, "no trial"))
        return None
    rec, sw, hp = b
    for s in (sw, sw + "_002"):
        if any(k.startswith(f"{s}__trial_{hp:04d}") for k in DELTA):
            return delta_of(f"{s}__trial_{hp:04d}", rec, cell)
    SKIPPED.append((cell, "no evaluation"))
    return None


def abs_ln(delta):
    """|ln(pred/true)| per event. pred/true <= 0 (a wrong sign, possible on the sign-changing EW one-loop target) and a
    non-finite Delta have no log ratio: both are scored inf, the worst error, never dropped, and counted by stats()."""
    r = 1.0 + delta.astype(np.float64)
    out = np.full(r.shape, np.inf)
    ok = np.isfinite(r) & (r > 0)
    out[ok] = np.abs(np.log(r[ok]))
    return out


def stats(delta):
    r = 1.0 + delta.astype(np.float64)
    return {"med_abs_ln": float(np.median(abs_ln(delta))), "med_abs_delta": float(np.median(np.where(np.isfinite(r), np.abs(r - 1), np.inf))),
            "frac_wrong_sign": float(np.mean(np.isfinite(r) & (r <= 0))), "n_nonfinite": int((~np.isfinite(r)).sum())}


def scr_names(p, k, steered=True):
    if steered and k >= STEERED_FROM.get(p, 99):
        return [f"tp3s_scr_{p}_d{k}"]
    return [f"{ARM[p]}_{p}_d{k}", f"tp3_scrh_{p}_d{k}", f"tp3_scrh10_{p}_d{k}"]


def ft_names(p, k):
    if k >= STEERED_FROM.get(p, 99):
        return [f"tp3s_ftp_{p}_d{k}"]
    if f"tp3_ftp_{p}_d{k}" in S:
        return [f"tp3_ftp_{p}_d{k}", f"tp3_ftph_{p}_d{k}"]
    return [f"tp3_ft_{p}_d{k}", f"tp3_fth_{p}_d{k}"]


CELLS = {}   # (group, probe, arm, k) -> {mse, sweep, hp, med_abs_ln, med_abs_delta} or None


def put(g, p, a, k, b):
    d = cell_delta(b, f"{g} {p} {a} d{k}")
    CELLS[(g, p, a, k)] = None if d is None else {"mse": b[0], "sweep": b[1], "hp": b[2], **stats(d), "_delta": d}


for p in P12:
    for k in KS:
        put("transfer", p, "scratch", k, best(scr_names(p, k)))
        put("transfer", p, "fine-tune", k, best(ft_names(p, k)))
for arm, (p, _) in ARMS.items():
    for k in KS:
        put("star", p, "scratch", k, best(scr_names(p, k, False)))
        put("star", p, "step1", k, best([f"tp3_r1fte_{p}_d{k}"], R1C if arm in CHOSEN_ONLY else None))
        put("star", p, arm, k, best([f"tp3_s{arm}fte_{p}_d{k}"]))
for k in KS:
    put("star", "ee_ddbar", "scratch", k, best(scr_names("ee_ddbar", k, False)))
    put("star", "ee_ddbar", "step1", k, best([f"tp3_r1fte_ee_ddbar_d{k}"]))
    for arm in ARMS:
        put("star", "ee_ddbar", arm, k, best([f"tp3_s{arm}fte_ee_ddbar_d{k}"]))
NEW = ["ee_ddbarg", "ee_ttbarg", "ee_ttbar_nlo_thr", "ee_dd_nlo_hi"]
for p in NEW:
    for k in KS:
        put("new", p, "scratch", k, best(scr_names(p, k, False)))
        put("new", p, "step1", k, best([f"tp3_r1fte_{p}_d{k}"]))
        put("new", p, "uu64", k, best([f"tp3_uu64fte_{p}_d{k}"]))


def m(g, p, a, k, apart=False):
    """The cell's median |ln|; a rerun off its original record beyond the band is read only with apart=True."""
    c = CELLS.get((g, p, a, k))
    return None if c is None or c.get("apart", False) != apart else c["med_abs_ln"]


# ---- the seed band ----------------------------------------------------------------------------------------------
L = json.load(open(os.path.join(HERE, "long_runs.json")))
SAB = json.load(open(os.path.join(HERE, "seeded_ab.json")))


def seed_m(name, rec):
    # a rerun evaluated on its own site is keyed runs__<name>; one copied from lxplus to CC, runs_from_lxplus__<name>
    key = next((f"{r}__{name}" for r in ("runs", "runs_from_lxplus") if f"{r}__{name}" in DELTA), f"runs__{name}")
    return None if rec is None else (lambda d: None if d is None else stats(d)["med_abs_ln"])(
        delta_of(key, rec, f"seed {name}"))


SEEDS = {}   # (probe, k) -> [m of each fresh seed]
for name, r in list(L.items()) + list(SAB.items()):
    mm = re.match(r"tp2?_calib_(.+)_d(\d)_t\d+_lr[0-9.e-]+(_target_propagators-false)?(_target_propagator_tchannel-\w+)?_seed\d$", name)
    if not mm or mm.group(4) or (name in SAB and not mm.group(3)):
        continue   # seeded_ab: the factor-off seeds only (the arm on the transfer study's target)
    v = seed_m(name, r["val"] * r["std"] ** 2)
    if v is not None:
        SEEDS.setdefault((mm.group(1), int(mm.group(2))), []).append(v)
S_SEED = {pk: max(v) / min(v) for pk, v in SEEDS.items() if len(v) >= 2}
S_SEARCH = {}
for k in KS:
    a = [cell_delta(best([f"{f}_ee_nnbar_d{k}"]), f"nnbar search {f} d{k}") for f in ("tp2_scr", "tp_scr")]
    if all(x is not None for x in a):
        u, v = (stats(x)["med_abs_ln"] for x in a)
        S_SEARCH[k] = max(u, v) / min(u, v)


def band(p, k):
    """S(p, k) and whether s_seed was the probe's own."""
    own = S_SEED.get((p, k))
    pooled = [v for (q, kk), v in S_SEED.items() if kk == k]
    s = own if own is not None else (float(np.median(pooled)) if pooled else None)
    parts = [x for x in (s, S_SEARCH.get(k)) if x is not None]
    return (max(parts) if parts else None), own is not None


# a retrained cell whose record is off the original's by more than the band is listed apart, not read (step-3 design)
for (g, p, a, k), c in CELLS.items():
    r = RERUN.get(f"{g} {p} {a} d{k}")
    if c is not None and r is not None:
        c["rerun_over_original"] = r
        s = band(p, k)[0]
        print(f"rerun {g} {p} {a} d{k}: record {r:.3g}x the original, band {s:.3g}")
        if s is not None and not 1 / s <= r <= s:
            c["apart"] = True
            SKIPPED.append((f"{g} {p} {a} d{k}", f"rerun record {r:.3g}x the original, beyond S={s:.3g}"))


def verdict(gs):
    """gs: [(G, S)]; majority rule of the design."""
    cl = ["gain" if G > s else "loss" if G < 1 / s else "within" for G, s in gs]
    n = len(cl)
    if n and cl.count("gain") > n / 2 and "loss" not in cl:
        return "gain", cl
    if n and cl.count("loss") > n / 2 and "gain" not in cl:
        return "loss", cl
    return "inconclusive", cl


# ---- table and verdicts -------------------------------------------------------------------------------------------
OUT = {"seed_spread": {f"{p} d{k}": v for (p, k), v in sorted(S_SEED.items())},
       "search_spread": {f"d{k}": v for k, v in S_SEARCH.items()}, "probes": {}, "skipped": SKIPPED}


def flags(name, k):
    """The wrong-sign share and non-finite count of the cells behind one gain, printed where any is non-zero."""
    p = name.split()[0]
    bad = [f"{a}:{100 * c['frac_wrong_sign']:.2g}% wrong sign, {c['n_nonfinite']} non-finite"
           for (g, q, a, kk), c in CELLS.items() if q == p and kk == k and c and (c["frac_wrong_sign"] or c["n_nonfinite"])]
    return f" [{'; '.join(sorted(set(bad)))}]" if bad else ""


def read(name, cells):
    """cells: [(k, num, den)] -> gains, the band per cell, the verdict; printed."""
    gs, rows = [], []
    for k, num, den in cells:
        if num is None or den is None:
            rows.append(f"d{k}: -")
            continue
        s, own = band(name.split()[0], k)
        G = num / den
        if s is not None:
            gs.append((G, s))
        rows.append((f"d{k}: G={G:.2f} S={s:.2f}{'' if own else '*'}" if s else f"d{k}: G={G:.2f} S=?") + flags(name, k))
    v, cl = verdict(gs)
    gm = float(np.exp(np.mean([np.log(G) for G, _ in gs]))) if gs else None
    print(f"{name:34s} {v:12s} geomean G {gm if gm is None else round(gm, 2)} | " + "  ".join(rows))
    OUT["probes"][name] = {"verdict": v, "cells": cl, "geomean_gain": gm, "gains": [G for G, _ in gs],
                           "bands": [s for _, s in gs]}
    return v


print("gain G = m_scratch / m_fine-tune in median |ln(pred/true)|; S the seed band (* pooled over probes)")
for p in P12:
    read(f"{p} fine-tune", [(k, m("transfer", p, "scratch", k), m("transfer", p, "fine-tune", k)) for k in KS])
for arm, (p, _) in ARMS.items():
    read(f"{p} {arm} vs step1", [(k, m("star", p, "step1", k), m("star", p, arm, k)) for k in KS])
    read(f"{p} {arm} vs scratch", [(k, m("star", p, "scratch", k), m("star", p, arm, k)) for k in KS])
for arm in ARMS:
    read(f"ee_ddbar {arm} vs step1", [(k, m("star", "ee_ddbar", "step1", k), m("star", "ee_ddbar", arm, k)) for k in KS])
for p in NEW:
    for a in ("step1", "uu64"):
        read(f"{p} {a} vs scratch", [(k, m("new", p, "scratch", k), m("new", p, a, k)) for k in KS])
print(f"{len(SKIPPED)} cells/runs not read:")
for c, why in SKIPPED:
    print("  ", c, "--", why)
OUT["cells"] = {" ".join(map(str, k)): ({kk: vv for kk, vv in v.items() if kk != "_delta"} if v else None)
                for k, v in CELLS.items()}
json.dump(OUT, open(os.path.join(HERE, "relmeasure_cells.json"), "w"), indent=1)


# ---- figures ------------------------------------------------------------------------------------------------------
def logaxes(ax, ylabel):
    if ax.has_data():   # shortcut: a panel with no cell evaluated yet stays linear, until the evaluations are in
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())   # a y-range under a decade labelled its minor ticks 4x10^0
    ax.set_xlabel(r"training events $D_{\rm train}$"); ax.set_ylabel(ylabel)


def draw_gain(ax, group):
    for p, col in zip(group, ps.CYCLE):
        D, G, lo, hi = [], [], [], []
        for k in KS:
            a, b = m("transfer", p, "scratch", k), m("transfer", p, "fine-tune", k)
            if a is None or b is None:
                continue
            s = band(p, k)[0] or 1.0
            D.append(10 ** (k / 2)); G.append(a / b); lo.append(a / b - a / b / s); hi.append(a / b * s - a / b)
        ax.errorbar(D, G, yerr=[lo, hi], fmt="o-", color=col, capsize=2, label=LAB[p])
    ax.axhline(1, color="0.5", ls=":", label="equal errors")
    logaxes(ax, r"$m_{\rm scratch}/m_{\rm fine\text{-}tune}$")


fig, axes = ps.figure(ncols=2, nrows=2)
for ax, group in zip(axes.flat, GROUPS):
    draw_gain(ax, group)
lims = [ax.get_ylim() for ax in axes.flat]
for ax in axes.flat:   # one y-range on all four panels: gains read across groups, and none spans under a decade
    ax.set_ylim(min(l[0] for l in lims), max(l[1] for l in lims))
ps.layout(fig); ps.apply_headroom(fig)
for ax in axes.flat:   # a fixed corner sat on the ee->WW curve at 10^1.5: the corner covering fewest points
    ps.legend_free(ax, ncol=2, fontsize=ps.LEGEND_MIN_PT)
ps.save(fig, os.path.join(FIG, "relm_gain"))
for i in range(0, len(GROUPS), 2):   # each row its own 1x2 figure, for slides (the 2x2 is unreadable at a third of a slide)
    fig, axes = ps.figure(ncols=2)
    for ax, group in zip(axes, GROUPS[i:i + 2]):
        draw_gain(ax, group)
        ax.set_ylim(min(l[0] for l in lims), max(l[1] for l in lims))
    ps.layout(fig); ps.apply_headroom(fig)
    for ax in axes:
        ps.legend_free(ax, ncol=2, fontsize=ps.LEGEND_MIN_PT)
    ps.save(fig, os.path.join(FIG, f"relm_gain_row{i // 2 + 1}"))

for part, order in (("ee", GROUPS[0] + GROUPS[1]), ("qcd", GROUPS[2] + GROUPS[3])):
    def draw_loss(ax, p):
        for a, col, name in (("scratch", ps.C.blue, "from scratch"), ("fine-tune", ps.C.vermillion, "fine-tuned")):
            ax.plot(*curve(lambda k: m("transfer", p, a, k)), "o-", color=col, label=name)
        logaxes(ax, YLAB)
        ps.process_label(ax, LAB[p])
        ps.legend(ax, "lower left")
    fig, axs = ps.figure(ncols=2, nrows=3)
    for ax, p in zip(axs.flat, order):
        draw_loss(ax, p)
    ps.save(fig, os.path.join(FIG, f"relm_loss_{part}"))
    for i in range(0, len(order), 2):   # each row its own 1x2 figure, for slides (as relm_gain)
        fig, axes = ps.figure(ncols=2)
        for ax, p in zip(axes, order[i:i + 2]):
            draw_loss(ax, p)
        ps.save(fig, os.path.join(FIG, f"relm_loss_{part}_row{i // 2 + 1}"))

    fig, axs = ps.figure(ncols=2, nrows=3)
    bins = np.logspace(-7, 1, 49)
    for ax, p in zip(axs.flat, order):
        for k, ls in ((4, "--"), (8, "-")):
            for a, col, name in (("scratch", ps.C.blue, "from scratch"), ("fine-tune", ps.C.vermillion, "fine-tuned")):
                c = CELLS.get(("transfer", p, a, k))
                if c is None:
                    continue
                x = abs_ln(c["_delta"])
                h, e = np.histogram(x, bins=bins)
                ax.stairs(h / max(len(x), 1) / np.diff(np.log10(e)), e, color=col, ls=ls)
        ax.set_xscale("log")
        ax.set_xlabel(r"$|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$")
        ax.set_ylabel(r"events per unit $\log_{10}$, fraction")
        ps.process_label(ax, LAB[p])
    # colour the arm, line style the size: four short entries clear the process label, "arm, D" ones did not
    from matplotlib.lines import Line2D
    hl = [Line2D([], [], color=ps.C.blue), Line2D([], [], color=ps.C.vermillion),
          Line2D([], [], color="0.4", ls="--"), Line2D([], [], color="0.4")]
    for ax in axs.flat:
        ps.legend(ax, "upper left", handles=hl, labels=["from scratch", "fine-tuned", r"$D_{\rm train}=10^2$",
                                                       r"$D_{\rm train}=10^4$"], fontsize=ps.LEGEND_MIN_PT)
    ps.save(fig, os.path.join(FIG, f"relm_hist_{part}"))

ARM_C = dict(zip(ARMS, [ps.CYCLE[i % len(ps.CYCLE)] for i in range(2, 8)]))
def draw_star(ax, arm, p, what):
    ax.plot(*curve(lambda k: m("star", p, "scratch", k)), "o-", color="k", label="from scratch")
    ax.plot(*curve(lambda k: m("star", p, "step1", k)), "o-", color=ps.C.blue, label="ladder step 1")
    ax.plot(*curve(lambda k: m("star", p, arm, k)), "s--", color=ps.C.vermillion, label=f"+ {what}")   # baseline-plus-one-change label: the baseline is "ladder step 1"
    xa, ya = curve(lambda k: m("star", p, "step1", k, apart=True))
    if len(xa):
        ax.plot(xa, ya, "o", mfc="none", color=ps.C.blue, label="step 1, rerun off record")
    logaxes(ax, YLAB)
    ps.process_label(ax, LAB[p])
    ps.legend(ax, "lower left")


fig, axs = ps.figure(ncols=2, nrows=3)
for ax, (arm, (p, what)) in zip(axs.flat, ARMS.items()):
    draw_star(ax, arm, p, what)
ps.save(fig, os.path.join(FIG, "relm_star"))
_arms = list(ARMS.items())
for i in range(0, len(_arms), 2):   # each row its own 1x2 figure, for slides (as relm_gain)
    fig, axes = ps.figure(ncols=2)
    for ax, (arm, (p, what)) in zip(axes, _arms[i:i + 2]):
        draw_star(ax, arm, p, what)
    ps.save(fig, os.path.join(FIG, f"relm_star_row{i // 2 + 1}"))

fig, (ax, cell) = ps.figure(ncols=2)   # eight curves: the legend takes the second cell
ax.plot(*curve(lambda k: m("star", "ee_ddbar", "scratch", k)), "o-", color="k", label="from scratch")
ax.plot(*curve(lambda k: m("star", "ee_ddbar", "step1", k)), "o-", color=ps.C.blue, label="ladder step 1")
for arm, (_, what) in ARMS.items():
    ax.plot(*curve(lambda k: m("star", "ee_ddbar", arm, k)), "s--", color=ARM_C[arm], label=f"+ {what}")   # baseline-plus-one-change label: the baseline is "ladder step 1"
logaxes(ax, YLAB)
ps.process_label(ax, LAB["ee_ddbar"])
ps.legend_cell(cell, ax)
ps.save(fig, os.path.join(FIG, "relm_star_ddbar"))

def draw_new(ax, p):
    ax.plot(*curve(lambda k: m("new", p, "scratch", k)), "o-", color="k", label="from scratch")
    ax.plot(*curve(lambda k: m("new", p, "step1", k)), "o-", color=ps.C.blue, label="ladder step 1")
    ax.plot(*curve(lambda k: m("new", p, "uu64", k)), "s--", color=ps.C.vermillion, label=r"$e^+e^-\to u\bar u$, 64k steps")
    logaxes(ax, YLAB)
    ps.process_label(ax, LAB[p])
    ps.legend(ax, "lower left")


fig, axs = ps.figure(ncols=2, nrows=2)
for ax, p in zip(axs.flat, NEW):
    draw_new(ax, p)
ps.save(fig, os.path.join(FIG, "relm_new"))
for i in range(0, len(NEW), 2):   # each row its own 1x2 figure, for slides (as relm_gain)
    fig, axes = ps.figure(ncols=2)
    for ax, p in zip(axes, NEW[i:i + 2]):
        draw_new(ax, p)
    ps.save(fig, os.path.join(FIG, f"relm_new_row{i // 2 + 1}"))

# the claims of docs/results.tex (tools/verify_claims.py reads the last {...} line): per read, its verdict, its geometric-mean
# gain and its range over cells; the ladder's inconclusive count
CL = {n.replace(" ", "_"): {"v": r["verdict"], "g": r["geomean_gain"], "lo": min(r["gains"], default=None),
                            "hi": max(r["gains"], default=None)} for n, r in OUT["probes"].items()}
CL["skip_noeval"] = sum(w == "no evaluation" for _, w in SKIPPED)
CL["skip_mse_cells"] = sum(w.startswith("rebuilt") and not str(c).startswith("seed") for c, w in SKIPPED)
CL["skip_mse_seed"] = sum(w.startswith("rebuilt") and str(c).startswith("seed") for c, w in SKIPPED)
CL["ladder_inconclusive"] = sum(OUT["probes"][f"{p} fine-tune"]["verdict"] == "inconclusive" for p in P12)
print(json.dumps(CL))
