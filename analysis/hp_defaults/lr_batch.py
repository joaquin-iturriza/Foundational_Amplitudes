#!/usr/bin/env python3
"""The learning rate as a function of training steps at the protocol batch, and whether batch size confounds it
(plan entry hp_defaults; Joaquin 2026-12-01: "how many steps? Have you looked at dependence with batchsize? Are you
sure some of the effect of the lr is not correlated with the batchsize used?" and "how can you plainly recommend a
single lr for all pretrainings without any mention of training lenght?").

Rows: the searches of lr_figs.load() whose best lr is interior (not within 15 % of the log window from an edge).
Effective batch B_eff = min(training.batchsize, n_train / 2), n_train = D_train per process x processes: the clamp of
experiment.py _init_dataloader, so every search with fewer than 32768 training events ran at half its training set.

1. lr rule (figs/lr_rule_steps, data/lr_rules.json["rules"]): at the protocol batch (training.batchsize 16384, D649),
   per setting and setup (never pooled) with >= MIN_FIT searches, least squares of log10 best lr on log10 steps,
   plus (log10 steps - 3.5)^2 and/or log10 D_train when BIC picks them (the inverted U of sec:lrlaw). Spread: the
   residual standard deviation in log10 lr; the curve is drawn only over the steps the setup's searches cover, at the
   setup's median D_train.
2. lr against batch (figs/lr_vs_batch, ["batch"]): cells of equal setting, setup, half-decade of steps and of D_train
   holding >= 2 effective batches; per optimizer, the slope d log10 lr / d log10 B_eff from the cell-demeaned values
   (cell fixed effects), 95 % bootstrap over cells. Beside it, per setting and setup, the steps and D_train slopes of
   the fit over every batch with and without log10 B_eff as a regressor.
3. How much lr matters against batch (figs/lr_sens_batch, ["sensitivity"]): sensitivity.json's per-search lr spread
   (max over min of the tercile medians of val_loss_no_reg) against B_eff, Spearman rho per setting.
4. Fine-tune lr scale and Muon weight decay against steps at the protocol batch, cosine schedule (figs/scale_wd_steps,
   ["other"]): Spearman rho with steps and D_train per setting and optimizer, the median and quartiles.
Figures 1 and 4 draw Muon with cosine (Joaquin's decision of 2026-12-01) and, for pretraining, the AdamW random-era fit,
the only step trend pretraining has.

    python analysis/hp_defaults/lr_batch.py
"""
import json, math, os, sys
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lr_figs as L
from lr_figs import ps

MIN_FIT = 8
PROTOCOL_B = 16384
OPT = {"AdamW": "AdamW", "MuonAdamW": "Muon", "Adam": "Adam"}
SETTING_C = {"pretraining": ps.C.blue, "scratch": ps.C.orange, "fine-tune": ps.C.green}
SETTING_NAME = {"pretraining": "pretraining", "scratch": "from scratch", "fine-tune": "fine-tuned"}


def b_eff(r):
    return min(r["batchsize"], r["D_total"] / 2)


def design(r, cols):
    t, D = math.log10(r["t_steps"]), math.log10(r["D_per_proc"])
    v = {"t": t, "t2": (t - 3.5) ** 2, "D": D, "B": math.log10(b_eff(r))}
    return [1.0] + [v[c] for c in cols]


def ols(rows, cols):
    X = np.array([design(r, cols) for r in rows])
    y = np.log10([r["eff"] for r in rows])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b
    n = len(y)
    return b, float(res.std(ddof=X.shape[1])), n * math.log(np.mean(res ** 2)) + X.shape[1] * math.log(n)


def _fit_rule(s, sets):
    fits = {tuple(c): ols(s, c) for c in sets}
    cols = min(fits, key=lambda c: fits[c][2])
    b, sd, _ = fits[cols]
    return list(cols), dict(zip(["const"] + list(cols), b.tolist())), sd


def rules(rows, min_fit=None):
    """Per setting and setup at the configured protocol batch: BIC picks the terms among t, (t - 3.5)^2, D_train and
    log10 B_eff (searches below 32768 training events run at B_eff = n_train / 2, so B_eff is a regressor whenever it
    varies; repo review 2026-12-01). Beside it, the move: the BIC fit without B_eff, and the same terms fitted only on
    the searches that ran at B_eff >= 16384. When |corr(log B_eff, log D_train)| >= 0.9 (joint_fit's cut), B and D
    are never offered together (B stands for both): tied, their coefficients cancel and the fit extrapolates."""
    min_fit = min_fit or MIN_FIT
    base = (["t"], ["t", "t2"], ["t", "D"], ["t", "t2", "D"])
    out = []
    for st in L.SETTINGS:
        for lab in L.SETUPS:
            s = [r for r in rows if r["setting"] == st[0] and r["setup_label"] == lab and r["batchsize"] == PROTOCOL_B]
            if len(s) < min_fit:
                continue
            varies = len({b_eff(r) for r in s}) > 1
            lB, lD = np.log10([b_eff(r) for r in s]), np.log10([r["D_per_proc"] for r in s])
            # B and D both offered only when separable (joint_fit's |corr| < 0.9): tied, they cancel and extrapolate
            sep = varies and lD.std() > 0 and abs(float(np.corrcoef(lB, lD)[0, 1])) < 0.9
            withB = tuple(c + ["B"] for c in base if sep or "D" not in c) if varies else ()
            cols, coef, sd = _fit_rule(s, base + withB)
            t = [r["t_steps"] for r in s]
            Dm = float(np.median([r["D_per_proc"] for r in s])); Bm = float(np.median([b_eff(r) for r in s]))
            f = {"setting": st[0], "setup": lab, "n": len(s), "terms": cols,
                 "coef": {k: round(v, 4) for k, v in coef.items()}, "sd_log10": sd,
                 "steps_range": [min(t), max(t)], "D_median": Dm, "B_eff_median": Bm,
                 "D_range": [min(r["D_per_proc"] for r in s), max(r["D_per_proc"] for r in s)],
                 "B_eff_range": [min(b_eff(r) for r in s), max(b_eff(r) for r in s)],
                 "n_beff_protocol": sum(b_eff(r) >= PROTOCOL_B for r in s),
                 "lr_at": {str(k): rule_lr({"coef": coef}, k, Dm, Bm) for k in (1e3, 3e3, 1e4, 3e4, 1e5)
                           if min(t) <= k <= max(t)}}
            c0, k0, sd0 = _fit_rule(s, base)
            f["without_B"] = {"terms": c0, "coef": {k: round(v, 4) for k, v in k0.items()}, "sd_log10": sd0,
                              "lr_at": {k: rule_lr({"coef": k0}, float(k), Dm) for k in f["lr_at"]}}
            sp = [r for r in s if b_eff(r) >= PROTOCOL_B]
            nb = [c for c in cols if c != "B"]
            if len(sp) >= min_fit and (len({r["D_per_proc"] for r in sp}) > 1 or "D" not in nb):
                b, sdp, _ = ols(sp, nb)
                kp = dict(zip(["const"] + nb, b.tolist()))
                f["beff_protocol_only"] = {"n": len(sp), "terms": nb, "coef": {k: round(v, 4) for k, v in kp.items()},
                                           "sd_log10": sdp,
                                           "lr_at": {k: rule_lr({"coef": kp}, float(k), Dm) for k in f["lr_at"]}}
            out.append(f)
    return out


def rule_lr(f, t, D, B=PROTOCOL_B):
    c, lt = f["coef"], math.log10(t)
    v = (c["const"] + c["t"] * lt + c.get("t2", 0) * (lt - 3.5) ** 2 + c.get("D", 0) * math.log10(D)
         + c.get("B", 0) * math.log10(B))
    return 10 ** v


def batch_test(rows):
    cells = defaultdict(list)
    for r in rows:
        cells[(r["setting"], r["setup_label"], L.hd(r["t_steps"]), L.hd(r["D_per_proc"]))].append(r)
    keep = {k: v for k, v in cells.items() if len({round(math.log2(b_eff(r))) for r in v}) >= 2}
    out = {"cells": [], "slope": {}, "confound": []}
    per_opt = defaultdict(list)
    for k, v in keep.items():
        x = np.log10([b_eff(r) for r in v]); y = np.log10([r["eff"] for r in v])
        per_opt[k[1].split(",")[0]].append((x - x.mean(), y - y.mean()))
        byb = defaultdict(list)
        for r in v:
            byb[b_eff(r)].append(r["eff"])
        out["cells"].append({"setting": k[0], "setup": k[1], "log10_steps": k[2], "log10_D": k[3],
                             "points": sorted((b, float(10 ** np.median(np.log10(e))), len(e)) for b, e in byb.items())})
    rng = np.random.default_rng(0)
    for opt, cs in per_opt.items():
        def slope(idx):
            x = np.concatenate([cs[i][0] for i in idx]); y = np.concatenate([cs[i][1] for i in idx])
            return float((x * y).sum() / (x * x).sum()) if (x * x).sum() > 0 else float("nan")
        boot = [slope(rng.integers(0, len(cs), len(cs))) for _ in range(2000)]
        out["slope"][opt] = {"slope": slope(range(len(cs))), "ci95": np.nanpercentile(boot, [2.5, 97.5]).tolist(),
                             "n_cells": len(cs), "n_searches": int(sum(len(c[0]) for c in cs))}
    for st in L.SETTINGS:
        for lab in L.SETUPS:
            s = [r for r in rows if r["setting"] == st[0] and r["setup_label"] == lab]
            if len(s) < MIN_FIT or len({round(math.log2(b_eff(r))) for r in s}) < 2:
                continue
            b0, sd0, _ = ols(s, ["t", "t2", "D"]); b1, sd1, _ = ols(s, ["t", "t2", "D", "B"])
            out["confound"].append({"setting": st[0], "setup": lab, "n": len(s),
                                    "without_B": dict(zip(["const", "t", "t2", "D"], b0.round(3).tolist()), sd=sd0),
                                    "with_B": dict(zip(["const", "t", "t2", "D", "B"], b1.round(3).tolist()), sd=sd1),
                                    "rho_B_D": float(stats.spearmanr([b_eff(r) for r in s], [r["D_per_proc"] for r in s])[0])})
    return out


def sensitivity(rows):
    by = {r["sweep"]: r for r in L.load()}
    sens = json.load(open(os.path.join(HERE, "data", "sensitivity.json")))["searches"]
    pts = [(s["setting"], b_eff(by[s["sweep"]]), s["spread"], by[s["sweep"]]["optimizer"], s["mattered"])
           for s in sens if s["hp"] == "training.lr" and s["sweep"] in by and s.get("spread")]
    out = {}
    for st, _ in L.SETTINGS:
        p = [q for q in pts if q[0] == st]
        if len(p) >= 5 and len({q[1] for q in p}) > 1:
            rho, pv = stats.spearmanr([q[1] for q in p], [q[2] for q in p])
            out[st] = {"n": len(p), "rho": float(rho), "p": float(pv), "n_batches": len({q[1] for q in p})}
        else:
            out[st] = {"n": len(p), "n_batches": len({q[1] for q in p})}
    return pts, out


def other(inv):
    out = []
    for key, sk in (("lr_scale", "lr_scale"), ("muon_wd", "muon_weight_decay")):
        for st, _ in L.SETTINGS:
            for opt in ("AdamW", "MuonAdamW"):
                s = [x for x in inv if x["setting"] == st and x["optimizer"] == opt and sk in str(x.get("swept"))
                     and x.get(key) is not None and x["scheduler"] == "CosineAnnealingLR"]
                if len(s) < MIN_FIT:
                    continue
                v = [float(x[key]) for x in s]
                t = [x["t_steps"] for x in s]; D = [x["D_per_proc"] for x in s]
                rt, pt = stats.spearmanr(t, v); rd, pd = stats.spearmanr(D, v)
                out.append({"hp": key, "setting": st, "optimizer": OPT[opt], "n": len(s), "rho_steps": float(rt),
                            "p_steps": float(pt), "rho_D": float(rd), "p_D": float(pd),
                            "median": float(np.median(v)), "q25_q75": np.percentile(v, [25, 75]).tolist(),
                            "steps_range": [min(t), max(t)],
                            "points": [(a, b) for a, b in zip(t, v)]})
    return out


ONLY = set(sys.argv[1:])   # figure names to draw; none = all


def save(fig, base):
    if ONLY and base not in ONLY:
        plt.close(fig)
        return None
    for ax in fig.axes:
        ax.xaxis.set_minor_formatter(NullFormatter())   # minor labels overlap on axes spanning under a decade
    ps.layout(fig)
    return ps.save(fig, os.path.join(L.FIGS, base))


def shown_setup(lab, st):
    """Joaquin 2026-12-01 decided Muon and cosine: those setups, plus the one step trend pretraining has (AdamW)."""
    return lab.startswith("Muon") and "cosine" in lab or (st == "pretraining" and lab == "AdamW, MSE, random")


def fig_rules(all_rows, fits):
    """Fitted setups: their searches, the fit and its band. Setups too few to fit in a setting where the current
    optimizer (Muon) has protocol-batch searches: their searches alone. Best lrs at a window edge: crosses."""
    rows = [r for r in all_rows if not r["edge"]]
    shown = set()
    fig, cells = ps.figure(1, 3)
    for ax, (st, _) in zip(cells, L.SETTINGS):
        fitted = {f["setup"] for f in fits if f["setting"] == st and shown_setup(f["setup"], st)}
        extra = {r["setup_label"] for r in all_rows if r["setting"] == st and r["batchsize"] == PROTOCOL_B
                 and shown_setup(r["setup_label"], st)} - fitted
        for lab in fitted | extra:
            c, m = L.SETUPS[lab]
            e = [r for r in all_rows if r["setting"] == st and r["setup_label"] == lab and r["edge"]
                 and r["batchsize"] == PROTOCOL_B]
            ax.scatter([r["t_steps"] for r in e], [r["eff"] for r in e], marker="x", color=c, alpha=0.6)
            shown.add(lab)
        for lab in extra:
            c, m = L.SETUPS[lab]
            p = [r for r in rows if r["setting"] == st and r["setup_label"] == lab and r["batchsize"] == PROTOCOL_B]
            ax.scatter([r["t_steps"] for r in p], [r["eff"] for r in p], marker=m, color=c, alpha=0.5)
        for f in [f for f in fits if f["setting"] == st and f["setup"] in fitted]:
            c, m = L.SETUPS[f["setup"]]
            p = [r for r in rows if r["setting"] == st and r["setup_label"] == f["setup"] and r["batchsize"] == PROTOCOL_B]
            full = [r for r in p if b_eff(r) >= PROTOCOL_B]
            half = [r for r in p if b_eff(r) < PROTOCOL_B]
            a = 0.2 if "random" in f["setup"] else 0.5
            ax.scatter([r["t_steps"] for r in full], [r["eff"] for r in full], marker=m, color=c, alpha=a)
            ax.scatter([r["t_steps"] for r in half], [r["eff"] for r in half], marker=m, facecolors="none",
                       edgecolors=c, alpha=a)
            ts = np.logspace(*np.log10(f["steps_range"]), 50)
            y = np.array([rule_lr(f, t, f["D_median"], f["B_eff_median"]) for t in ts])
            ax.plot(ts, y, color=c)
            ax.fill_between(ts, y / 10 ** f["sd_log10"], y * 10 ** f["sd_log10"], color=c, alpha=0.15, lw=0)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"$t$")
        ax.set_ylabel({"pretraining": r"$\eta^*_{\rm pretrain}$", "scratch": r"$\eta^*_{\rm scratch}$",
                       "fine-tune": r"$(\eta\,s)^*_{\rm ft}$"}[st])
    labs = sorted(shown, key=list(L.SETUPS).index)
    for lab in labs:
        c, m = L.SETUPS[lab]
        cells[0].scatter([], [], marker=m, color=c, label=lab)
    cells[0].scatter([], [], marker="o", facecolors="none", edgecolors=ps.C.grey, label=r"batch $= D_{\rm train}/2$")
    cells[0].scatter([], [], marker="x", color=ps.C.grey, label="at window edge")
    cells[0].plot([], [], color=ps.C.grey, label=r"fit $\pm1\sigma$")
    L.place_legend(fig, cells)
    return save(fig, "lr_rule_steps")


def fig_batch(bt):
    fig, cells = ps.figure(1, 2)
    for ax, opt in zip(cells, ("AdamW", "Muon")):
        for c in [c for c in bt["cells"] if c["setup"].split(",")[0] == opt]:
            b = [p[0] for p in c["points"]]; lr = [p[1] for p in c["points"]]
            ax.plot(b, lr, color=SETTING_C[c["setting"]], marker="o", alpha=0.6)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"$B_{\rm eff}$")
        ax.set_ylabel(rf"$\eta^*_{{\rm {opt}}}$")
    for st, c in SETTING_C.items():
        cells[0].plot([], [], color=c, marker="o", label=SETTING_NAME[st])
    L.place_legend(fig, cells)
    return save(fig, "lr_vs_batch")


def fig_sens(pts):
    fig, cells = ps.figure(1, 3)
    for ax, (st, _) in zip(cells, L.SETTINGS):
        for opt, m in (("AdamW", "o"), ("MuonAdamW", "^")):
            for mat in (True, False):
                p = [q for q in pts if q[0] == st and q[3] == opt and q[4] == mat]
                if p:
                    ax.scatter([q[1] for q in p], [q[2] for q in p], marker=m, alpha=0.5,
                               facecolors=SETTING_C[st] if mat else "none", edgecolors=SETTING_C[st])
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"$B_{\rm eff}$")
        ax.set_ylabel(r"$(\max_k \tilde L_k/\min_k \tilde L_k)_{\rm %s}$" % {"pretraining": "pretrain", "fine-tune": "ft"}.get(st, st))
    cells[0].scatter([], [], marker="o", color=ps.C.grey, label="AdamW")
    cells[0].scatter([], [], marker="^", color=ps.C.grey, label="Muon")
    cells[0].scatter([], [], marker="o", facecolors="none", edgecolors=ps.C.grey, label="within shuffle null")
    L.place_legend(fig, cells)
    return save(fig, "lr_sens_batch")


def fig_other(oth):
    """Muon with cosine (Joaquin's decided setup), per setting, with its median and quartiles over the steps it covers."""
    fig, cells = ps.figure(1, 2)
    drawn = set()
    for ax, key, ylab in ((cells[0], "lr_scale", r"$s^*$"), (cells[1], "muon_wd", r"$\lambda^*_{\rm Muon}$")):
        for o in [o for o in oth if o["hp"] == key and o["optimizer"] == "Muon"]:
            c = SETTING_C[o["setting"]]
            ax.scatter([p[0] for p in o["points"]], [p[1] for p in o["points"]], marker="^", alpha=0.5, color=c)
            ax.plot(o["steps_range"], [o["median"]] * 2, color=c)
            ax.fill_between(o["steps_range"], *[[q] * 2 for q in o["q25_q75"]], color=c, alpha=0.15, lw=0)
            drawn.add(o["setting"])
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"$t$"); ax.set_ylabel(ylab)
    for st in sorted(drawn):
        cells[1].scatter([], [], marker="^", color=SETTING_C[st], label=SETTING_NAME[st])
    cells[1].plot([], [], color=ps.C.grey, label="median, quartiles")
    cells[1].plot([], [], ls="", label=r"searches before $\lambda$ fixed")  # pre-D738 searches; D738 fixes Muon weight decay at 0.01; these searches predate it
    L.place_legend(fig, [cells[1], cells[0]])
    return save(fig, "scale_wd_steps")


ADAMW_LAW = "AdamW, MSE, random"   # the setup whose lr laws span the steps (sec:lrlaw); Joaquin 2026-12-01 takes them for Muon


def muon_vs_adamw(all_rows, fits):
    """Each Muon search's best lr against the AdamW law of its setting at its own steps and D_train, with the
    law's +-1 sigma; inside = within that band (window-edge bests are bounds and counted apart)."""
    law = {f["setting"]: f for f in fits if f["setup"] == ADAMW_LAW}
    pts = []
    for r in all_rows:
        f = law.get(r["setting"])
        if r["optimizer"] != "MuonAdamW" or r["batchsize"] != PROTOCOL_B or f is None:
            continue
        pred = rule_lr(f, r["t_steps"], r["D_per_proc"], b_eff(r))
        inside_steps = f["steps_range"][0] <= r["t_steps"] <= f["steps_range"][1]
        pts.append({"setting": r["setting"], "sweep": r["sweep"], "steps": r["t_steps"], "D": r["D_per_proc"],
                    "lr": r["eff"], "law": pred, "edge": r["edge"], "in_steps": inside_steps,
                    "log10_off": math.log10(r["eff"] / pred), "inside": abs(math.log10(r["eff"] / pred)) <= f["sd_log10"]})
    summ = {}
    for st, _ in L.SETTINGS:
        p = [q for q in pts if q["setting"] == st and not q["edge"]]
        if p:
            off = [q["log10_off"] for q in p]
            summ[st] = {"n": len(p), "share_inside_1sigma": sum(q["inside"] for q in p) / len(p),
                        "median_ratio": 10 ** float(np.median(off)), "sigma_factor": 10 ** law[st]["sd_log10"],
                        "n_edge": sum(q["edge"] for q in pts if q["setting"] == st)}
    return pts, summ


def fig_muon_adamw(pts, fits):
    law = {f["setting"]: f for f in fits if f["setup"] == ADAMW_LAW}
    fig, ax = ps.figure(1, 1)
    pts = [q for q in pts if not q["edge"]]   # edge bests are bounds: counted in lr_rules.json, not drawn
    lo = min(q["law"] for q in pts) / 1.5; hi = max(q["law"] for q in pts) * 1.5   # x range of the data
    x = np.logspace(math.log10(lo), math.log10(hi), 20)
    ax.plot(x, x, color=ps.C.grey, label="AdamW law")
    for st, _ in L.SETTINGS:
        if st not in law:
            continue
        c = SETTING_C[st]
        f = 10 ** law[st]["sd_log10"]
        ax.fill_between(x, x / f, x * f, color=c, alpha=0.12, lw=0)
        for edge, m in ((False, "^"),):
            p = [q for q in pts if q["setting"] == st and q["edge"] == edge]
            if p:
                ax.scatter([q["law"] for q in p], [q["lr"] for q in p], marker=m, color=c, alpha=0.6,
                           label=f"{SETTING_NAME[st]}" if not edge else None)
    ax.fill_between([], [], [], color=ps.C.grey, alpha=0.2, label=r"$\pm1\sigma$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$\eta_{\rm AdamW\ law}(t, D_{\rm train}, B_{\rm eff})$")
    ax.set_ylabel(r"$\eta^*_{\rm Muon}$")
    ax.set_xlim(lo, hi)
    L.place_legend(fig, [ax])
    return save(fig, "muon_on_adamw_law")


def layer_decay():
    """Fine-tune searches that varied the layer-wise lr decay: each full-budget trial's val_loss_no_reg over its
    search's best, against the decay; binned medians per optimizer; the per-search tercile spread from
    sensitivity.json (lr trend removed) beside."""
    inv = json.load(open(os.path.join(HERE, "data", "inventory.json")))
    sens = {(s["sweep"], s["hp"]): s for s in json.load(open(os.path.join(HERE, "data", "sensitivity.json")))["searches"]}
    out = {"AdamW": [], "Muon": []}
    spreads = {"AdamW": [], "Muon": []}
    for x in inv:
        if x["setting"] != "fine-tune" or "fine_tune.layer_decay" not in str(x.get("swept")):
            continue
        tr = [t for t in x["trials"] if t.get("val_from") == "val_loss_no_reg" and t.get("hp")
              and t["hp"].get("fine_tune.layer_decay") is not None and t.get("val_loss")]
        tmax = max((t.get("t_steps") or 0) for t in tr) if tr else 0
        tr = [t for t in tr if (t.get("t_steps") or 0) >= 0.9 * tmax]   # full budget, as sensitivity.py
        if len(tr) < 3:
            continue
        b = min(t["val_loss"] for t in tr)
        if b <= 0:
            continue
        opt = OPT.get(x["optimizer"])
        if opt not in out:
            continue
        out[opt] += [(float(t["hp"]["fine_tune.layer_decay"]), t["val_loss"] / b) for t in tr]
        s = sens.get((x["sweep"], "fine_tune.layer_decay"))
        if s and s.get("spread"):
            spreads[opt].append(s["spread"])
    edges = np.linspace(0.5, 1.0, 11)
    summ = {}
    for opt, p in out.items():
        if not p:
            continue
        d = np.array([q[0] for q in p]); v = np.array([q[1] for q in p])
        med = []
        for a, c in zip(edges[:-1], edges[1:]):
            v_ = v[(d >= a) & (d < c + 1e-9)]
            if len(v_) >= 5:
                med.append((float((a + c) / 2), float(np.median(v_)), int(len(v_)), *np.percentile(v_, [25, 75]).tolist()))
        summ[opt] = {"n_trials": len(p), "n_searches": None, "bins": med,
                     "bin_median_max_over_min": max(m[1] for m in med) / min(m[1] for m in med),
                     "tercile_spread_median": float(np.median(spreads[opt])) if spreads[opt] else None,
                     "tercile_spread_q25_q75": np.percentile(spreads[opt], [25, 75]).tolist() if spreads[opt] else None,
                     "n_spread_searches": len(spreads[opt])}
    return out, summ


def fig_layer_decay(out, summ):
    """Per bin of the decay (width 0.05, >= 5 trials): the median of the trials' loss over their search's best
    (the quartiles, in lr_rules.json, span 1.1 to 120: the lr each trial drew dominates them)."""
    fig, ax = ps.figure(1, 1)
    for opt, c, m in (("AdamW", ps.C.blue, "o"), ("Muon", ps.C.vermillion, "^")):
        if opt not in summ:
            continue
        b = summ[opt]["bins"]
        x = [q[0] for q in b]
        ax.plot(x, [q[1] for q in b], color=c, marker=m, label=f"{opt}, median")
    ax.axhline(L.SEED, color=ps.C.grey, ls="--", label="seed-to-seed spread")
    ax.set_yscale("log")
    ax.set_ylim(bottom=1.0)   # the ratio is >= 1 by construction; keeps the seed-spread line on the axes
    ax.set_xlabel(r"$\gamma_{\rm layer}$")
    ax.set_ylabel(r"$L_{\rm val}/L_{\rm val}^{\rm best}$")
    ps.legend(ax, loc="upper right")
    return save(fig, "layer_decay_loss")


B_BINS = [(0, 64, r"$B\leq64$"), (64, 512, r"$B\leq512$"), (512, 4096, r"$B\leq4096$"),
          (4096, 16383, r"$B<16384$"), (16383, 1e9, r"$B\geq16384$")]   # each bin is above the one before
T_BINS = [(0, 300, r"$t\leq300$"), (300, 3000, r"$t\leq3000$"), (3000, 30000, r"$t\leq30000$"),
          (30000, 1e9, r"$t>30000$")]
D_SIZE = [(0, 1e3, 8, r"$D_{\rm train}\leq10^3$"), (1e3, 3e4, 22, r"$D_{\rm train}\leq3{\cdot}10^4$"),
          (3e4, 1e9, 50, r"$D_{\rm train}>3{\cdot}10^4$")]
OPT_M = {"AdamW": "o", "MuonAdamW": "^"}


FIT_SETUP = {"AdamW": "AdamW, MSE, random", "Muon": "Muon, cosine, het. loss"}   # the joint fits drawn
MIN_BIN = 5


def joint_lr(f, t, B, D):
    """The joint fit, with its (log10 t - 3.5)^2 term where BIC prefers it (the inverted U a line in log t misses)."""
    v = {"t": math.log10(t), "B": math.log10(B), "D": math.log10(D), "t2": (math.log10(t) - 3.5) ** 2}
    if f["t2_preferred_by_BIC"]:
        return 10 ** (f["const_t2"] + sum(c_ * v[c] for c, c_ in f["with_t2"].items()))
    return 10 ** (f["const"] + sum(f["coef"][c][0] * v[c] for c in f["terms"]))


def fig_2d(rows, jf, xname, cbins, base, xlabel):
    """Per setting (panel), optimizer (AdamW solid, Muon dashed; the setups FIT_SETUP) and colour bin of the other
    axis: the median best lr per half-decade of x, with the interquartile band (the spread the passed design of 2026-12-01 names), bins
    of at least MIN_BIN interior searches; dotted, the joint fit at the colour bin's median of the other axis and of D_train."""
    xv = (lambda r: r["t_steps"]) if xname == "t" else b_eff
    cv = b_eff if xname == "t" else (lambda r: r["t_steps"])
    cols = ps.sequence(len(cbins))
    fig, cells = ps.figure(1, 3)
    for ax, (st, _) in zip(cells, L.SETTINGS):
        for opt, ls in (("AdamW", "-"), ("Muon", "--")):
            sub = [r for r in rows if r["setting"] == st and r["setup_label"] == FIT_SETUP[opt]]
            f = next((j for j in jf if j["setting"] == st and j["setup"] == FIT_SETUP[opt]), None)
            for ci, cb in enumerate(cbins):
                p = [r for r in sub if cb[0] < cv(r) <= cb[1]]
                byx = defaultdict(list)
                for r in p:
                    byx[L.hd(xv(r))].append(r)
                xs = sorted(k for k, v in byx.items() if len(v) >= MIN_BIN)
                if not xs:
                    continue
                q = [np.percentile([r["eff"] for r in byx[k]], [25, 50, 75]) for k in xs]
                X = [10 ** k for k in xs]
                ax.plot(X, [v[1] for v in q], ls=ls, color=cols[ci], marker="o" if opt == "AdamW" else "^", ms=3)
                ax.fill_between(X, [v[0] for v in q], [v[2] for v in q], color=cols[ci], alpha=0.12, lw=0)
                if f:
                    used = [r for k in xs for r in byx[k]]
                    mo = float(np.median([cv(r) for r in used])); mD = float(np.median([r["D_per_proc"] for r in used]))
                    xx = np.logspace(min(xs), max(xs), 20)
                    yy = [joint_lr(f, x, mo, mD) if xname == "t" else joint_lr(f, mo, x, mD) for x in xx]
                    ax.plot(xx, yy, ls=":", color=cols[ci], lw=1)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel({"pretraining": r"$\eta^*_{\rm pretrain}$", "scratch": r"$\eta^*_{\rm scratch}$",
                       "fine-tune": r"$(\eta\,s)^*_{\rm ft}$"}[st])
    for ci, b in enumerate(cbins):
        cells[0].plot([], [], color=cols[ci], label=b[2])
    cells[0].plot([], [], color=ps.C.grey, ls="-", marker="o", ms=3, label="AdamW, median")
    cells[0].plot([], [], color=ps.C.grey, ls="--", marker="^", ms=3, label="Muon, median")
    cells[0].plot([], [], color=ps.C.grey, ls=":", label="joint fit")
    L.place_legend(fig, cells)
    return save(fig, base)


def matched_pairs(rows):
    """Loss against optimizer: median over matched cells (setting, half-decade of steps, of D_train) of the ratio of
    two setups' median best lr, for the pairs that separate them."""
    c = defaultdict(lambda: defaultdict(list))
    for r in rows:
        c[(r["setting"], L.hd(r["t_steps"]), L.hd(r["D_per_proc"]))][r["setup_label"]].append(math.log10(r["eff"]))
    out = []
    for a, b in (("Muon, cosine, het. loss", "AdamW, cosine, het. loss"),     # optimizer, same loss
                 ("AdamW, cosine, het. loss", "AdamW, cosine, MSE"),          # loss, same optimizer
                 ("AdamW, cosine, het. loss", "AdamW, MSE, random"),
                 ("Muon, cosine, MSE", "AdamW, cosine, MSE"),
                 ("Muon, cosine, het. loss", "AdamW, MSE, random")):
        for st, _ in L.SETTINGS:
            ks = [k for k, v in c.items() if k[0] == st and a in v and b in v]
            if ks:
                rat = [float(np.median(c[k][a]) - np.median(c[k][b])) for k in ks]
                out.append({"num": a, "den": b, "setting": st, "cells": len(ks),
                            "n_num": sum(len(c[k][a]) for k in ks), "n_den": sum(len(c[k][b]) for k in ks),
                            "median_ratio": 10 ** float(np.median(rat)), "ratios": [10 ** x for x in rat]})
    return out


def joint_fit(rows, rho_cut=0.9, std_cut=0.05):
    """Per setting and setup (>= MIN_FIT interior searches, every batch): log10 lr = a + alpha log10 t + beta log10 B
    (+ gamma log10 D_train when |corr(log B, log D)| < 0.9, else B stands for both), 95 % bootstrap over searches
    (1000). Beside it: the same with (log10 t - 3.5)^2, and the edge counts per steps bin."""
    out = []
    rng = np.random.default_rng(1)
    for st, _ in L.SETTINGS:
        for lab in L.SETUPS:
            s = [r for r in rows if r["setting"] == st and r["setup_label"] == lab and not r["edge"]]
            if len(s) < MIN_FIT:
                continue
            lB = np.log10([b_eff(r) for r in s]); lD = np.log10([r["D_per_proc"] for r in s])
            lt = np.log10([r["t_steps"] for r in s])
            rho = float(np.corrcoef(lB, lD)[0, 1]) if lB.std() > 0 and lD.std() > 0 else 1.0
            sep = abs(rho) < rho_cut
            cols = ["t", "B", "D"] if sep else ["t", "B"]
            if lB.std() < std_cut:
                cols = ["t", "D"] if lD.std() > std_cut else ["t"]
            X = np.array([design(r, cols) for r in s]); y = np.log10([r["eff"] for r in s])
            b = np.linalg.lstsq(X, y, rcond=None)[0]
            boot = [np.linalg.lstsq(X[i], y[i], rcond=None)[0] for i in (rng.integers(0, len(y), len(y)) for _ in range(1000))]
            ci = np.percentile(boot, [2.5, 97.5], axis=0)
            X2 = np.array([design(r, cols + ["t2"]) for r in s]); b2 = np.linalg.lstsq(X2, y, rcond=None)[0]
            r2 = y - X2 @ b2; r1 = y - X @ b
            n = len(y)
            bic1 = n * math.log(np.mean(r1 ** 2)) + X.shape[1] * math.log(n)
            bic2 = n * math.log(np.mean(r2 ** 2)) + X2.shape[1] * math.log(n)
            allr = [r for r in rows if r["setting"] == st and r["setup_label"] == lab]
            out.append({"setting": st, "setup": lab, "n": n, "n_edge": sum(r["edge"] for r in allr),
                        "n_edge_top": sum(r["edge"] and (r["lr_edge_pos"] or 0) > 0.5 for r in allr),
                        "corr_logB_logD": rho, "corr_logt_logB": float(np.corrcoef(lt, lB)[0, 1]) if lB.std() > 0 else None,
                        "B_and_D_separable": sep, "terms": cols, "const": float(b[0]),
                        "coef": {c: [float(b[i + 1]), float(ci[0][i + 1]), float(ci[1][i + 1])] for i, c in enumerate(cols)},
                        "sd_log10": float(r1.std(ddof=X.shape[1])),
                        "with_t2": {c: float(v) for c, v in zip(cols + ["t2"], b2[1:])}, "const_t2": float(b2[0]),
                        "t2_preferred_by_BIC": bic2 < bic1,
                        "steps_bins": [{"log10_t": [lo, hi], "n": len(q), "n_edge": sum(r["edge"] for r in q),
                                        "median_B": float(np.median([b_eff(r) for r in q])),
                                        "median_D": float(np.median([r["D_per_proc"] for r in q]))}
                                       for lo, hi in ((0, 2.75), (2.75, 3.25), (3.25, 3.75), (3.75, 6))
                                       for q in [[r for r in allr if lo <= math.log10(r["t_steps"]) < hi]] if q]})
    return out


def robustness(rows, all_rows):
    """The unsourced cuts at neighbouring values (repo review 2026-12-01): MIN_FIT (which setups get an lr rule; the
    rules' coefficients do not depend on it), the joint fit's collinearity cut on |corr(log B, log D)| and its
    no-spread cut on the std of log B and log D (the terms and the steps slope alpha), MIN_BIN (half-decade bins kept in the
    binned-median figures, per setting, fitted setup and x axis, pooled over the colour axis)."""
    out = {"MIN_FIT": {str(m): sorted([f["setting"], f["setup"], f["n"]] for f in rules(rows, m)) for m in (6, MIN_FIT, 12)},
           "joint_fit": {}, "MIN_BIN": {}}
    for rc, sc in ((0.8, 0.05), (0.9, 0.05), (0.95, 0.05), (0.9, 0.02), (0.9, 0.1)):
        out["joint_fit"][f"rho<{rc}, std>{sc}"] = {f"{j['setting']} | {j['setup']}": {"terms": j["terms"],
                                                    "alpha_t": round(j["coef"]["t"][0], 3),
                                                    "B": round(j["coef"]["B"][0], 3) if "B" in j["coef"] else None}
                                                    for j in joint_fit(all_rows, rc, sc)}
    for mb in (3, MIN_BIN, 8):
        n = 0
        for st, _ in L.SETTINGS:
            for opt in FIT_SETUP.values():
                for xv in ((lambda r: r["t_steps"]), b_eff):
                    byx = defaultdict(int)
                    for r in rows:
                        if r["setting"] == st and r["setup_label"] == opt:
                            byx[L.hd(xv(r))] += 1
                    n += sum(v >= mb for v in byx.values())
        out["MIN_BIN"][str(mb)] = n
    return out


def main():
    all_rows = [r for r in L.load() if r["D_total"]]
    rows = [r for r in all_rows if not r["edge"]]
    fits = rules(rows)
    bt = batch_test(rows)
    pts, sens = sensitivity(rows)
    inv = [x for x in json.load(open(os.path.join(HERE, "data", "inventory.json")))
           if x["batchsize"] == PROTOCOL_B and x["best_val_from"] == "val_loss_no_reg" and x["t_steps"] and x["D_per_proc"]]
    oth = other(inv)
    fig_rules(all_rows, fits); fig_batch(bt); fig_sens(pts); fig_other(oth)
    mpts, msumm = muon_vs_adamw(all_rows, fits)
    fig_muon_adamw(mpts, fits)
    jf = joint_fit(all_rows)
    fig_2d(rows, jf, "t", B_BINS, "lr_steps_by_batch", r"$t$")
    fig_2d(rows, jf, "B", T_BINS, "lr_batch_by_steps", r"$B_{\rm eff}$")
    mp = matched_pairs(rows)
    for m in mp:
        print("PAIR", m["num"], "/", m["den"], m["setting"], m["cells"], m["n_num"], m["n_den"], "%.2f" % m["median_ratio"])
    for j in jf:
        print("JOINT", j["setting"], j["setup"], j["n"], "edge", j["n_edge"], "top", j["n_edge_top"],
              "rBD %.2f" % j["corr_logB_logD"], {c: "%.2f [%.2f, %.2f]" % tuple(v) for c, v in j["coef"].items()},
              "sd %.2f" % j["sd_log10"], "t2" if j["t2_preferred_by_BIC"] else "", {c: round(v, 2) for c, v in j["with_t2"].items()})
    ld, ldsumm = layer_decay()
    fig_layer_decay(ld, ldsumm)
    print("MUON_ON_ADAMW", msumm)
    print("LAYER_DECAY", {k: {kk: vv for kk, vv in v.items() if kk != "bins"} for k, v in ldsumm.items()},
          {k: [tuple(round(q, 3) for q in b) for b in v["bins"]] for k, v in ldsumm.items()})
    for o in oth:
        o.pop("points")
    json.dump({"protocol_batch": PROTOCOL_B, "rules": fits, "batch": bt, "sensitivity": sens, "other": oth,
               "muon_on_adamw_law": {"summary": msumm, "points": mpts}, "layer_decay": ldsumm, "joint_fit": jf,
               "matched_pairs": mp, "robustness": robustness(rows, all_rows)},
              open(os.path.join(HERE, "data", "lr_rules.json"), "w"), indent=1)
    for f in fits:
        print("RULE", f["setting"], f["setup"], f["n"], f["terms"], f["coef"], f"sd {f['sd_log10']:.3f}",
              "steps", f["steps_range"], "D", f["D_range"], "Beff16384", f["n_beff_protocol"],
              {k: f"{v:.2e}" for k, v in f["lr_at"].items()})
    print("SLOPE", bt["slope"])
    for c in bt["confound"]:
        print("CONF", c)
    print("SENS", sens)
    for o in oth:
        print("OTHER", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items()})


if __name__ == "__main__":
    main()
