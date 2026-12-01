"""How each preprocessing affects pretraining and fine-tune accuracy (Joaquin 2026-11-30: "it would be nice to get an
idea of how the preprocessings affect finetune an pretraining performance"): every target side by side, from data
already read, in median |ln(|M|^2_pred/|M|^2_true)|.

    effect_pretraining  each parent on its own training processes' test events:
        catalog_v4 parents   the median over the training classes of each class's median (data/score_ft_cat_parents.json,
                             score.py ft on each parent's sigma_stage/preds_test.npz, its final model, D276)
        Z+ng joint parents   the joint n<=3 parent per n = 1, 2, 3, raw (data/zng_joint_benchmark.json)
    effect_finetune     each target on the fine-tune probes per D_ft (data/read.json, read.py): fine-tuned from the
                        target's parent (filled circle) and the same target from scratch at the same D (open square):
        KIT e+e- -> u u~ g, u u~ g g at 1e5 events, bulk core: fine-tuned from the catalog parent; from scratch = the
                             training-region read; Z+4g at D_ft 1e3, 1e4 from the n<=3 parent; catalog H5 one loop per
                             class at D_ft 1e3, 1e4 (median over 28 classes); e+e- -> t t~ one loop, bulk core, at 1e3, 1e4
    effect_gain         per probe the gain epsilon_scratch / epsilon_fine-tuned of each target (> 1: pretraining helps)
Rows: verdict_figs.ORDER (D663 names), every figure the same rows; an arm without a run in a setting is an empty row
(verdict_figs.SAME: an arm identical to another there shows that arm's number); an open marker is a run failing the
curve test (read.py flags).
    python analysis/preproc_settle/effect_figs.py   # -> figs/effect_{pretraining,finetune,gain}
"""
import json, math, os, sys

import numpy as np
from matplotlib.ticker import NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import plot_style as ps  # noqa: E402
from verdict_figs import ARMS, ORDER, SAME, setting  # noqa: E402

ROWS = [a for a in ORDER]
XL = r"$\mathrm{med}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$"
FT = [("phase space, fine-tuned (bulk core)", "training region", "ee_uug_me2 bulk core", r"$e^+e^-\to u\bar ug$, $D=10^5$"),
      ("phase space, fine-tuned (bulk core)", "training region", "ee_uugg_me2 bulk core", r"$e^+e^-\to u\bar ugg$, $D=10^5$"),
      ("legs, fine-tuned", "legs, from scratch (control)", "Z+4g D_ft 1000", r"$Z+4g$, $D=10^3$"),
      ("legs, fine-tuned", "legs, from scratch (control)", "Z+4g D_ft 10000", r"$Z+4g$, $D=10^4$"),
      ("loops, fine-tuned", "loops, from scratch (control)", "catalog H5 D_ft 1000 per class (median over 28 classes)",
       r"one loop, catalogue, $D=10^3$"),
      ("loops, fine-tuned", "loops, from scratch (control)", "catalog H5 D_ft 10000 per class (median over 28 classes)",
       r"one loop, catalogue, $D=10^4$"),
      ("loops, fine-tuned", "loops, from scratch (control)", "t tbar one-loop bulk core D_ft 1000", r"$t\bar t$ one loop, $D=10^3$"),
      ("loops, fine-tuned", "loops, from scratch (control)", "t tbar one-loop bulk core D_ft 10000", r"$t\bar t$ one loop, $D=10^4$")]


def J(f):
    return json.load(open(os.path.join(HERE, "data", f)))


def arm_val(r, a, copy=True):
    """[value, curve ok] of arm a in read r, through SAME where the arm is identical to another there (copy=False: a
    fine-tune from the catalogue parent, whose parents differ even where the KIT targets are the same)"""
    if r is None:
        return None
    v = r["arms"].get(a) or (copy and r["arms"].get(SAME.get(setting(r["read"]) or "", {}).get(a, "")))
    return v if v and v[0] is not None else None


def get(axis, read):
    r = next((r for r in J("read.json")["reads"] if r["axis"] == axis and r["read"] == read), None)
    if r is not None and axis.startswith("phase space, fine-tuned"):
        # the KIT catalogue fine-tunes' curve flags from the like-for-like curve test (kit_curves rawread: validation
        # against the training-event loss at the same EMA weights, no L2; preproc_settle step 13), read.py's run of
        # each arm (the _r3 rerun where there is one)
        q = {**J("kit_curves_raw_catft_read.json")["rows"], **J("kit_curves_raw_catft_lxplus_read.json")["rows"],
             **J("kit_curves_raw_catft_a7_read.json")["rows"], **J("kit_curves_raw_catft_a2_read.json")["rows"]}   # CC, lxplus, CC A7, CC A2
        p = read.split()[0]
        r = json.loads(json.dumps(r))
        for a, v in r["arms"].items():
            k = next((k for k in (f"kit_A_ft_{p}_n100000_t1831_pre_catft_{a}_r3_seed43",
                                  f"kit_A_ft_{p}_n100000_t1831_pre_catft_{a}_seed43") if k in q), None)
            if k and v:
                v[1] = q[k]["well"]
    return r


def pretraining():
    out = {}
    f = os.path.join(HERE, "data", "score_ft_cat_parents.json")
    if os.path.exists(f):
        agg = json.load(open(f))["agg"]
        out["catalogue parents"] = {a: [float(np.median([c["lnmed"] for c in v.values()])), None] for a, v in agg.items()}
    z = J("zng_joint_benchmark.json")["runs"]
    for n, lab in ((1, "$Zg$"), (2, "$Zgg$"), (3, "$Zggg$")):
        out[lab + r", $n\leq3$ parent"] = {a: [z[k]["median_abs_ln"], None] for a in ROWS
                                            for k in [f"joint pre_zng3_{a}_n1000000|{n}"] if k in z}
    return out


def rows_axis(ax, labels=True):
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([ARMS[a] for a in ROWS][::-1])
    ax.tick_params(labelleft=labels)   # shared rows: the names once, in the left column
    ax.set_ylim(-0.6, len(ROWS) + 1.6)   # two empty rows on top hold the panel label
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())


def decades(ax, xs):
    xs = [x for x in xs if x and x > 0]
    ax.set_xlim(10 ** math.floor(math.log10(0.8 * min(xs))), 10 ** math.ceil(math.log10(1.25 * max(xs))))


def y(a):
    return len(ROWS) - 1 - ROWS.index(a)


def main():
    import matplotlib.pyplot as plt
    figs = os.path.join(HERE, "figs")
    summary = {}
    # 1. pretraining
    P = pretraining()
    fig, axs = ps.figure(2, 2, sharey=True)
    for i, (ax, (lab, d)) in enumerate(zip(axs.flat, P.items())):
        for a, (v, _) in d.items():
            if a in ROWS:
                ax.plot([v], [y(a)], "o", color=ps.C.blue)
        rows_axis(ax, i % 2 == 0); decades(ax, [v for v, _ in d.values()]); ax.set_xlabel(XL)
        ps.process_label(ax, lab)
    summary["pretraining"] = P
    ps.save(fig, os.path.join(figs, "effect_pretraining"))
    plt.close(fig)
    # 2. fine-tuned and from scratch; 3. the gain
    f2, a2 = ps.figure(2, 4, sharey=True)
    f3, a3 = ps.figure(2, 4, sharey=True)
    summary["finetune"] = {}
    any_open = False
    for i, (ax, gx, (fa, sa, read, lab)) in enumerate(zip(a2.flat, a3.flat, FT)):
        rf, rs = get(fa, read), get(sa, read)
        xs, gs, row = [], [], {}
        for a in ROWS:
            vf, vs = arm_val(rf, a, copy=not fa.startswith("phase space")), arm_val(rs, a)
            for v, mk, c, off in ((vf, "o", ps.C.blue, 0.15), (vs, "s", ps.C.vermillion, -0.15)):
                if v:
                    any_open |= v[1] is False
                    ax.plot([v[0]], [y(a) + off], mk, color=c, mfc=c if v[1] is not False else "none", ms=4)
                    xs.append(v[0])
            if vf and vs:
                g = vs[0] / vf[0]
                gx.plot([g], [y(a)], "o", color=ps.C.green, ms=4)
                gs.append(g)
            row[a] = {"fine-tuned": vf, "from scratch": vs, "gain": vs[0] / vf[0] if vf and vs else None}
        summary["finetune"][read + " | " + fa] = row
        rows_axis(ax, i % 2 == 0); decades(ax, xs); ax.set_xlabel(XL); ps.process_label(ax, lab)
        rows_axis(gx, i % 2 == 0); decades(gx, gs + [1.0]); gx.axvline(1.0, color=ps.C.grey, lw=0.6, ls=":")
        gx.set_xlabel(r"$\epsilon_{\rm scratch}/\epsilon_{\rm fine\text{-}tuned}$"); ps.process_label(gx, lab)
    a2.flat[0].plot([], [], "o", color=ps.C.blue, ms=4, label="fine-tuned")
    a2.flat[0].plot([], [], "s", color=ps.C.vermillion, ms=4, label="from scratch")
    if any_open:
        a2.flat[0].plot([], [], "o", color="0.3", mfc="none", ms=4, label=r"open: $\Delta(L_{\rm val}-L_{\rm train})>0.55$" "\n" r"or $L_{\rm val}^{\rm end}-\min L_{\rm val}>0.35$")
    lo, hi = a2.flat[0].get_xlim()
    a2.flat[0].set_xlim(lo, hi * 10)   # a decade right of the points: the legend sits there, over the lower rows
    ps.legend(a2.flat[0], "lower right", fontsize=ps.LEGEND_MIN_PT)
    ps.save(f2, os.path.join(figs, "effect_finetune"))
    ps.save(f3, os.path.join(figs, "effect_gain"))
    plt.close(f2); plt.close(f3)
    json.dump(summary, open(os.path.join(HERE, "data", "effect_figs.json"), "w"), indent=1)
    for k, d in summary["pretraining"].items():
        print("PRE", k, " ".join(f"{a} {v[0]:.4g}" for a, v in d.items()))
    for k, d in summary["finetune"].items():
        print("FT", k, " ".join(f"{a} {v['fine-tuned'][0]:.3g}/{v['from scratch'][0]:.3g}={v['gain']:.2f}"
                                for a, v in d.items() if v["gain"]))


if __name__ == "__main__":
    main()
