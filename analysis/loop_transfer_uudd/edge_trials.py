"""The learning-rate searches of the loop-transfer study (plan entry loop_transfer_uudd), for Joaquin's call on the
cells whose best trial sits at the edge of its learning-rate window (top or bottom 10% of the window in ln lr).

    python analysis/loop_transfer_uudd/edge_trials.py     # prints every cell's best position, draws figs/ltr_edge_*,
                                                          # figs/ltr_searchbest

Reads sweeps_local/ltumk_slim_<arm>_<probe>_d<k>/driver_state.json (every trial's HPs and val_loss = val_loss_no_reg
at its best checkpoint) and the window of sweep/sweep_config_<same>.yaml; a widened window's first top is read from
its 'widened x3 from <old>' comment (sweep/extend_sweep.py repair). Trials 0-7 are the 8-trial search, 8-15 the
extension in the widened window.
"""
import json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from transfer_read import PROBES, LAB, KS, FAM, ARMS, NAME   # noqa: E402

EDGE = 0.10
YL = r"$\langle\frac{(y-\mu)^2}{2\sigma^2}+\ln\sigma\rangle_{\rm val}$"   # val_loss_no_reg under HETEROSC (losses.py); the sign BCE is in val_total, not here


def window(name):
    """(low, first high, widened high or None) of the sweep's training.lr."""
    import yaml
    from sweep.lr_law import apply_lr_law     # a fine-tune config's window comes from its lr_law block, as drive.py sets it
    path = os.path.join(ROOT, "sweep", f"sweep_config_{name}.yaml")
    lr = next(s for s in apply_lr_law(yaml.safe_load(open(path)))["search_space"] if s["name"] == "training.lr")
    w = re.search(r"high: [0-9.e-]+\s+# widened x3 from ([0-9.e-]+)", open(path).read())
    return (lr["low"], float(w.group(1)), lr["high"]) if w else (lr["low"], lr["high"], None)


def trials(name):
    st = json.load(open(os.path.join(ROOT, "sweeps_local", name, "driver_state.json")))["trials"]
    out = [(int(t["idx"]), float(t["hp"]["training.lr"]), float(t["val_loss"])) for t in st.values()
           if t.get("status") == "observed" and t.get("val_loss") is not None and np.isfinite(t["val_loss"])]
    return sorted(out)


def pos(lr, lo, hi):
    return np.log(lr / lo) / np.log(hi / lo)


def cells():
    """{(probe, arm, k): dict} of every searched cell: its trials, window, the first-8 best's position."""
    res = {}
    for p in PROBES:
        for a in ARMS:
            for k in KS:
                n = f"{FAM}{a}_{p}_d{k}"
                if not os.path.exists(os.path.join(ROOT, "sweeps_local", n, "driver_state.json")):
                    continue
                tr = trials(n)
                lo, hi, hi2 = window(n)
                first = [t for t in tr if t[0] < 8]
                top = hi2 or hi
                assert all(lo * 0.999 <= t[1] <= (hi if t[0] < 8 else top) * 1.001 for t in tr), n   # window as searched
                b8 = min(first, key=lambda t: t[2])
                ball = min(tr, key=lambda t: t[2])
                u8 = pos(b8[1], lo, hi)
                res[(p, a, k)] = dict(name=n, trials=tr, lo=lo, hi=hi, hi2=hi2, best8=b8, best=ball, u8=u8,
                                      edge=bool(u8 > 1 - EDGE or u8 < EDGE),
                                      u_all=pos(ball[1], lo, hi2 or hi))
    return res


LEG = {"uubar_ddbar_qcdborn_nlo": (0, "upper right"), "gg_ttbar_nlo": (1, "upper left"),
       "uubar_ZZ_nlo": (3, "upper right")}   # (panel, corner) of the legend, where the trials leave room


def draw_edges(C):
    import matplotlib.pyplot as plt
    import plot_style as ps
    groups = {"uubar_ddbar_qcdborn_nlo": [("scr", 5), ("scr", 6), ("scr", 7), ("scr", 8)],
              "gg_ttbar_nlo": [("scrvb", 4), ("ftT", 4), ("ftT", 5), ("ftTL", 4)],
              "uubar_ZZ_nlo": [("scrvb", 6), ("ftT", 6), ("ftTL", 4), ("ftTL", 5)]}
    for p, panels in groups.items():
        fig, axs = ps.figure(2, 2)
        for ax, (a, k) in zip(np.ravel(axs), panels):
            c = C[(p, a, k)]
            lo, hi, hi2 = c["lo"], c["hi"], c["hi2"]
            top = hi2 or hi
            r = np.log(hi / lo)
            ax.axvspan(lo, lo * np.exp(EDGE * r), color=ps.C.grey, alpha=0.25,
                       label=r"outer $10\%$ of $\ln\eta$ window")
            ax.axvspan(hi * np.exp(-EDGE * r), hi, color=ps.C.grey, alpha=0.25)
            ax.axvline(lo, color="k", ls="-", label="window edges")
            ax.axvline(hi, color="k", ls="-")
            if hi2:
                ax.axvline(hi2, color="k", ls="--", label=r"top widened $3\times$")
            f = [t for t in c["trials"] if t[0] < 8]
            x = [t for t in c["trials"] if t[0] >= 8]
            ax.plot([t[1] for t in f], [t[2] for t in f], ls="none", marker="o", color=ps.C.blue,
                    label="trials 1-8")
            if x:
                ax.plot([t[1] for t in x], [t[2] for t in x], ls="none", marker="s", mfc="none",
                        color=ps.C.vermillion, label="trials 9-16")
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(plt.NullFormatter())   # minor labels collide on a < 1 decade axis
            ax.set_xlim(lo / 1.3, top * 1.3)
            ax.set_xlabel(r"learning rate $\eta$")
            ax.set_ylabel(YL)
            ps.process_label(ax, LAB[p])
        # one legend with every entry kind (an extended panel's handles), opaque over the window edges, in the panel
        # corner its trials leave free; that panel drops its process label (every panel shows the same process)
        lp = next((i for i, (a, k) in enumerate(panels) if C[(p, a, k)]["hi2"]), 0)
        h, lab = np.ravel(axs)[lp].get_legend_handles_labels()
        i, loc = LEG[p]
        ax = np.ravel(axs)[i]
        ax._ps_label.remove(); ax._ps_label = None
        ps.legend(ax, loc, handles=h, labels=lab, ncol=2, frameon=True, framealpha=1, edgecolor="none")
        ps.save(fig, os.path.join(HERE, "figs", f"ltr_edge_{p}"))
        plt.close(fig)


def draw_searchbest(C):
    """Each search's best val loss against D_train, the arms on R (same target, so the loss compares); edge cells
    hollow."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    sty = {"scr": dict(color=ps.C.blue, marker="o"), "ftT": dict(color=ps.C.green, marker="^"),
           "ftTL": dict(color=ps.C.vermillion, marker="D")}
    fig, axs = ps.figure(1, 3)
    for ax, p in zip(np.ravel(axs), PROBES):
        for a in ("scr", "ftT", "ftTL"):
            ks = [k for k in KS if (p, a, k) in C]
            d = np.array([10 ** (k / 2) for k in ks])
            v = np.array([C[(p, a, k)]["best8"][2] for k in ks])
            e = np.array([C[(p, a, k)]["edge"] for k in ks])
            ax.plot(d, v, color=sty[a]["color"], label=NAME[a])
            ax.plot(d[~e], v[~e], ls="none", **sty[a])
            ax.plot(d[e], v[e], ls="none", mfc="none", **sty[a])
        ax.set_xscale("log")
        ax.set_xlabel(r"training events $D_{\rm train}$"); ax.set_ylabel(YL)
        ps.process_label(ax, LAB[p])
    ax0 = np.ravel(axs)[1]
    ax0.plot([], [], ls="none", marker="o", mfc="none", color="k", label=r"best $\eta$ in edge $10\%$")
    ps.layout(fig); ps.apply_headroom(fig)
    ps.legend_free(np.ravel(axs)[1])
    ps.save(fig, os.path.join(HERE, "figs", "ltr_searchbest"))
    plt.close(fig)


if __name__ == "__main__":
    C = cells()
    for (p, a, k), c in C.items():
        print(f"{p:26s} {a:6s} d{k}  first-8 best lr {c['best8'][1]:.3g} at {c['u8']:.2f} of the window"
              f"{'  EDGE' if c['edge'] else ''}"
              + (f"; 16-trial best trial {c['best'][0]} at {c['u_all']:.2f} of the widened window, "
                 f"val {c['best'][2]:.3f} vs {c['best8'][2]:.3f}" if c["hi2"] else ""))
    print("edge cells:", sum(c["edge"] for c in C.values()), "of", len(C))
    draw_edges(C)
    draw_searchbest(C)
