"""The learning-rate searches of the loop-transfer study (plan entry loop_transfer_uudd), for Joaquin's call on the
cells whose best trial sits at the edge of its learning-rate window (top or bottom 10% of the window in ln lr).

    python analysis/loop_transfer_uudd/edge_trials.py collect   # CC CPU job (call again to read): data/trial_val_medians.json
    python analysis/loop_transfer_uudd/edge_trials.py           # prints every cell's best position, draws figs/ltr_edge_*,
                                                                # figs/ltr_searchbest

Each trial's measure is median |ln(|V_pred|/|V_true|)| over the validation events, at its best checkpoint, from
tools/eval_delta.py's preds_val.npz in $SCRATCH/zz_delta_trials/<sweep>__<trial> (CPU jobs, REREAD under the passed
design), V_true read from the val pool (a V/B run's raw truth and prediction are V/B: the ratio is the same, and the pool
row is matched as in transfer_read.py). The trial ranking (best trial) stays on val_loss_no_reg (D613/D614).

Reads sweeps_local/ltumk_slim_<arm>_<probe>_d<k>/driver_state.json (every trial's HPs and val_loss = val_loss_no_reg
at its best checkpoint) and the window of sweep/sweep_config_<same>.yaml; a widened window's first top is read from
its 'widened x3 from <old>' comment (sweep/extend_sweep.py repair). Trials 0-7 are the 8-trial search, 8-15 the
extension in the widened window.
"""
import json, os, re, sys
import matplotlib.ticker as mticker
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from transfer_read import PROBES, LAB, KS, FAM, ARMS, NAME   # noqa: E402

EDGE = 0.10
YL = r"$\mathrm{med}_{\rm val}\,|\ln(|V_{\rm pred}|/|V_{\rm true}|)|$"
MED = os.path.join(HERE, "data", "trial_val_medians.json")

REMOTE = r'''
import glob, json, os
import numpy as np
out = {}


def same(tr, x):   # transfer_read.py's rule: equal to float32 round trip off the sign head's abslog floor
    ok = np.isclose(tr, x, rtol=1e-5, atol=0)
    floored = (np.abs(tr) > np.abs(x)) & (np.sign(tr) == np.sign(x))
    return bool(np.all(ok | floored)) and ok.mean() > 0.95


for d in sorted(glob.glob(os.path.join(os.environ["SCRATCH"], "zz_delta_trials", "ltumk_slim_*__trial_*"))):
    f = os.path.join(d, "preds_val.npz")
    tag = os.path.basename(d)
    if not os.path.exists(f):
        out[tag] = None
        continue
    probe = tag.split("__")[0].split("_", 3)[3].rsplit("_d", 1)[0]
    z = np.load(f)
    tr, pr, row = z["raw_truth"].ravel().astype(np.float64), z["raw_pred"].ravel().astype(np.float64), z["pool_row"]
    rec = None
    for p in sorted(glob.glob(os.path.join(os.environ["DATA_DIR"], probe + "_[0-9]*GeV_val_amplitudes.npy"))):
        a = np.load(p, mmap_mode="r")
        bp = p[:-4] + ".born.npy"
        if a.shape[0] <= row.max() or not os.path.exists(bp):
            continue
        v, b = np.asarray(a[row, -1], np.float64), np.load(bp)[row].astype(np.float64)
        if same(tr, v):
            vp = pr
        elif same(tr, v / b):
            vp = pr * b
        else:
            continue
        lnr = np.abs(np.log(np.abs(vp) / np.abs(v)))
        rec = {"pool": os.path.basename(p), "n": int(v.size), "med_abs_ln": float(np.median(lnr)),
               "med_dvb": float(np.median(np.abs(vp - v) / b))}
        break
    out[tag] = rec if rec else {"pool": None}
print("TRMED " + json.dumps(out))
'''


def collect():
    from analysis.common.readers import site_python
    got = site_python(REMOTE, [], "TRMED", timeout=3000)
    bad = [t for t, r in got.items() if not r or r.get("pool") is None]
    print(f"{len(got) - len(bad)} of {len(got)} trials read; without preds_val or pool match: {bad[:20]}")
    json.dump(got, open(MED, "w"), indent=0, sort_keys=True)


def window(name):
    """(first low, first high, widened high or None, widened low or None) of the sweep's training.lr; a widened bound
    carries its first value as '# widened ... from <x>' (sweep/widen_lr.py, the x3 edge repair)."""
    import yaml
    from sweep.lr_law import apply_lr_law     # a fine-tune config's window comes from its lr_law block, as drive.py sets it
    path = os.path.join(ROOT, "sweep", f"sweep_config_{name}.yaml")
    lr = next(s for s in apply_lr_law(yaml.safe_load(open(path)))["search_space"] if s["name"] == "training.lr")
    text = open(path).read()
    wl = re.search(r"low: [0-9.e-]+\s+# widened (?:x\d+ )?from ([0-9.e-]+)", text)
    wh = re.search(r"high: [0-9.e-]+\s+# widened (?:x\d+ )?from ([0-9.e-]+)", text)
    return (float(wl.group(1)) if wl else lr["low"], float(wh.group(1)) if wh else lr["high"],
            lr["high"] if wh else None, lr["low"] if wl else None)


def trials(name, med):
    """[(idx, lr, val_loss, median |ln| on val or nan)] of the search's observed trials."""
    st = json.load(open(os.path.join(ROOT, "sweeps_local", name, "driver_state.json")))["trials"]
    run = {}
    for f in os.listdir(os.path.join(ROOT, "sweeps_local", name, "results")):
        r = json.load(open(os.path.join(ROOT, "sweeps_local", name, "results", f)))
        run[int(r["hp_idx"])] = f"{name}__" + os.path.basename(r["run_dir"].rstrip("/"))
    out = []
    for t in st.values():
        if t.get("status") == "observed" and t.get("val_loss") is not None and np.isfinite(t["val_loss"]):
            m = (med.get(run.get(int(t["hp_idx"]))) or {}).get("med_abs_ln", np.nan)
            out.append((int(t["idx"]), float(t["hp"]["training.lr"]), float(t["val_loss"]), m))
    return sorted(out)


def pos(lr, lo, hi):
    return np.log(lr / lo) / np.log(hi / lo)


def cells():
    """{(probe, arm, k): dict} of every searched cell: its trials, window, the first-8 best's position."""
    med = json.load(open(MED)) if os.path.exists(MED) else {}
    res = {}
    for p in PROBES:
        for a in ARMS:
            for k in KS:
                n = f"{FAM}{a}_{p}_d{k}"
                if not os.path.exists(os.path.join(ROOT, "sweeps_local", n, "driver_state.json")):
                    continue
                tr = trials(n, med)
                lo, hi, hi2, lo2 = window(n)
                first = [t for t in tr if t[0] < 8]
                top, bot = hi2 or hi, lo2 or lo
                assert all((lo if t[0] < 8 else bot) * 0.999 <= t[1] <= (hi if t[0] < 8 else top) * 1.001 for t in tr), n
                b8 = min(first, key=lambda t: t[2])
                ball = min(tr, key=lambda t: t[2])
                u8 = pos(b8[1], lo, hi)
                res[(p, a, k)] = dict(name=n, trials=tr, lo=lo, hi=hi, hi2=hi2, best8=b8, best=ball, u8=u8,
                                      edge=bool(u8 > 1 - EDGE or u8 < EDGE),
                                      u_all=pos(ball[1], lo, hi2 or hi))
    return res


LEG = {"uubar_ddbar_qcdborn_nlo": (0, "lower right"), "gg_ttbar_nlo": (1, "lower left"),
       "uubar_ZZ_nlo": (1, "lower right")}   # (panel, corner) of the legend, where the trials leave room
CELL = {"scr": "from scratch", "scrvb": "from scratch on $V/B$", "ftT": "fine-tuned from tree",
        "ftTL": "fine-tuned from tree + loop"}
DTR = {4: "10^{2}", 5: "10^{2.5}", 6: "10^{3}", 7: "10^{3.5}", 8: "10^{4}"}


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
            # full-height marks as collections in axes-fraction y: ps.make_room tests trial markers against the legend
            # and label, never these (an axvspan patch or axvline always "collides" and blocks the room-making)
            xt = ax.get_xaxis_transform()
            ax.fill_betweenx([0, 1], lo, lo * np.exp(EDGE * r), transform=xt, color=ps.C.grey, alpha=0.25,
                             label=r"outer $10\%$ of $\ln\eta$ window")
            ax.fill_betweenx([0, 1], hi * np.exp(-EDGE * r), hi, transform=xt, color=ps.C.grey, alpha=0.25)
            ax.vlines([lo, hi], 0, 1, transform=xt, color="k", linestyles="-", label="window edges")
            if hi2:
                ax.vlines(hi2, 0, 1, transform=xt, color="k", linestyles="--", label=r"top widened $3\times$")
            f = [t for t in c["trials"] if t[0] < 8]
            x = [t for t in c["trials"] if t[0] >= 8]
            ax.plot([t[1] for t in f], [t[3] for t in f], ls="none", marker="o", color=ps.C.blue,
                    label="trials 1-8")
            if x:
                ax.plot([t[1] for t in x], [t[3] for t in x], ls="none", marker="s", mfc="none",
                        color=ps.C.vermillion, label="trials 9-16")
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(mticker.LogLocator(subs=(1, 3)))   # a window under a decade gets >= 2 ticks
            ax.xaxis.set_major_formatter(mticker.LogFormatterSciNotation(labelOnlyBase=False))
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
            ax.set_xlim(lo / 1.3, top * 1.3)
            ax.set_yscale("log")
            ax.set_xlabel(r"learning rate $\eta$")
            ax.set_ylabel(YL)
            # the cell: process, arm, D_train; opaque so the window lines behind it do not cross the text
            lbl = ps.process_label(ax, f"{LAB[p]}\n{CELL[a]}\n$D_{{\\rm train}}={DTR[k]}$",
                                   bbox=dict(facecolor="white", edgecolor="none", pad=4))
            # make_room tests marker centres against the label: give it the white box (text + 4 pt, a marker's
            # radius) so no marker is half under the box
            ax._ps_label = lbl.get_bbox_patch() or lbl
        # one legend with every entry kind (an extended panel's handles), opaque over the window edges, in the panel
        # corner its trials leave free; that panel drops its process label (every panel shows the same process)
        lp = next((i for i, (a, k) in enumerate(panels) if C[(p, a, k)]["hi2"]), 0)
        h, lab = np.ravel(axs)[lp].get_legend_handles_labels()
        i, loc = LEG[p]
        ax = np.ravel(axs)[i]
        ps.legend(ax, loc, handles=h, labels=lab)
        ps.make_room(ax, max_iter=30, max_growth=4.0)   # room for the legend and the cell label by the y range, not the font
        ps.save(fig, os.path.join(HERE, "figs", f"ltr_edge_{p}"))
        plt.close(fig)


def draw_searchbest(C):
    """Each search's best trial (lowest val_loss_no_reg of its first 8) read in median |ln| on val, against D_train,
    all four networks; edge cells hollow."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    sty = {"scr": dict(color=ps.C.blue, marker="o"), "scrvb": dict(color=ps.C.orange, marker="s"),
           "ftT": dict(color=ps.C.green, marker="^"), "ftTL": dict(color=ps.C.vermillion, marker="D")}
    fig, axs = ps.figure(1, 3)
    for ax, p in zip(np.ravel(axs), PROBES):
        for a in ARMS:
            ks = [k for k in KS if (p, a, k) in C]
            d = np.array([10 ** (k / 2) for k in ks])
            v = np.array([C[(p, a, k)]["best8"][3] for k in ks])
            e = np.array([C[(p, a, k)]["edge"] for k in ks])
            ax.plot(d, v, color=sty[a]["color"], label=NAME[a])
            ax.plot(d[~e], v[~e], ls="none", **sty[a])
            ax.plot(d[e], v[e], ls="none", mfc="none", **sty[a])
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"training events $D_{\rm train}$"); ax.set_ylabel(YL)
        ps.process_label(ax, LAB[p])
    ax0 = np.ravel(axs)[1]
    ax0.plot([], [], ls="none", marker="o", mfc="none", color="k", label=r"best $\eta$ in edge $10\%$")
    ps.layout(fig); ps.apply_headroom(fig)
    ps.legend_free(np.ravel(axs)[1])
    ps.save(fig, os.path.join(HERE, "figs", "ltr_searchbest"))
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1:] == ["collect"]:
        collect(); sys.exit()
    C = cells()
    for (p, a, k), c in C.items():
        print(f"{p:26s} {a:6s} d{k}  first-8 best lr {c['best8'][1]:.3g} at {c['u8']:.2f} of the window"
              f"{'  EDGE' if c['edge'] else ''}"
              + (f"; 16-trial best trial {c['best'][0]} at {c['u_all']:.2f} of the widened window, "
                 f"val {c['best'][2]:.3f} vs {c['best8'][2]:.3f}" if c["hi2"] else ""))
    print("edge cells:", sum(c["edge"] for c in C.values()), "of", len(C))
    # draw_edges(C): no edge figures (Joaquin 2026-12-02: every cell read at its first 8 trials)
    draw_searchbest(C)
