"""The figures of the early-December talk (talks/progress_dec2026/main.tex), one plot per slide, drawn for projection
from the producers' saved data (nothing recomputed from runs):
    analysis/ft_edge/data/readout.json, step2_read.json
    analysis/extrap_explain/data/copy_reads.npz
    analysis/catalog_case/data/dan_on_v4.json
    analysis/qn_embedding/out/encoding_audit.json, pidqn_lnmed.json
    analysis/llm_compare/data/split/<tag>_heldout.json and Suprio's per-process metrics (suprio.llm)
One panel each at the standard plot box (text at least 1/30 of the slide height); every curve named by what it is.
The transfer slides take the transfer_relmeasure owner's redrawn scaling figures (Joaquin 2026-11-30).
    python talks/progress_dec2026/talk_figs.py      -> talks/progress_dec2026/figs/<name>_talk.{png,pdf}
"""
import json, os, sys

import numpy as np
from matplotlib.ticker import NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
A = os.path.join(ROOT, "analysis")
sys.path[:0] = [ROOT, os.path.join(A, "extrap_explain"), os.path.join(A, "llm_compare")]
import plot_style as ps  # noqa: E402

FIGS = os.path.join(HERE, "figs")
YLAB = r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$"
SCR, FT = ps.C.blue, ps.C.vermillion
load = lambda *p: json.load(open(os.path.join(A, *p)))


def save(fig, name):
    ps.save(fig, os.path.join(FIGS, name + "_talk"))


def legend(fig, ax, loc):
    """ps.legend in the final plot box: layout first, so the legend's font is fitted to the box it is checked in."""
    ps.layout(fig)
    ps.legend(ax, loc)


def rows(ax, labels, extra):
    """Categories down the y axis, first on top, `extra` rows of room under them for the legend."""
    ax.set_yticks(range(len(labels)), labels); ax.set_ylim(len(labels) - 0.4 + extra, -0.6)


# ---- fine-tuning against scratch (analysis/ft_edge/readout.py, step2_read.py) -----------------------------------
# the parents (scripts/job_datasaving_parent.sh): catalog_v4's pretraining with the target's class held out
PARENT = {"ee_uu": "fine-tuned from catalogue\n" r"without $e^+e^-\to u\bar u$",
          "bbx_zz": "fine-tuned from catalogue\n" r"without $f\bar f\to ZZ$"}
PROC = {"ee_uu": r"$e^+e^-\to u\bar u$", "bbx_zz": r"$b\bar b\to ZZ$"}


def ft_dsave(tg):
    cells = load("ft_edge", "data", "readout.json")["dsave"]["cells"]
    fig, ax = ps.figure()
    for arm, col, mk, name in (("scr", SCR, "o", "from scratch"), ("ft", FT, "s", PARENT[tg])):
        pts = sorted((float(k.split("|")[2]), v["all"]["med_r"]) for k, v in cells.items()
                     if k.startswith(f"dsave|{tg}|") and k.split("|")[3] == arm)
        ax.plot(*zip(*pts), mk + "-", color=col, label=name)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$D_{\rm train}$"); ax.set_ylabel(YLAB)
    ps.process_label(ax, PROC[tg])
    legend(fig, ax, "lower left")
    save(fig, f"ft_dsave_{tg}")


def ft_at_scratch():
    """b bbar -> ZZ at D_train = 3162, per seed: scratch at its search best against the fine-tune run at scratch's
    hyperparameters (the fine-tune at its own search best: 5 of 6 runs blew up, said aloud)."""
    pr = load("ft_edge", "data", "step2_read.json")["bbx_zz"]["arms"]["per_run"]
    fig, ax = ps.figure()
    arms = (("S", SCR, "o", "from scratch"),
            ("FatS", FT, "s", "fine-tuned from catalogue\n" r"without $f\bar f\to ZZ$," "\nsame learning rate\nand schedule"))
    for i, (arm, col, mk, _) in enumerate(arms):   # three trainings per arm, differing only in random initialisation
        ys = [r["all"] for k, r in pr.items() if k.split("|")[3].split("_")[0] == arm]
        ax.plot(ys, [i] * len(ys), mk, color=col, ms=8, mfc="none", mew=1.5)
    rows(ax, [a[3] for a in arms], 1.0)
    ax.plot([], [], "o", color=ps.C.grey, mfc="none", label="one seed")
    ax.set_xscale("log"); ax.set_xlabel(YLAB)
    if held_both:
        ax.set_xlim(dan_v4.__dict__["xlim"])   # identical axes to the full figure
    else:
        dan_v4.__dict__["xlim"] = ax.get_xlim(); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([3e-5, 1e-4], [r"$3\times10^{-5}$", r"$10^{-4}$"])
    ps.process_label(ax, PROC["bbx_zz"])
    legend(fig, ax, "lower right")
    save(fig, "ft_at_scratch")


# ---- copy test (analysis/extrap_explain/copy_test.py): one held-out process's distribution ----------------------
def copy_kin_tth(b="h"):
    """gg -> t tbar X held out, u ubar -> t tbar X trained (Daniel's split), X = H or Z."""
    import mg5_pipeline_final as mg
    from copy_test import kin
    m, h, n = "DlessIn", f"dc_gg_ttx{b}", f"dc_uux_ttx{b}"
    X = {"h": "H", "z": "Z"}[b]
    z = np.load(os.path.join(A, "extrap_explain", "data", "copy_reads.npz"))
    g = lambda kind, p, k: z[f"{m}|{kind}|{p}|{k}"]
    x, _ = kin(g("own", h, "mom"), mg.PROCESSES[h]["pdg_ids"])
    e = np.geomspace(max(x.min(), 1e-1), x.max() * 1.0001, 25)
    d = g("own", h, "q") - g("own", h, "t")                 # logF cancels
    w = np.exp(d); w *= len(w) / w.sum()                      # the events reweighted by pred/true, normalised
    fN, fH = g(f"at_{h}", n, "logF"), g("own", h, "logF")
    dn = (g(f"at_{h}", n, "t") - (fN if fN.size else 0)) - (g("own", h, "t") - (fH if fH.size else 0))
    wn = np.exp(dn - dn.max()); wn *= len(wn) / wn.sum()      # ... and by the closest trained process's truth
    fig, ax = ps.figure()
    rr = ps.true_pred_hist(ax, [{"label": "network, with diagrams", "edges": e,
                                 "pred": np.histogram(x, e, weights=w)[0], "truth": np.histogram(x, e)[0],
                                 "style": {"color": FT}}], xlabel=r"$\sqrt{\hat s}-\sum m_f$ [GeV]",
                            ratio_label=r"$N_{\rm net}/N_{\rm true}$")
    ax.set_ylabel(r"$N_{\rm bin}\langle|\mathcal{M}|^2/|\mathcal{M}|^2_{\rm true}\rangle_{\rm bin}$")   # names as copy_test.py (Joaquin 2026-12-02)
    for p in ax.patches:
        if p.get_label() == "truth": p.set_label(r"$gg\to t\bar t%s$ truth, not trained" % X)
    if rr.get_ylim()[1] > 3:   # 0 and 1 crowd on a tall ratio range
        rr.set_yticks([1, int(np.floor(rr.get_ylim()[1]))]); rr.set_yticklabels(["1", str(int(np.floor(rr.get_ylim()[1])))])   # 1 and the top, as copy_test.py
    hn = np.histogram(x, e, weights=wn)[0]
    ax.stairs(hn, e, color=ps.C.grey, ls="--", label=r"$u\bar u\to t\bar t%s$ truth, trained" % X)
    ax.set_ylim(bottom=hn[hn > 0].min() / 2)   # every filled bin of the second truth on the frame
    ax.set_xscale("log"); rr.set_xscale("log")
    ax.set_ylim(top=ax.get_ylim()[1] * 10 ** 4)   # decades above the histograms for the legend
    ps.layout(fig); ps.legend(ax, "upper left", fontsize=9)
    save(fig, "copy_kin_tth" if b == "h" else "copy_kin_tt" + b)


def copy_kin_tth_lnM(b="h"):
    """The same held-out events as copy_kin_tth, a plain histogram of ln|M|^2: true, the network's, and u ubar -> t tbar X's at the same momenta."""
    m, h, n = "DlessIn", f"dc_gg_ttx{b}", f"dc_uux_ttx{b}"
    X = {"h": "H", "z": "Z"}[b]
    z = np.load(os.path.join(A, "extrap_explain", "data", "copy_reads.npz"))
    g = lambda kind, p, k: z[f"{m}|{kind}|{p}|{k}"]
    off = lambda kind, p: (lambda f: f if f.size else 0)(g(kind, p, "logF"))   # ln|M|^2 = stored value - logF
    t = g("own", h, "t") - off("own", h)
    q = g("own", h, "q") - off("own", h)
    u = g(f"at_{h}", n, "t") - off(f"at_{h}", n)
    e = np.linspace(min(t.min(), q.min(), u.min()), max(t.max(), q.max(), u.max()) * 1.0001 if t.max() > 0 else max(t.max(), q.max(), u.max()) + 1e-6, 26)
    fig, ax = ps.figure()
    rr = ps.true_pred_hist(ax, [{"label": r"network trained without $gg\to t\bar t%s$" % X, "edges": e, "pred": np.histogram(q, e)[0],
                                 "truth": np.histogram(t, e)[0], "style": {"color": FT}}], xlabel=r"$\ln|\mathcal{M}|^2$",
                            ratio_label=r"$N_{\rm net}/N_{\rm true}$")
    ax.set_ylabel("events")
    for p in ax.patches:
        if p.get_label() == "truth": p.set_label(r"$gg\to t\bar t%s$, true" % X)
    ax.stairs(np.histogram(u, e)[0], e, color=ps.C.grey, ls="--", label=r"$u\bar u\to t\bar t%s$'s $|\mathcal{M}|^2$" % X)
    ps.process_label(ax, r"$gg\to t\bar t%s$" % X)
    ax.set_ylim(top=ax.get_ylim()[1] * 10 ** 4)
    ps.layout(fig); ps.legend(ax, "upper left", fontsize=9)
    save(fig, "copy_kin_tth_lnM" if b == "h" else "copy_kin_tt" + b + "_lnM")


def copy_ratio_tth(b="h"):
    """Per-event ln(|M|^2_net/|M|^2_X) on the copy_kin events: X = the true gg -> t tbar X, and u ubar -> t tbar X's exact |M|^2. The network's value is as stored, not rescaled."""
    m, h, n = "DlessIn", f"dc_gg_ttx{b}", f"dc_uux_ttx{b}"
    X = {"h": "H", "z": "Z"}[b]
    z = np.load(os.path.join(A, "extrap_explain", "data", "copy_reads.npz"))
    g = lambda kind, p, k: z[f"{m}|{kind}|{p}|{k}"]
    off = lambda kind, p: (lambda f: f if f.size else 0)(g(kind, p, "logF"))
    q = g("own", h, "q") - off("own", h)
    r = {"true": q - (g("own", h, "t") - off("own", h)), "uu": q - (g(f"at_{h}", n, "t") - off(f"at_{h}", n))}
    allr = np.concatenate(list(r.values()))
    e = np.linspace(allr.min(), allr.max() + 1e-9, 41)
    fig, ax = ps.figure()
    for k, lab, c, ls in [("true", r"$X=gg\to t\bar t%s$, true" % X, FT, "-"), ("uu", r"$X=u\bar u\to t\bar t%s$" % X, ps.C.grey, "--")]:
        ax.stairs(np.histogram(r[k], e)[0], e, color=c, ls=ls, label=lab)
    ax.set_xlabel(r"$\ln(|\mathcal{M}|^2_{\rm net}/|\mathcal{M}|^2_X)$"); ax.set_ylabel("events")
    ps.process_label(ax, r"$gg\to t\bar t%s$" % X)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.4)
    ps.layout(fig); ps.legend(ax, "upper left", fontsize=9)
    save(fig, "copy_ratio_tt" + b)
    for k, v in r.items():
        print(X, k, "median|d| %.4f" % np.median(abs(v)), "median|d-med| %.4f" % np.median(abs(v - np.median(v))), "n", len(v))


def copy_ratio_ttz():
    copy_ratio_tth("z")


# ---- the one-loop d dbar and b bbar pools (analysis/transfer/ladder_data_check.py) --------------------------------
def ladder_c0():
    """c0 per event (every role, as stored on 2026-11-28, the shift delta not included) against sqrt(s_hat), and the
    massless-limit prediction for the b pair, c0_d + C_F(L^2 + L + 4 + pi^2/6), L = ln(s/m_b^2), m_b = 4.7 GeV."""
    sys.path.insert(0, os.path.join(A, "transfer"))
    import ladder_data_check as L
    P = L.pools()
    cat = lambda n, k: np.concatenate([pp[n][2][k] for pp in P.values()])
    sq = lambda n: np.concatenate([pp[n][0][0] for pp in P.values()])
    fig, ax = ps.figure()
    ax.scatter(sq("ee_dd_nlo"), cat("ee_dd_nlo", "c0"), s=2, color=ps.C.blue, rasterized=True, label=r"$e^+e^-\to d\bar d$")
    ax.scatter(sq("ee_bb_nlo"), cat("ee_bb_nlo", "c0"), s=2, color=ps.C.vermillion, rasterized=True,
               label=r"$e^+e^-\to b\bar b$, $m_b=4.7$ GeV")
    g = np.geomspace(25, 1000, 200)
    ax.plot(g, L.CF * (np.pi ** 2 - 8) + L.mitov_moch(g), color="k", ls="--", label=r"$b\bar b$ from $d\bar d$ plus" "\nthe $b$-mass logarithms")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$\sqrt{\hat s}$ [GeV]"); ax.set_ylabel(r"$c_0=V_{\rm fin}/(|\mathcal{M}_0|^2\alpha_s/2\pi)$")
    ps.layout(fig); ps.legend(ax, "upper left", title=r"$e^+e^-\to q\bar q$, one loop")
    ax.set_ylim(top=ax.get_ylim()[1] * 30)   # decades above the curves for the legend
    save(fig, "ladder_c0")


# ---- Daniel's catalogue against ours (analysis/catalog_case/dan_on_v4.py) -------------------------------------------
# rows: (axis, final-state multiplicity, pool-name suffix (str) or None for all, label); held out = not in catalog_v4's training classes
# (recipes/select_catalog_v4.py); H6/H7 take training classes at new alpha_s, energy or cut; MadEvent = default-sampled pools
# one row per set and sampling: (flat) our sampler, flat in ln sqrt(s_hat) (H axes); (dsigma) MadGraph's unweighted events
# (pp13v4_/ee4_/hd_ pools); HD4 split by its pools' suffix: __E20, __c30, __as130, none (the 2->5 classes).
# Unseen processes first, then trained processes pushed out of their range, then the catalogue's own test sets.
DAN_ROWS = [("H1", 2, r"new particles, $2\to2$ (flat)"), ("H1", 3, r"new particles, $2\to3$ (flat)"),
            ("H1", 4, r"new particles, $2\to4$ (flat)"), ("H2", None, r"more legs, $2\to4$ (flat)"),
            ("H2p5", None, r"$2\to5$ (flat)"), ("HD4", "", r"$2\to5$ ($d\sigma$)"),
            ("H3", None, "top at other masses (flat)"),
            ("H5", None, "one loop (flat)"), ("HD5", None, r"one loop ($d\sigma$)"),
            ("H7E", None, r"$\sqrt{\hat s}$ 6-20 TeV (flat)"), ("HD4", "E20", r"$\sqrt{\hat s}$ 6-20 TeV ($d\sigma$)"),
            ("H7c", None, r"$p_T>30$ GeV (flat)"), ("HD4", "c30", r"$p_T>30$ GeV ($d\sigma$)"),
            ("H6", None, r"$\alpha_s=0.13$ (flat)"), ("HD4", "as130", r"$\alpha_s=0.13$ ($d\sigma$)"),
            ("PP4", None, r"$pp$ 13 TeV ($d\sigma$)"), ("EE4", None, r"$e^+e^-$ ($d\sigma$)")]
# the draft's names (~/drafts/fm_amplitudes_2026-11/paper.tex: Sec. 5.1 "The pretraining processes", Ref. [20] = arXiv:2606.23791)
DAN_LEG, V4_LEG = "pretrained on the catalogue of Ref. [20]", "pretrained on the catalogue of Sec. 5.1"


def dan_held(n):
    """True when Daniel's training (recipes/catalog_daniel_train.yaml, what trial_1860 trained on) holds probe n as the
    same process: a training process with the same external particles (beams and finals as multisets). One-loop (_nlo), alpha_s 0.13 (__as130) and top-mass (H3) probes are
    other processes than his tree, default-alpha_s, MT-default ones: never held (step 6 design's 'held')."""
    import yaml
    import mg5_pipeline_final as mg
    g = dan_held.__dict__
    if "keys" not in g:
        def key(ids):
            return tuple(sorted(ids[:2])), tuple(sorted(ids[2:]))
        dk = {key([int(x) for x in mg.PROCESSES[p["name"]]["pdg_ids"]])
              for p in yaml.safe_load(open(os.path.join(ROOT, "recipes", "catalog_daniel_train.yaml")))["processes"]}
        # only the same process: a probe his training holds as a relabel or an |M|^2-equal twin is his 'interpolation'
        # kind and is kept (Joaquin 2026-12-02: 'keep the ones that are "interpolation" in daniel's')
        g["keys"], g["key"] = dk, key
    if n.endswith("_nlo") or n.endswith("__as130") or n in g.setdefault("h3", set(load("catalog_case", "data", "dan_on_v4.json")["axes"]["H3"]["probes"])):
        return False
    p = mg.PROCESSES.get(n) or mg.PROCESSES[n.split("__")[0]]
    return g["key"]([int(x) for x in p["pdg_ids"]]) in g["keys"]


def dan_rows(held_both=False):
    """(label, n probes, Daniel's values, ours) per row: each probe's median |log(pred/true)|; held_both: only the
    probes Daniel's training does not hold either (dan_held)."""
    import mg5_pipeline_final as mg
    ax_ = load("catalog_case", "data", "dan_on_v4.json")["axes"]
    out = []
    for k, m, lab in DAN_ROWS:
        pr = [v for n, v in ax_[k]["probes"].items()
              if (m is None or ((n.split("__")[1] if "__" in n else "") == m if isinstance(m, str)
                                else len(mg.PROCESSES.get(n, mg.PROCESSES.get(n.split("__")[0]))["pdg_ids"]) - 2 == m))
              and not (held_both and dan_held(n))]
        out.append((lab, len(pr), [v["dan"]["med_abs_log"] for v in pr], [v["v4"]["med_abs_log"] for v in pr]))
    return out


def boot95(x, n=10000):
    """95% bootstrap interval of the median of x, resampling x (Joaquin 2026-12-02: error bars on dan_v4)"""
    x = np.asarray(x, float)
    b = np.median(x[np.random.default_rng(0).integers(0, len(x), (n, len(x)))], axis=1)
    return np.quantile(b, [0.025, 0.975])


def dan_v4(held_both=False):
    """Top panel: processes our catalogue did not train; middle: trained processes pushed out of range; bottom: the test sets.
    held_both: the same figure on the probes held out from both catalogues (Joaquin 2026-12-02), on the full figure's x range."""
    rs = dan_rows(held_both)
    fig, axs = ps.figure(nrows=3, sharex=True)   # three boxes: 17 rows in two collide (a root over the row above)
    for ax, part, extra in ((axs[0], rs[:9], 0.0), (axs[1], rs[9:15], 0.0), (axs[2], rs[15:], 1.6)):
        part = [r for r in part if r[1]]   # a row with no probe is never drawn (Joaquin 2026-12-02)
        for i, (_, _, d, v) in enumerate(part):
            for x, mk, col in [] if not len(d) else ((d, "o", ps.C.blue), (v, "s", ps.C.orange)):
                m = np.median(x)
                ax.errorbar([m], [i], xerr=np.abs(boot95(x) - m)[:, None], fmt=mk, color=col, capsize=2.5)
        rows(ax, [lab for lab, *_ in part], extra)
    ax.set_xscale("log"); ax.set_xlabel(YLAB)
    if held_both:
        ax.set_xlim(dan_v4.__dict__["xlim"])   # identical axes to the full figure
    else:
        dan_v4.__dict__["xlim"] = ax.get_xlim()
    ax.plot([], [], "o", color=ps.C.blue, label=DAN_LEG)
    ax.plot([], [], "s", color=ps.C.orange, label=V4_LEG)
    legend(fig, ax, "lower right")
    save(fig, "dan_v4_heldboth" if held_both else "dan_v4")
    print([(lab, n, *(np.round(np.r_[np.median(x), boot95(x)], 3).tolist() if len(x) else [] for x in (d, v)))
           for lab, n, d, v in rs])


def dan_v4_heldboth():
    dan_v4()   # sets the x range the held-out-by-both version keeps
    dan_v4(held_both=True)


# ---- quantum-number inputs (analysis/qn_embedding/encoding_audit.py, pidqn_lnmed.py) -----------------------------
def qn_audit():
    ent = load("qn_embedding", "out", "encoding_audit.json")["catalog_v4"]["entries"]
    names = {"Q": "charge", "T3": r"weak isospin $T_3$", "B": "baryon number", "L": "lepton number", "spin": "spin",
             "colour rep.": "colour", "mass": "mass", "generation": "generation"}
    fig, ax = ps.figure()
    ax.barh(range(len(names)), [ent[k]["unexplained"] for k in names], color=ps.C.blue)
    rows(ax, list(names.values()), 0)
    ax.set_xlabel(r"$1-R^2$")
    save(fig, "qn_audit")


def pid_qn():
    s = load("qn_embedding", "out", "pidqn_lnmed.json")["summary"]["lnmed"]
    sets = [("PP4", r"$pp$ test"), ("EE4", r"$e^+e^-$ test"), ("held", "processes not trained"), ("HD", "not trained, MadEvent events"),
            ("H3", "top at other masses")]
    fig, ax = ps.figure()
    for i, (k, _) in enumerate(sets):
        ax.plot([s[k]["pid"]], [i], "o", color=ps.C.blue)
        ax.plot([s[k]["qn"]], [i], "s", color=ps.C.vermillion)
    rows(ax, [lab for _, lab in sets], 1.6)
    ax.set_xlim(left=0); ax.set_xlabel(YLAB)
    ax.plot([], [], "o", color=ps.C.blue, label="pretrained on our catalogue,\nparticle-ID inputs")
    ax.plot([], [], "s", color=ps.C.vermillion, label="pretrained on our catalogue,\nquantum-number inputs")
    legend(fig, ax, "lower right")
    save(fig, "pid_qn")


# ---- Suprio's LLM per family (analysis/llm_compare/heldout_per_process.py) ----------------------------------------
# the interpolation families by initial state and final state (X: the family's final states, his row titles)
ROWS = {r"$s\bar s$ annihilation": r"$s\bar s\to X$", r"$b\bar b\to\mu,\ \nu_\mu$": r"$b\bar b\to\mu$'s, $\nu_\mu$'s",
        r"$gs$": r"$gs\to X$", r"$b\bar s$, $sb$": r"$b\bar s$, $sb\to X$", r"$c\bar u$": r"$c\bar u\to X$",
        r"$ds$, $\bar s\bar s$": r"$ds$, $\bar s\bar s\to X$", r"$cb$, $\bar c\bar b$": r"$cb$, $\bar c\bar b\to X$"}


def suprio_families(sp):
    import suprio
    from heldout_per_process import GROUPS
    meta = {"dc_" + p["folder"]: p for p in load("catalog_daniel", "classes_default.json")["processes"]}
    procs_of = {g: [n for n in suprio.split()[sp] if meta[n]["test_group"] == g] for g, _ in GROUPS[sp]}
    llm = {n: float(np.median(np.abs(v))) for n, v in suprio.llm("medabs").items()}   # median over his 3 seeds
    ours = {t: {n: q["median_abs_delta"] for n, q in load("llm_compare", "data", "split", f"{t}_heldout.json")["processes"].items()}
            for t in ("c_best", "c_level_retrain")}
    arms = [("Suprio's LLM, particle IDs", llm, "k", "*"),
            ("our Lorentz-equivariant network", ours["c_best"], ps.C.blue, "o"),
            ("our network, plus each process's\nmean " r"$\log|\mathcal{M}|^2$ from its diagrams", ours["c_level_retrain"], ps.C.vermillion, "D")]
    fig, ax = ps.figure()
    for i, (g, _) in enumerate(GROUPS[sp]):
        for _, d, col, mk in arms:
            ax.plot([np.median([d[n] for n in procs_of[g]])], [i], mk, color=col, zorder=4 if col == "k" else 3)
    rows(ax, [ROWS.get(short, short) for _, short in GROUPS[sp]], 3.0)
    ax.set_xscale("log"); ax.set_xlabel(YLAB)
    if held_both:
        ax.set_xlim(dan_v4.__dict__["xlim"])   # identical axes to the full figure
    else:
        dan_v4.__dict__["xlim"] = ax.get_xlim()
    for lab, _, col, mk in arms:
        ax.plot([], [], mk, color=col, label=lab)
    legend(fig, ax, "lower right")
    save(fig, f"suprio_{sp}")

# ---- preprocessing test (analysis/preproc_settle/read.py -> data/read.json, effect_figs.py -> data/effect_figs.json) -
PRE_ARMS = [("A0", "no preprocessing", ps.C.blue, "o"), ("A1", "eikonal and couplings removed", ps.C.orange, "s"),
            ("A3", "Maitre", ps.C.sky, "^"), ("A2", r"$R$ as in eq. 3", ps.C.green, "D")]   # verdict_figs.ARMS names
PRE_READS = load("preproc_settle", "data", "read.json")["reads"]


def pre_read(axis, sub):
    hit = [r for r in PRE_READS if r["axis"] == axis and (sub in r["read"] or r["read"].endswith(sub.rstrip()) and sub.endswith(" "))]
    assert len(hit) == 1, (axis, sub, len(hit))
    return hit[0]["arms"]


def pre_dots(reads, name, loc="lower right", proc=None):
    """One row per read, one marker per target; open marker: the run fails the validation-curve test."""
    fig, ax = ps.figure()
    opened = False
    for i, (_, arms) in enumerate(reads):
        for j, (a, _, col, mk) in enumerate(PRE_ARMS):
            v, ok = arms.get(a) or [None, None]
            if v:
                ax.plot([v], [i + (j - 1.5) * 0.12], mk, color=col, mfc="none" if ok is False else col)
                opened |= ok is False
    rows_ = [lab for lab, _ in reads]
    ax.set_xscale("log"); ax.set_xlabel(YLAB)
    if held_both:
        ax.set_xlim(dan_v4.__dict__["xlim"])   # identical axes to the full figure
    else:
        dan_v4.__dict__["xlim"] = ax.get_xlim()
    for _, lab, col, mk in PRE_ARMS:
        ax.plot([], [], mk, color=col, label=lab)
    if opened:
        ax.plot([], [], "o", color=ps.C.grey, mfc="none", label="open: validation loss rises")
    rows(ax, rows_, 3.2 if opened else 2.2)
    legend(fig, ax, loc)   # the process is in the slide title and the row labels: no room in the box
    save(fig, name)


KIT = [("ee_uug_me2", r"$u\bar ug$", [("bulk core", "bulk of phase space"), ("deepest coll_y", "most collinear bin"),
                                        ("deepest soft_x", "softest bin")]),
       ("ee_uugg_me2", r"$u\bar ugg$", [("bulk core", "bulk of phase space"), ("deepest coll_gg_y", r"most $gg$ collinear bin"),
                                          ("deepest coll_qg_y", r"most $qg$ collinear bin"), ("deepest soft_x", "softest bin")])]


def pre_kit(which, only=None):
    """e+e- -> u ubar g(g) per region: fine-tuned from the catalogue parent, or from scratch (one process: `only`)."""
    rows_ = []
    for p, pl, regs in KIT:
        if only and p != only:
            continue
        for sub, lab in regs:
            if which == "finetuned":
                axis = "phase space, fine-tuned (bulk core)" if sub == "bulk core" else "phase space, fine-tuned"
            else:
                axis = "training region" if sub == "bulk core" else "phase space, from scratch"
            rows_.append((f"{pl}, {lab}", pre_read(axis, f"{p} {sub}")))
    pre_dots(rows_, f"pre_kit_{which}" + (f"_{only}" if only else ""))


def pre_legs_zeroshot():
    lz = "legs, zero-shot"
    pre_dots([(r"catalogue, $2\to4$ not trained", pre_read(lz, "H2 zero-shot")),
              (r"catalogue, $2\to5$ not trained", pre_read(lz, "H2p5 zero-shot")),
              (r"$Z+4g$ from $Z+1,2,3\,g$", pre_read(lz, "Z+4g zero-shot from n<=3 raw")),
              (r"same, $a+b\log|\mathcal{M}|^2_{\rm pred}$", pre_read(lz, "affine-mapped"))], "pre_legs_zeroshot")


def pre_legs():
    lf, ls = "legs, fine-tuned", "legs, from scratch (control)"
    pre_dots([(r"fine-tuned on $10^3$ events", pre_read(lf, "Z+4g D_ft 1000 ")),
              (r"fine-tuned on $10^4$ events", pre_read(lf, "Z+4g D_ft 10000")),
              (r"from scratch on $10^3$ events", pre_read(ls, "Z+4g D_ft 1000 ")),
              (r"from scratch on $10^4$ events", pre_read(ls, "Z+4g D_ft 10000"))], "pre_legs", proc=r"$q\bar q\to Z+4g$")


def pre_loops():
    f, s = "loops, fine-tuned", "loops, from scratch (control)"
    pre_dots([("not trained on one loop", pre_read("loops, zero-shot", "H5 zero-shot")),
              (r"fine-tuned on $10^3$ events", pre_read(f, "H5 D_ft 1000 ")),
              (r"fine-tuned on $10^4$ events", pre_read(f, "H5 D_ft 10000")),
              (r"from scratch on $10^3$ events", pre_read(s, "H5 D_ft 1000 ")),
              (r"from scratch on $10^4$ events", pre_read(s, "H5 D_ft 10000"))], "pre_loops", proc="catalogue, one loop")


def pre_pretraining():
    e = load("preproc_settle", "data", "effect_figs.json")["pretraining"]
    lab = {"catalogue parents": "catalogue, training processes"}
    pre_dots([(lab.get(k, k.replace("$Z", "$Z+").replace(r", $n\leq3$ parent", r", trained on $Z+1,2,3\,g$")), v)
              for k, v in e.items()],
             "pre_pretraining")



# ---- target shapes (analysis/preproc_settle/target_hists.py plot-merge, learned_power_plot.py), one panel each -------
PS = os.path.join(A, "preproc_settle")
SHIFTED = r"$T-\mathrm{med}\,T$, $T=\ln(|\mathcal{M}|^2/F)$"


def merge_talk(k):
    """Median per y_min bin of each target minus its median, and of ln(sum_t D_t/R) (target_hists.merge_parts)."""
    sys.path.insert(0, PS)
    import target_hists as th
    m = th.merge_parts(np.load(th.NPZ), k)
    arms = [("u", "", ps.C.purple)]   # the dipole sum over R alone: the slide's claim
    fig, ax = ps.figure()
    ly = np.log10(m["ymin"])
    for n, lab, col in arms:
        x = m[n] - np.nanmedian(m[n]); f = np.isfinite(x)
        th._band(ax, ly[f], x[f], 12, color=col, lw=2)
    ax.set_xlabel(r"$\log_{10}y_{\min}$, $y_{\min}=\min_{i<j}2p_i\cdot p_j/\hat s$")
    ax.set_ylabel(r"$\mathrm{med}_{\rm bin}U-\mathrm{med}\,U$," "\n" r"$U=\ln(\sum_t D_t/R)$")
    ps.process_label(ax, th.DS[k][2], loc="lower right" if k == "v4_gg_ggg" else "upper right")
    ps.layout(fig)
    save(fig, f"merge_{k}")


def learned_power_talk(cat="several lines"):
    """Target distributions of the process at the category's median fitted/fixed width ratio (learned_power_plot)."""
    sys.path.insert(0, PS)
    import learned_power_plot as lp
    mj = load("preproc_settle", "data", "learned_power.json")
    z = np.load(os.path.join(PS, "data", "learned_power.npz"))
    rows_ = [(s_, n, r) for s_, d in mj["rows"].items() for n, r in d.items()]
    dip = any("dipole" in r["hw"] for s_, n, r in rows_ if r["cat"] == cat)
    rr = sorted([(r["hw"]["learned"] / r["hw"]["suprio"], s_, n, r) for s_, n, r in rows_
                 if r["cat"] == cat and ("dipole" in r["hw"] or not dip)], key=lambda t: t[0])
    _, s_, n, r = rr[len(rr) // 2]   # the same process as learned_power_plot's figure
    arms = [("plain", "no preprocessing", ps.C.blue, "-"), ("emis", "eikonal and couplings removed", ps.C.vermillion, "-"),
            ("hybrid", "mass dimension removed", ps.C.orange, "--"), ("dipole", "Maitre", ps.C.sky, "-"),
            ("suprio", r"$R$ as in eq. 3", ps.C.green, "-")]   # the fixed-power R only (Joaquin 2026-12-01: "drop the new R")
    v = {k: z[f"{s_}|{n}|{k}"].astype(float) for k, *_ in arms if f"{s_}|{n}|{k}" in z.files}
    v = {k: x - np.median(x) for k, x in v.items()}
    e = np.linspace(min(x.min() for x in v.values()), max(x.max() for x in v.values()), 61)
    fig, ax = ps.figure()
    for k, lab, col, ls in arms:
        if k in v:
            ax.stairs(np.histogram(v[k], e)[0], e, color=col, ls=ls, label=lab)
    ax.set_yscale("log"); ax.set_xlabel(SHIFTED); ax.set_ylabel("events")
    lo, hi = ax.get_ylim(); ax.set_ylim(0.5, hi * 10 ** 6)   # decades above the histograms for the legend
    ps.layout(fig); ps.legend(ax, "upper left", title=lp.label(r["pdgs"]))   # the process heads the legend: no room beside it
    save(fig, "learned_power")


def dan_interp():
    """Daniel's own held-out split (b-free, recipes/catalog_daniel_heldout_nob.yaml) without the processes catalog_v4's
    training holds as the same process or an |M|^2-equal twin (analysis/catalog_case/dan_heldout_in_v4.py): held out from
    both catalogues, one row per group of his split (interpolation = his relabels, extrapolation = his new processes;
    analysis/catalog_daniel/data/v4_heldout_overlap.json). Both networks on the same first 1e4 test events of each pool:
    Daniel's network from existing_cross.py's read, ours from data/dan_both_v4test.json (dan_both_read.py over the
    zero-shot read of trial_1262's sigma stage, ccj_f48dae19c80d). The deck figure's style and x range."""
    sys.path.insert(0, os.path.join(A, "catalog_case"))
    from dan_heldout_in_v4 import held_in_v4
    held, _, same, eq = held_in_v4()
    inv4 = {x[0] for x in same + eq}
    grp = load("catalog_daniel", "data", "v4_heldout_overlap.json")["processes"]
    ex = load("catalog_case", "data", "existing_cross.json")["processes"]
    ours = load("catalog_case", "data", "dan_both_v4test.json")
    rs = []
    for g, lab in (("interp", "interpolation"), ("extrap", "extrapolation")):
        keep = [n for n in held if grp[n]["group"] == g and n not in inv4]
        assert all(n in ours and ours[n]["n"] == 10000 for n in keep), "a process without its 1e4-event test read"
        rs.append((lab, len(keep), [ex[n]["dan"][0] for n in keep], [ours[n]["med_abs_log"] for n in keep]))
    dan_v4()   # the deck figure's x range
    fig, ax = ps.figure()
    for i, (_, _, d, v) in enumerate(rs):
        for x, mk, col in ((d, "o", ps.C.blue), (v, "s", ps.C.orange)):
            m = np.median(x)
            ax.errorbar([m], [i], xerr=np.abs(boot95(x) - m)[:, None], fmt=mk, color=col, capsize=2.5)
    rows(ax, [lab for lab, *_ in rs], 1.6)
    ax.set_xscale("log"); ax.set_xlabel(YLAB); ax.set_xlim(dan_v4.__dict__["xlim"])
    ax.plot([], [], "o", color=ps.C.blue, label=DAN_LEG)
    ax.plot([], [], "s", color=ps.C.orange, label=V4_LEG)
    legend(fig, ax, "lower right")
    save(fig, "dan_v4_interp")
    print([(lab, n, *(np.round(np.r_[np.median(x), boot95(x)], 3).tolist() for x in (d, v))) for lab, n, d, v in rs])

if __name__ == "__main__":
    if sys.argv[1:]:   # one figure: python talk_figs.py pre_legs
        globals()[sys.argv[1]](*sys.argv[2:]); sys.exit()
    ft_dsave("ee_uu"); ft_dsave("bbx_zz"); ft_at_scratch()
    copy_kin_tth(); copy_kin_tth("z"); ladder_c0()
    dan_v4(); dan_interp()
    qn_audit(); pid_qn()
    suprio_families("interp"); suprio_families("extrap")
    pre_kit("finetuned"); pre_kit("scratch", "ee_uug_me2"); pre_kit("scratch", "ee_uugg_me2"); pre_legs_zeroshot(); pre_legs(); pre_loops(); pre_pretraining()
    merge_talk("ee_uug"); merge_talk("v4_gg_ggg"); learned_power_talk()
