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
YLAB = r"median $|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$"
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
    ax.set_xlabel(r"training events $D_{\rm train}$"); ax.set_ylabel(YLAB)
    ps.process_label(ax, PROC[tg])
    legend(fig, ax, "lower left")
    save(fig, f"ft_dsave_{tg}")


def ft_at_scratch():
    """b bbar -> ZZ at D_train = 3162, per seed: scratch at its search best against the fine-tune run at scratch's
    hyperparameters (the fine-tune at its own search best: 5 of 6 runs blew up, said aloud)."""
    pr = load("ft_edge", "data", "step2_read.json")["bbx_zz"]["arms"]["per_run"]
    fig, ax = ps.figure()
    for arm, col, mk, name in (("S", SCR, "o", "from scratch"),
                               ("FatS", FT, "s", r"catalogue without $f\bar f\to ZZ$," "\nfine-tuned, scratch's settings")):
        pts = sorted((int(k.split("|")[4][1:]), r["all"]) for k, r in pr.items() if k.split("|")[3].split("_")[0] == arm)
        ax.plot(*zip(*pts), mk, color=col, label=name)
    ax.set_xticks([42, 43, 44]); ax.set_xlim(41.5, 44.5); ax.set_xlabel("seed")
    ax.set_yscale("log"); ax.set_ylabel(YLAB); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([3e-5, 1e-4], [r"$3\times10^{-5}$", r"$10^{-4}$"])
    ps.process_label(ax, PROC["bbx_zz"])
    legend(fig, ax, "upper left")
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
    rr = ps.true_pred_hist(ax, [{"label": "predicted, pretrained on Daniel's\nsplit, with diagram encoder", "edges": e,
                                 "pred": np.histogram(x, e, weights=w)[0], "truth": np.histogram(x, e)[0].astype(float),
                                 "style": {"color": FT}}], xlabel=r"$\sqrt{\hat s}-\sum m_f$ [GeV]")
    hn = np.histogram(x, e, weights=wn)[0]
    ax.stairs(hn, e, color=ps.C.grey, ls="--", label=r"truth of $u\bar u\to t\bar t%s$ (trained)" % X)
    ax.set_ylim(bottom=min(0.5, hn[hn > 0].min() / 2))   # every filled bin of the second truth on the frame
    ax.set_xscale("log"); rr.set_xscale("log")
    ps.process_label(ax, r"$gg\to t\bar t%s$" % X)
    ps.layout(fig); ps.apply_headroom(fig)
    ps.legend_free(ax)
    save(fig, "copy_kin_tth" if b == "h" else "copy_kin_tt" + b)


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
    ax.scatter(sq("ee_dd_nlo"), cat("ee_dd_nlo", "c0"), s=2, color=ps.C.blue, rasterized=True, label=r"$d\bar d$ pool")
    ax.scatter(sq("ee_bb_nlo"), cat("ee_bb_nlo", "c0"), s=2, color=ps.C.vermillion, rasterized=True,
               label=r"$b\bar b$ pool, $m_b=4.7$ GeV")
    g = np.geomspace(25, 1000, 200)
    ax.plot(g, L.CF * (np.pi ** 2 - 8) + L.mitov_moch(g), color="k", ls="--", label=r"$b\bar b$, massless limit")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$\sqrt{\hat s}$ [GeV]"); ax.set_ylabel(r"finite part $c_0=V_{\rm fin}/(|\mathcal{M}_0|^2\alpha_s/2\pi)$")
    ps.process_label(ax, r"$e^+e^-\to q\bar q$, one loop", loc="lower right")
    legend(fig, ax, "upper left")
    save(fig, "ladder_c0")


# ---- Daniel's catalogue against ours (analysis/catalog_case/dan_on_v4.py) -------------------------------------------
DAN_SETS = {"generalisation": {"H1": "new combinations", "H2": r"$2\to4$", "H2p5": r"$2\to5$", "H3": "top at other masses",
                               "H5": "one loop", "H6": r"$\alpha_s=0.13$"},
            "tests": {"H7E": r"$\sqrt{\hat s}$ 6-20 TeV", "H7c": r"$p_T\geq30$ GeV", "PP4": r"$pp$ test",
                      "EE4": r"$e^+e^-$ test", "HD4": "held out, MadEvent", "HD5": "one loop, MadEvent"}}


def dan_v4(which):
    ax_ = load("catalog_case", "data", "dan_on_v4.json")["axes"]
    names = DAN_SETS[which]
    fig, ax = ps.figure()
    for i, k in enumerate(names):
        s = ax_[k]["summary"]
        ax.plot([s["median_dan"]], [i], "o", color=ps.C.blue)
        ax.plot([s["median_v4"]], [i], "s", color=ps.C.orange)
    rows(ax, list(names.values()), 2.0)
    ax.set_xscale("log"); ax.set_xlabel(YLAB)
    ax.plot([], [], "o", color=ps.C.blue, label="pretrained on Daniel's\ncatalogue, short run")
    ax.plot([], [], "s", color=ps.C.orange, label="pretrained on our\ncatalogue, long run")
    legend(fig, ax, "lower right")
    save(fig, f"dan_v4_{which}")


# ---- quantum-number inputs (analysis/qn_embedding/encoding_audit.py, pidqn_lnmed.py) -----------------------------
def qn_audit():
    ent = load("qn_embedding", "out", "encoding_audit.json")["catalog_v4"]["entries"]
    names = {"Q": "charge", "T3": r"weak isospin $T_3$", "B": "baryon number", "L": "lepton number", "spin": "spin",
             "colour rep.": "colour", "mass": "mass", "generation": "generation"}
    fig, ax = ps.figure()
    ax.barh(range(len(names)), [ent[k]["unexplained"] for k in names], color=ps.C.blue)
    rows(ax, list(names.values()), 0)
    ax.set_xlabel(r"share not linear in the others, $1-R^2$")
    save(fig, "qn_audit")


def pid_qn():
    s = load("qn_embedding", "out", "pidqn_lnmed.json")["summary"]["lnmed"]
    sets = [("PP4", r"$pp$ test"), ("EE4", r"$e^+e^-$ test"), ("held", "held out"), ("HD", "held out, MadEvent"),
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
def suprio_families(sp):
    import suprio
    from heldout_per_process import GROUPS
    meta = {"dc_" + p["folder"]: p for p in load("catalog_daniel", "classes_default.json")["processes"]}
    procs_of = {g: [n for n in suprio.split()[sp] if meta[n]["test_group"] == g] for g, _ in GROUPS[sp]}
    llm = {n: float(np.median(np.abs(v))) for n, v in suprio.llm("medabs").items()}   # median over his 3 seeds
    ours = {t: {n: q["median_abs_delta"] for n, q in load("llm_compare", "data", "split", f"{t}_heldout.json")["processes"].items()}
            for t in ("c_best", "c_level_retrain")}
    arms = [("Suprio's LLM, particle IDs", llm, "k", "*"),
            ("our LLoCa, his training processes", ours["c_best"], ps.C.blue, "o"),
            ("+ process mean from\ndiagrams, retrained", ours["c_level_retrain"], ps.C.vermillion, "D")]
    fig, ax = ps.figure()
    for i, (g, _) in enumerate(GROUPS[sp]):
        for _, d, col, mk in arms:
            ax.plot([np.median([d[n] for n in procs_of[g]])], [i], mk, color=col)
    rows(ax, [short for _, short in GROUPS[sp]], 4.0)
    ax.set_xscale("log"); ax.set_xlabel(YLAB)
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


def pre_dots(reads, name, loc="lower right"):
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
    for _, lab, col, mk in PRE_ARMS:
        ax.plot([], [], mk, color=col, label=lab)
    if opened:
        ax.plot([], [], "o", color=ps.C.grey, mfc="none", label="open: fails curve test")
    rows(ax, rows_, 2.6 if opened else 2.2)
    legend(fig, ax, loc)
    save(fig, name)


KIT = [("ee_uug_me2", r"$u\bar ug$", [("bulk core", "bulk"), ("deepest coll_y", "deepest collinear"),
                                        ("deepest soft_x", "deepest soft")]),
       ("ee_uugg_me2", r"$u\bar ugg$", [("bulk core", "bulk"), ("deepest coll_gg_y", r"deepest $gg$ collinear"),
                                          ("deepest coll_qg_y", r"deepest $qg$ collinear"), ("deepest soft_x", "deepest soft")])]


def pre_kit(which):
    """e+e- -> u ubar g(g) per region: fine-tuned from the catalogue parent, or from scratch."""
    rows_ = []
    for p, pl, regs in KIT:
        for sub, lab in regs:
            if which == "finetuned":
                axis = "phase space, fine-tuned (bulk core)" if sub == "bulk core" else "phase space, fine-tuned"
            else:
                axis = "training region" if sub == "bulk core" else "phase space, from scratch"
            rows_.append((f"{pl}, {lab}", pre_read(axis, f"{p} {sub}")))
    pre_dots(rows_, f"pre_kit_{which}")


def pre_legs_zeroshot():
    lz = "legs, zero-shot"
    pre_dots([(r"catalogue $2\to4$", pre_read(lz, "H2 zero-shot")),
              (r"catalogue $2\to5$", pre_read(lz, "H2p5 zero-shot")),
              (r"$Z+4g$", pre_read(lz, "Z+4g zero-shot from n<=3 raw")),
              (r"$Z+4g$, shape only", pre_read(lz, "affine-mapped"))], "pre_legs_zeroshot")


def pre_legs():
    lf, ls = "legs, fine-tuned", "legs, from scratch (control)"
    pre_dots([(r"$Z+4g$ fine-tuned, $D_{\rm train}=10^3$", pre_read(lf, "Z+4g D_ft 1000 ")),
              (r"$Z+4g$ fine-tuned, $D_{\rm train}=10^4$", pre_read(lf, "Z+4g D_ft 10000")),
              (r"$Z+4g$ from scratch, $D_{\rm train}=10^3$", pre_read(ls, "Z+4g D_ft 1000 ")),
              (r"$Z+4g$ from scratch, $D_{\rm train}=10^4$", pre_read(ls, "Z+4g D_ft 10000"))], "pre_legs")


def pre_loops():
    f, s = "loops, fine-tuned", "loops, from scratch (control)"
    pre_dots([("zero-shot", pre_read("loops, zero-shot", "H5 zero-shot")),
              (r"fine-tuned, $D_{\rm train}=10^3$", pre_read(f, "H5 D_ft 1000 ")),
              (r"fine-tuned, $D_{\rm train}=10^4$", pre_read(f, "H5 D_ft 10000")),
              (r"from scratch, $D_{\rm train}=10^3$", pre_read(s, "H5 D_ft 1000 ")),
              (r"from scratch, $D_{\rm train}=10^4$", pre_read(s, "H5 D_ft 10000"))], "pre_loops")


def pre_pretraining():
    e = load("preproc_settle", "data", "effect_figs.json")["pretraining"]
    lab = {"catalogue parents": "catalogue pretraining"}
    pre_dots([(lab.get(k, k.replace(r", $n\leq3$ parent", r" in the $n\leq3$ pretraining")), v) for k, v in e.items()],
             "pre_pretraining")


if __name__ == "__main__":
    if sys.argv[1:]:   # one figure: python talk_figs.py pre_legs
        globals()[sys.argv[1]](*sys.argv[2:]); sys.exit()
    ft_dsave("ee_uu"); ft_dsave("bbx_zz"); ft_at_scratch()
    copy_kin_tth(); copy_kin_tth("z"); ladder_c0()
    dan_v4("generalisation"); dan_v4("tests")
    qn_audit(); pid_qn()
    suprio_families("interp"); suprio_families("extrap")
    pre_kit("finetuned"); pre_kit("scratch"); pre_legs_zeroshot(); pre_legs(); pre_loops(); pre_pretraining()
