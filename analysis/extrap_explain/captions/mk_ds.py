"""Captions of the step 10 (c) figures (figs/s4bft_ds_*: the fine-tuned kinematic distributions), numbers from
data/s4bft_dsigma.json (s4bft_dsigma.py). Run: python analysis/extrap_explain/captions/mk_ds.py (writes ds_caps.json
beside it; checks each caption with tools/check_caption.py)"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
EE = os.path.dirname(HERE)
FA = os.path.dirname(os.path.dirname(EE))
sys.path[:0] = [FA, EE]
import storyline4b as S  # noqa: E402
import s4bft_dsigma as M  # noqa: E402

res = json.load(open(os.path.join(EE, "data", "s4bft_dsigma.json")))["dists"]
o = json.load(open(os.path.join(EE, "data", "storyline4b.json")))
TAB = M.tables(M.load()[0], o)   # the figures' records (load's checks refuse as in s4bft_dsigma.py)
PROC = {"v4_gg_httx": "g g -> t tbar H", "v4_ddx_httx": "d dbar -> t tbar H", "dc_ssx_zhh": "s sbar -> Z H H",
        "v4_ddx_hhwpwm": "d dbar -> W+ W- H H", "v4_epem_hhvevex": "e-e+ -> nu_e nubar_e H H"}
POOL = {"v4_gg_httx": "2000 MadEvent unweighted events of g g -> t tbar H in 13 TeV p p collisions",
        "v4_ddx_httx": "2000 MadEvent unweighted events of d dbar -> t tbar H in 13 TeV p p collisions",
        "v4_ddx_hhwpwm": "2000 MadEvent unweighted events of d dbar -> W+ W- H H in 13 TeV p p collisions",
        "dc_ssx_zhh": "the 10000 MadEvent unweighted test events of s sbar -> Z H H in 13 TeV p p collisions"}
X = {"shat": "sqrt(s_hat) [GeV], the partonic energy", "msys_tth": "m_ttbar [GeV], the invariant mass of the t tbar pair",
     "msys_mh": "m_HH [GeV], the invariant mass of the two Higgs bosons", "pt_h": "p_T,H [GeV], the Higgs boson's transverse momentum",
     "y_h": "y_H, the Higgs boson's rapidity", "pt_t": "p_T,t [GeV], the top quark's transverse momentum", "y_t": "y_t, the top quark's rapidity",
     "pt_hh": "p_T,HH [GeV], the transverse momentum of the Higgs pair", "y_hh": "y_HH, the rapidity of the Higgs pair"}
SETUP = ("Six pretrainings on the same training catalogue of tree and one-loop processes (one run each, same model, data and seed) "
         "differ only in how each particle is described to the network; each is fine-tuned on this held-out process with D of its "
         "events (an 8-trial learning-rate search per D, the best trial by validation loss, its model after the uncertainty fit); "
         "from scratch: the same search and events with no pretraining. ")
NAMES = {"qn_zs": "zero shot", "qn_d100": "fine-tuned, D = 100", "qn_d1000": "fine-tuned, D = 1000", "qn_d10": "all quantum numbers",
         "no_BL_spin_d10": "without B, L, spin", "pid_d10": "PDG id, token", "scr_qn_d10": "from scratch, quantum numbers",
         "scr_pid_d10": "from scratch, PDG id"}
SETS = {"qn": (["qn_zs", "qn_d100", "qn_d1000"],
               'Arms (legend, all blue, the pretraining with all quantum numbers: charge, spin, colour, baryon number B, lepton '
               'number L, ...): "zero shot" (dotted), read on this process unseen; "fine-tuned, D = 100" (dashed) and "fine-tuned, '
               'D = 1000" (solid), fine-tuned with 100 and 1000 events. '),
        "d10": (["qn_d10", "no_BL_spin_d10", "pid_d10"],
                'Arms (legend; the heading\'s "D = 10": each fine-tuned with 10 events): "all quantum numbers" (charge, spin, colour, '
                'B, L, ...; blue), "without B, L, spin" (green) and "PDG id, token" (the PDG id as a learned token; orange, dashed), three '
                "of the six pretrainings (the other three, without B, L; PDG id, linear; PDG id + mass, linear, are not drawn). "
                "With one run per arm, arms within the seed factor 1.44 of each other are not ranked. "),
        "scr": (["qn_d10", "scr_qn_d10", "scr_pid_d10"],
                'Arms (legend; the heading\'s "D = 10": each trained with 10 events): "fine-tuned, all quantum numbers" (blue); '
                '"from scratch, quantum numbers" (grey, dashed) on the quantum-number inputs and "from scratch, PDG id" (vermillion, '
                "dotted) on the PDG-id token inputs. ")}
LIN = "an asinh axis centred on 1 (linear near 1, logarithmic beyond), its range set by this figure's own bins"
LOG = ("a log axis set by this figure's own bins: a side whose ratios pass a factor 3.2 from 1 ends at its extreme ratio when a "
       "power of ten lies between that ratio and 1, else at the next power of ten")


def thirds_txt(r, arms, tag):
    out = []
    for a in arms:
        t = r["thirds"][a]
        m = " / ".join(f"{v:.3g}" for v in t["median"])
        ci = (" (68% intervals " + ", ".join(f"[{c[0]:.3g}, {c[1]:.3g}]" for c in t["ci68"]) + ")") if t["ci68"] else ""
        out.append(f"{'fine-tuned, all quantum numbers' if (tag, a) == ('scr', 'qn_d10') else NAMES[a]} {m}{ci}, total {t['total']:.3g}")
    return "; ".join(out)


TH = ("lowest", "middle", "highest")


def split_txt(n):
    return f"the {n} bins with true events taken in x order as {n // 3}, {2 * n // 3 - n // 3} and {n - 2 * n // 3}"


def calls_txt(r, Ds):
    c = {k: v for k, v in r["offsets"].items() if k.startswith("qn/")}
    if not c:
        return " No third of the all-quantum-number zero shot is off by more than a factor 2."
    return (" Thirds where the all-quantum-number zero shot is off by more than a factor 2, and whether the fine-tune recovers "
            "them (its 68% interval inside 1/1.44 to 1.44; 1.44 is the factor by which one fine-tune's error differs between "
            "two seeds) at D = " + " / ".join(Ds) + ": "
            + "; ".join(f"{TH[int(k[-1])]} third (zero shot {v['zero_shot']:.3g}): " + " / ".join(v[D] for D in Ds) for k, v in c.items()) + ".")


caps = {}
for key, r in res.items():
    x, p, E = r["obs"], r["probe"], r["sqrts"]
    dk = key[len(x) + 1:]
    fam = S.family(p)
    xk = x if x != "msys" else ("msys_tth" if fam == "tth" else "msys_mh")
    where = (f"at collider energy sqrt(s) = {E:.0f} GeV (its dsigma events at that energy; no ISR)" if E else "")
    ev = (f"the MadEvent unweighted events of e-e+ -> nu_e nubar_e H H at sqrt(s) = {E:.0f} GeV" if E else POOL[p])
    win = ("" if r["share_above_window"] in (None, 0, 0.0) else
           f" A share {r['share_above_window']:.3g} of these events lies above the fine-tuning events' sqrt(s_hat) range.")
    for tag, (arms, ad) in SETS.items():
        drawn = [a for a in arms if a in r["thirds"]]
        mr = M.merged(TAB[dk]["obs"][x])
        rax = LIN if S.ratio_axis([dict(mr[a], arm=a) for a in arms]) else LOG   # as s4bft_dsigma.draw sets it
        caps[f"s4bft_ds_{x}_{dk}_{tag}"] = (
            f"{PROC[p]} (the legend's heading)" + (f" {where}" if where else "") + ", held out of the pretraining. " + SETUP
            + f"Upper panel: N_ev against {X[xk]}, the number of events per bin: for the truth (\"truth\", black) the unweighted "
            "MadEvent events, so the histogram is dsigma up to a constant; for each arm the sum over the same events of "
            f"|M|^2_pred/|M|^2_true, its predicted dsigma; {r['n_bins']} bins, the zero-shot figures' bins"
            + (", log-spaced on a log x axis" if x in S.LOGX else ", equal width from the smallest to the largest true value") + ". Lower panel: "
            f"N_pred/N_true against the same x, each arm's prediction over the truth in the same bin, on {rax}. "
            + f"Events: {ev}, generated apart from every training event.{win} " + ad
            + f"Read, the median of the per-bin N_pred/N_true in the lowest / middle / highest third ({split_txt(r['n_bins'])}), "
            "(of two bins, their mean), with a 68% interval from resampling each bin's events (the trained arms; widened to "
            "hold the median), and the ratio of totals (the prediction is not normalised to the truth): " + thirds_txt(r, drawn, tag) + "." + (calls_txt(r, ("100", "1000")) if tag == "qn" else ""))
ARMN = {"qn": "all quantum numbers (charge, spin, colour, baryon number B, lepton number L, ...)",
        "no_BL_spin": "without B, L, spin (all quantum numbers but B, L and spin)", "pid": "PDG id, token (the PDG id as a learned token)"}
for x in ("shat", "pt_h"):
    for a in S.KEY_ARMS:
        recs = [dict(S.shape_density(M.merged(TAB[p]["obs"][x])[f"{a}_{s_}"]), arm=s_) for p in S.NAMED for s_ in ("zs", "d1000")]
        rax = LIN if S.ratio_axis(recs) else LOG
        nbin = {p: res[f"{x}_{p}"]["n_bins"] for p in S.NAMED}
        rd = "; ".join(f"{PROC[p]}: zero shot " + " / ".join(f"{v:.3g}" for v in res[f"{x}_{p}"]["thirds"][f"{a}_zs"]["median"])
                       + ", fine-tuned with D = 1000 " + " / ".join(f"{v:.3g}" for v in res[f"{x}_{p}"]["thirds"][f"{a}_d1000"]["median"])
                       for p in S.NAMED)
        caps[f"s4bft_ds_overlay_tth_{x}_{a}"] = (
            "g g -> t tbar H against d dbar -> t tbar H, the same final state from a gluon pair and from a quark pair, both held "
            "out of the pretraining, read zero shot and fine-tuned with D = 1000 of their own events. " + SETUP
            + f"Upper panel: (1/N_true^tot) dN_ev/dln x against {X[x]}: the events per bin over the process's total number of "
            "true events and over the bin's width in ln x, so the two truths' shapes compare although each process is binned on "
            f"its own range (g g -> t tbar H in {nbin['v4_gg_httx']} bins, d dbar -> t tbar H in {nbin['v4_ddx_httx']}, "
            "log-spaced on a log x axis); each prediction is divided by the same true total, so it keeps its rate offset; \"truth, gg\" and \"truth, d dbar\" (black) the unweighted MadEvent events, each arm "
            "the sum over the same events of |M|^2_pred/|M|^2_true, divided the same way. The process is told by line width "
            "(thick g g, thin d dbar), the state by line style: zero shot dotted, fine-tuned with D = 1000 solid, both in the "
            "pretraining's colour. Lower panel: "
            f"N_pred/N_true per bin, on {rax}. Events: 2000 MadEvent unweighted events of each process in 13 TeV p p "
            f"collisions. The pretraining (one per figure): {ARMN[a]}. Read, the median of the per-bin N_pred/N_true in the "
            "lowest / middle / highest third of the bins with true events: " + rd + ".")
json.dump(caps, open(os.path.join(HERE, "ds_caps.json"), "w"), indent=1)
bad = 0
for k, c in caps.items():
    q = subprocess.run([sys.executable, os.path.join(FA, "tools", "check_caption.py"), os.path.join(EE, "figs", k + ".png"), c],
                       capture_output=True, text=True)
    ok = q.returncode == 0
    bad += not ok
    print(k, "OK" if ok else "NOT OK\n" + q.stdout + q.stderr)
print(len(caps), "captions,", bad, "not OK")
