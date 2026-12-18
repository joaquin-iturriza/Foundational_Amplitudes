"""Captions and study sentences of the storyline 4b figure set (extrap_explain step 2), e+e- ones one per collider energy. Run: python analysis/extrap_explain/captions/mk.py (writes caps.json, sentences.json beside it; checks each caption with tools/check_caption.py)"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import json, re, subprocess, sys, io, contextlib
import numpy as np
FA = os.path.dirname(os.path.dirname(os.path.dirname(os.getcwd())))
sys.path[:0] = [FA, os.path.join(FA, "analysis", "extrap_explain")]
import storyline4b as S
D = FA + "/analysis/extrap_explain/figs/storyline4b_%s.png"
o = json.load(open(FA + "/analysis/extrap_explain/data/storyline4b.json"))
with contextlib.redirect_stdout(io.StringIO()):
    R = S.ratio_summary(o)
H = {r["probe"]: r for r in S.hists(o)}
ARMN = {"qn": "all quantum numbers", "no_BL": "without $B$, $L$", "no_BL_spin": "without $B$, $L$, spin",
        "pid": "PDG id, token", "species": "PDG id, linear", "species_mass": "PDG id + mass, linear"}
ADEF = {"qn": '"all quantum numbers" (charge, spin, colour, baryon number B, lepton number L, ...)',
        "no_BL": '"without $B$, $L$" (all quantum numbers but B and L; dashed)', "no_BL_spin": '"without $B$, $L$, spin" (all quantum numbers but B, L and spin)',
        "pid": '"PDG id, token" (the particle\'s PDG id as a learned token; dashed)', "species": '"PDG id, linear" (the PDG id through the linear property encoder; dash-dotted)',
        "species_mass": '"PDG id + mass, linear" (the PDG id and the mass columns through the linear property encoder; dotted)'}
def arms_of(g):
    other = ""
    return (f"Arms (legend, {len(g)} of the six pretrainings on the same training catalogue of tree and one-loop processes, one run each, same model, data and seed, differing only in how each particle is described to the network): "
            + ", ".join(ADEF[a] for a in g) + ". Every arm is read zero shot (the process never trained on) at its final model.")
arms = ('Arms (legend): six pretrainings on the same training catalogue of tree and one-loop processes (one run each, same model, data and seed) that differ only in how each particle is described to the network: "all quantum numbers" (charge, spin, colour, baryon number B, lepton number L, ...), "without $B$, $L$" (all quantum numbers but B and L; dashed), "without $B$, $L$, spin" (B, L and spin dropped), "PDG id, token" (the particle\'s PDG id as a learned token), "PDG id, linear" (the PDG id through the linear property encoder), "PDG id + mass, linear" (the same plus the mass columns). Every arm is read zero shot (the process never trained on) at its final model.')
POOL = {"v4_gg_httx": "2000 MadEvent unweighted events of g g -> t tbar H in 13 TeV p p collisions",
        "v4_ddx_httx": "2000 MadEvent unweighted events of d dbar -> t tbar H in 13 TeV p p collisions",
        "v4_ddx_hhwpwm": "2000 MadEvent unweighted events of d dbar -> W+ W- H H in 13 TeV p p collisions",
        "v4_epem_hhvevex": "501 MadEvent unweighted events of e^-e^+ -> nu_e nubar_e H H at sqrt(s) = 3 TeV, no ISR (a dsigma is at one collider energy, the highest of the four the process's test events span, so there is no sqrt(s_hat) figure for it)",
        "dc_ssx_zhh": "the 10000 MadEvent unweighted test events of s sbar -> Z H H in 13 TeV p p collisions"}
ACC = ("The box figures score this process on its own 1e4 test events, drawn by our catalogue's sampler; that sampler records no per-event sampling density, so its events give no dsigma, and the distributions use MadEvent events instead. ")
X = {"shat": r"$\sqrt{\hat s}$ [GeV], the partonic energy", "msys_tth": r"$m_{t\bar t}$ [GeV], the invariant mass of the t tbar pair",
     "msys_mh": r"$m_{HH}$ [GeV], the invariant mass of the two Higgs bosons", "pt_h": r"$p_{T,H}$ [GeV], the Higgs boson's transverse momentum",
     "y_h": r"$y_H$, the Higgs boson's rapidity", "pt_t": r"$p_{T,t}$ [GeV], the top quark's transverse momentum", "y_t": r"$y_t$, the top quark's rapidity",
     "pt_hh": r"$p_{T,HH}$ [GeV], the transverse momentum of the Higgs pair", "y_hh": r"$y_{HH}$, the rapidity of the Higgs pair"}
PROC = {"v4_gg_httx": "$gg\\to t\\bar tH$", "v4_ddx_httx": "$d\\bar d\\to t\\bar tH$", "dc_ssx_zhh": "$s\\bar s\\to ZHH$",
        "v4_ddx_hhwpwm": "$d\\bar d\\to W^+W^-HH$", "v4_epem_hhvevex": "$e^-e^+\\to\\nu_e\\bar\\nu_e HH$"}
Y = " The rapidity is taken in the partonic centre-of-mass frame (the incoming pair's rapidity subtracted)."
# where e-e+ -> nu nu HH sits in the box figure's multi-Higgs spread (fifth cold read: its distributions are 3-30x off)
EE = ""   # e+e- figures: captions in caps_ee.json (per energy)
def binning(r, k):
    e = r[k][0]["edges"]
    lg = k in S.LOGX
    return (f"{len(e) - 1} bins" + (", log-spaced from the 0.5% quantile of the true events, the first bin reaching down to the smallest value, on a log x axis" if lg else ", equal width")
            + (" (40 asked; adjacent bins summed in pairs where a bin inside the range would hold no true event)" if len(e) - 1 < 40 else ""))
def read(key, g=None):
    a = {x: v for x, v in R[key].items() if g is None or x in g}
    return "Read, the median of the per-bin N_pred/N_true in the lowest / middle / highest third of the bins: " + "; ".join(
        f"{ARMN[x]} {v['thirds_median'][0]:.2g} / {v['thirds_median'][1]:.2g} / {v['thirds_median'][2]:.2g}" for x, v in a.items()) + "."
LIN = "an asinh axis centred on 1 (linear near 1, logarithmic beyond; its ratios span under a factor 10), its range set by this figure's own bins"
LOG = "a log axis set by this figure's own bins, out to the next power of ten on each side its ratios pass a factor 3.2 from 1"
caps = {}
for p, r in H.items():
    if "epem" in p:
        continue
    fam = r["family"]
    for k in S.dists(r):
      for tag, g in S.ARM_SPLIT.items():
        xk = k if k != "msys" else ("msys_tth" if fam == "tth" else "msys_mh")
        rax = LIN if S.ratio_axis([d for d in r[k] if d["arm"] in g]) else LOG
        caps[f"{k}_{p}{tag}"] = (f"{PROC[p]} (the legend's heading), held out of training, read zero shot. Upper panel: $N_{{\\rm ev}}$ against {X[xk]}, the number of events per bin: "
            f"for the truth (\"truth\", black) the unweighted MadEvent events, so the histogram is dsigma up to a constant; for each arm the sum over the same events of |M|^2_pred/|M|^2_true, its predicted dsigma; {binning(r, k)}. "
            f"Lower panel: $N_{{\\rm pred}}/N_{{\\rm true}}$ against the same x, that arm's prediction over the truth in the same bin, on {rax}. Events: {POOL[p]}. "
            + (Y if k.startswith("y") else "") + " " + arms_of(g) + " " + read(f"{k}_{p}", g)
            + (EE if p == "v4_epem_hhvevex" else ""))
# e-e+ -> nu nu~ H H: its test events span four collider energies, one figure per energy (dsigma is at one sqrt(s))
HE = {r["probe"] + f"_{r['sqrts']:.0f}GeV": r for r in S.hists(o) if "epem" in r["probe"] and "sqrts" in r}
for pk, r in HE.items():
    E = int(round(r["sqrts"]))
    for k in S.dists(r):
      for tag, g in S.ARM_SPLIT.items():
        key, xk = f"{k}_{pk}", (k if k != "msys" else "msys_mh")
        rax = LIN if S.ratio_axis([d for d in r[k] if d["arm"] in g]) else LOG
        caps[key + tag] = (f"$e^-e^+\\to\\nu_e\\bar\\nu_e HH$ (the legend's heading) at collider energy $\\sqrt{{s}}$ = {E} GeV, one of the four energies its test events span (365, 500, 1000, 3000 GeV), held out of training, read zero shot. Upper panel: $N_{{\\rm ev}}$ against {X[xk]}, the number of events per bin: "
            f"for the truth (\"truth\", black) the unweighted MadEvent events, so the histogram is dsigma up to a constant; for each arm the sum over the same events of |M|^2_pred/|M|^2_true, its predicted dsigma; {binning(r, k)}. "
            f"Lower panel: $N_{{\\rm pred}}/N_{{\\rm true}}$ against the same x, that arm's prediction over the truth in the same bin, on {rax}. Events: {int(sum(r[k][0]['truth']))} MadEvent unweighted events of e^-e^+ -> nu_e nubar_e H H at sqrt(s) = {E} GeV, no ISR. "
            + (Y if k.startswith("y") else "") + " " + arms_of(g) + " " + read(key, g)
            + " The predicted totals at this energy (the sum of |M|^2_pred/|M|^2_true over the events over their number, sigma_pred/sigma_true): " + ", ".join(f"{ARMN[a]} {R[key][a]['total']:.2g}" for a in g) + ".")
for obs, oa in ((o_, a_) for o_ in ("shat", "pt_h") for a_ in S.KEY_ARMS):
    gg, dd = R[f"{obs}_v4_gg_httx"], R[f"{obs}_v4_ddx_httx"]
    ng, nd = len(H["v4_gg_httx"][obs][0]["edges"]) - 1, len(H["v4_ddx_httx"][obs][0]["edges"]) - 1
    ov = [{"pred": d["pred"], "truth": d["truth"]} for p_ in S.NAMED for d in H[p_][obs] if d["arm"] == oa]
    rd = "; ".join(f"{ARMN[a]}: g g {gg[a]['thirds_median'][0]:.2g} / {gg[a]['thirds_median'][1]:.2g} / {gg[a]['thirds_median'][2]:.2g}, d dbar {dd[a]['thirds_median'][0]:.2g} / {dd[a]['thirds_median'][1]:.2g} / {dd[a]['thirds_median'][2]:.2g}" for a in (oa,))
    caps[f"overlay_tth_{obs}_{oa}"] = (f"g g -> t tbar H against d dbar -> t tbar H, the same final state from a gluon pair and from a quark pair (their threshold behaviour differs), both held out of training and read zero shot. Upper panel: $N_{{\\rm ev}}/N_{{\\rm true}}^{{\\rm tot}}$ against {X[obs]}, the events per bin divided by the process's total number of true events, so the two processes' shapes compare: \"truth, $gg$\" and \"truth, $d\\bar d$\" (black) the unweighted MadEvent events, the arm's prediction the sum over the same events of |M|^2_pred/|M|^2_true over the same total. The process is told by line width: thick lines $gg$ (legend entries ending \", $gg$\"), thin lines $d\\bar d$ (ending \", $d\\bar d$\"); colour and line style mark the arm. Each process is binned on its own true events, log-spaced on a log x axis: g g -> t tbar H in {ng} bins, d dbar -> t tbar H in {nd} bins"
        + (" (40 asked; adjacent bins summed in pairs where a bin inside the range would hold no true event)" if min(ng, nd) < 40 else "")
        + f". Lower panel: $N_{{\\rm pred}}/N_{{\\rm true}}$ against the same x, prediction over truth per bin, on {LIN if S.ratio_axis(ov) else LOG}. Events: 2000 MadEvent unweighted events of each process in 13 TeV p p collisions. "
        "Arm (legend; one arm per figure, the three key arms in three figures): " + ADEF[oa] + ", a pretraining on the same training catalogue of tree and one-loop processes (one run, same model, data and seed as the others). Read (median N_pred/N_true per third of the bins): " + rd + ".")
def thirds_read(g):   # per family and third, each arm's median over the family's processes (o["thirds"]: probe -> arm -> 3 x [m, ...])
    th, out = o["thirds"], []
    for f, nm in (("multih", "multi-Higgs"), ("tth", "t tbar H")):
        ps = sorted(set.intersection(*(set(v) for v in o["families"][f].values())) & set(th))   # the plotted processes (draw: common to every arm)
        out.append(nm + " " + "; ".join(f"{ARMN[a]} " + " / ".join("%.2g" % np.median([th[p][a][j][0] for p in ps if a in th[p]]) for j in range(3)) for a in g))
    return "the medians over the family's processes per third (lowest / middle / highest): " + "; ".join(out)
for n in ("box", "thirds"):
    for tag, g in S.ARM_SPLIT.items():   # boxes are filled or open by arm, never dashed
        caps[n + tag] = open(n + tag + ".txt").read().strip().replace("ARMS", re.sub(r"; (dashed|dash-dotted|dotted)\)", ")", arms_of(g))).replace("THIRDSREAD", thirds_read(g))
for p, r in H.items():   # Delta
    if "epem" in p:
        continue
    # Delta histograms of the box figure's test events, one common range over the six arms
    e = r["delta"][0]["edges"]
    for tag, g in S.ARM_SPLIT.items():
        qs = []
        for d in (x for x in r["delta"] if x["arm"] in g):
            c, ed = np.cumsum(d["counts"]) / sum(d["counts"]), np.asarray(d["edges"])
            q = [float(np.interp(f, c, ed[1:])) for f in (0.16, 0.5, 0.84)]
            qs.append(f"{ARMN[d['arm']]} {q[1]:+.2f} ({q[0]:+.2f} to {q[2]:+.2f})")
        caps[f"delta_{p}{tag}"] = (f"{PROC[p]} (the process label), held out of training, read zero shot: events per bin against $\\Delta=\\ln(|\\mathcal{{M}}|^2_{{\\rm pred}}/|\\mathcal{{M}}|^2_{{\\rm true}})$, the log of predicted over true |M|^2 per event (0: exact; above 0: overpredicted), on a log y axis. "
            f"Events: the process's {r['n']} test events; {len(e) - 1} equal bins from {e[0]:.1f} to {e[-1]:.1f}. "
            + arms_of(g) + " Read, the median of Delta and its 16% to 84% quantiles: " + "; ".join(qs) + ".")
bad_words = ["meeting", "catalog_v4", "large-width", "seed 42", "Daniel", "pp13", "ee4_", "smix"]
for n, c in caps.items():
    hit = [w for w in bad_words if w in c]
    assert not hit, (n, hit)
json.dump(caps, open("caps.json", "w"), indent=1)
bad = 0
for n, c in caps.items():
    r = subprocess.run(["python3", "tools/check_caption.py", D % n, c], cwd=FA, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if " OK" not in out and not out.startswith("OK") or "may not name" in out:
        bad += 1
    print(n, out[-300:])
print(len(caps), "captions,", bad, "not OK")
# one plain sentence per figure for the study text: Joaquin's question (2026-11-28 "what it does with the kinematic
# distributions, is it just mimicking a close example?"), what to look at, what it shows with a number from the plotted data
NM = {"shat": "sqrt(s_hat)", "msys": "the system mass", "pt_h": "p_T,H", "y_h": "y_H", "pt_t": "p_T,t", "y_t": "y_t", "pt_hh": "p_T,HH", "y_hh": "y_HH"}
PL = {"v4_gg_httx": "g g -> t tbar H", "v4_ddx_httx": "d dbar -> t tbar H", "dc_ssx_zhh": "s sbar -> Z H H", "v4_ddx_hhwpwm": "d dbar -> W+ W- H H"}
sent = {}
for p, r in H.items():
    if "epem" in p:
        continue
    for k in S.dists(r):
        for tag, g in S.ARM_SPLIT.items():
            a = {x: v["thirds_median"] for x, v in R[f"{k}_{p}"].items() if x in g}
            best = min(a, key=lambda x: max(abs(np.log(t)) for t in a[x]))
            rng = [x for v in a.values() for x in v]
            sent[f"{k}_{p}{tag}"] = (f"What the network does with the {NM[k]} distribution of {PL[p]}, never trained on: read each arm's lower-panel ratio against 1 (flat at 1 = right shape and rate); "
                f"the per-third median ratios span {min(rng):.2g} to {max(rng):.2g}, closest to 1 for {ARMN[best]} ({' / '.join('%.2g' % t for t in a[best])} in the low / middle / high third).")
    for tag, g in S.ARM_SPLIT.items():
        qs = {}
        for d in (x for x in r["delta"] if x["arm"] in g):
            c, ed = np.cumsum(d["counts"]) / sum(d["counts"]), np.asarray(d["edges"])
            qs[d["arm"]] = float(np.interp(0.5, c, ed[1:]))
        b = min(qs, key=lambda x: abs(qs[x]))
        sent[f"delta_{p}{tag}"] = (f"How far each arm's per-event |M|^2 of {PL[p]}, never trained on, sits from the truth: read where each histogram peaks against Delta = 0; "
            f"the median Delta runs from {min(qs.values()):+.2f} to {max(qs.values()):+.2f} across the arms, nearest 0 for {ARMN[b]} ({qs[b]:+.2f}, a factor {np.exp(qs[b]):.3g}).")
for obs, oa in ((o_, a_) for o_ in ("shat", "pt_h") for a_ in S.KEY_ARMS):
    gg, dd = R[f"{obs}_v4_gg_httx"][oa]["thirds_median"], R[f"{obs}_v4_ddx_httx"][oa]["thirds_median"]
    sent[f"overlay_tth_{obs}_{oa}"] = (f"Does the {ARMN[oa]} arm give g g -> t tbar H and d dbar -> t tbar H (different thresholds) the same shape, i.e. copy one onto the other: compare the thick (g g) and thin (d dbar) lines in the ratio panel; "
        f"per third of {NM[obs]} its ratio is {' / '.join('%.2g' % t for t in gg)} for g g and {' / '.join('%.2g' % t for t in dd)} for d dbar.")
for n in ("box", "thirds"):
    for tag, g in S.ARM_SPLIT.items():
        med = {a: {f: float(np.median([v[0] for v in o["families"][f][a].values()])) for f in ("tth", "multih")} for a in g if a in o["families"]["tth"]}
        sent[n + tag] = (f"How well each particle description predicts held-out t tbar H + X and H H + X processes zero shot: compare the boxes per family (left is better); "
            "the family medians of med|log(pred/true)| are " + "; ".join(f"{ARMN[a]} t tbar H {m['tth']:.2g}, H H {m['multih']:.2g}" for a, m in med.items()) + ".")
OBS = {"msys": "the Higgs-pair mass m_HH", "pt_hh": "the Higgs pair's p_T", "y_hh": "the Higgs pair's rapidity"}
for pk, r in HE.items():
    E = int(round(r["sqrts"]))
    for k in S.dists(r):
        for tag, g in S.ARM_SPLIT.items():
            key = f"{k}_{pk}"
            th = {x: v["thirds_median"] for x, v in R[key].items() if x in g}
            shape = lambda t: "flat" if max(t) / min(t) < 1.5 else ("rising" if t[2] > t[0] else "falling") + f" from {t[0]:.2g} to {t[2]:.2g}"
            sent[key + tag] = (f"Does the zero-shot prediction reproduce {OBS[k]} of e-e+ -> nu nu~ H H at sqrt(s) = {E} GeV? Read each arm's ratio panel against 1 (closer is better): "
                + "; ".join(f"{ARMN[x]} sits at {min(t):.2g}-{max(t):.2g} of the truth across the thirds of the bins ({shape(t)}), total {R[key][x]['total']:.2g}" for x, t in th.items()) + ".")
assert set(sent) == set(caps), set(caps) ^ set(sent)
json.dump(sent, open("sentences.json", "w"), indent=1)
