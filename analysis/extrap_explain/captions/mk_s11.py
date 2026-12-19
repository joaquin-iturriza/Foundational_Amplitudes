"""Captions of the step 11 figures (copy fraction, fine-tuned delta densities, per-third errors, MSE against D), numbers
from data/s4b_copy_read.json and data/s4b_partc.json. Run: python analysis/extrap_explain/captions/mk_s11.py (writes
s11_caps.json beside it; checks each caption with tools/check_caption.py)"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
EE = os.path.dirname(HERE)
FA = os.path.dirname(os.path.dirname(EE))
sys.path[:0] = [FA, EE]
import storyline4b as S  # noqa: E402
from s4b_copy import K2D  # noqa: E402

cr = json.load(open(os.path.join(EE, "data", "s4b_copy_read.json")))
pc = json.load(open(os.path.join(EE, "data", "s4b_partc.json")))["thirds"]
OV = json.load(open(os.path.join(EE, "data", "s4b_partc.json")))["overflow"]   # per figure and arm: events beyond -2.95 / +2.95
PRE = ("Six pretrainings on the same training catalogue of tree and one-loop processes (one run each, same model, data and seed) "
       "differ only in how each particle is described to the network; each is fine-tuned on one held-out target process with D "
       "of its events (an 8-trial learning-rate search per target and D, the best trial and checkpoint by the validation mu-MSE, the mean squared error of the predicted mean, its model after the "
       "final training stage that fits a per-event uncertainty of the prediction) and scored on that target's 10000 test events")
ZS = "; zero shot: the pretrained network read on the target unseen. "
ARMS = {"_key": 'Arms (legend; three of the six pretrainings, the other three in the companion figure): "all quantum numbers" (charge, spin, colour, baryon number B, lepton number L, ...), "without B, L, '
                'spin" (all quantum numbers but B, L and spin), "PDG id, token" (the PDG id as a learned token). ',
        "_more": 'Arms (legend; three of the six pretrainings, the other three in the companion figure): "without B, L" (all quantum numbers but B and L), "PDG id, linear" (the PDG id through a linear '
                 'encoder), "PDG id + mass, linear" (the PDG id and the mass through a linear encoder). '}
GRP = {"_key": ("qn", "no_BL_spin", "pid"), "_more": ("no_BL", "species", "species_mass")}
NAME = {"qn": "all quantum numbers", "no_BL": "without B, L", "no_BL_spin": "without B, L, spin", "pid": "PDG id, token",
        "species": "PDG id, linear", "species_mass": "PDG id + mass, linear"}
D2 = ("D^2(A, B): the weighted variance, over 20 equal-population bins of each of three observables (sum m_f/sqrt(s), "
      "ln y_min, ln t_min), of the difference of the two profiles of f = ln(|M|^2 s^(n-2)) after their mean offset is removed, "
      "averaged over the observables; P_true is the trained process (any of the 1153 catalogue processes, its validation events) "
      "closest to the target's truth by D^2. With t the truth's profiles, q the prediction's and P_true those of P_true's truth, c = <q - t, P_true - t>/|P_true - t|^2 in that quadratic form = (D^2(pred, true) + "
      "D^2(true, P_true) - D^2(pred, P_true))/(2 D^2(true, P_true)), all on one half of the target's test events: c = 0, the "
      "prediction's error is unrelated to P_true's shape; c = 1, the prediction carries P_true's shape difference in full; c > 1, "
      "it overshoots P_true; c < 0, its error points away from P_true. ")
FAM = {"tth": "t tbar H + X", "multih": "H H + X"}
caps = {}


def fmt(v):
    return f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]" if v else "undefined"


for tag, grp in GRP.items():
    S_ = cr["summary"]
    rd = []
    for fam in ("tth", "multih"):
        u = S_[f"main/{fam}/qn/zs"]["true"]["n_undefined"]
        rd.append(f"{FAM[fam]} ({19 - u} of 19 targets with c defined): " + "; ".join(
            f"{NAME[a]} " + " / ".join(fmt(S_[f'main/{fam}/{a}/{D}']['true']['median']) for D in ("zs", "d10", "d100", "d1000"))
            for a in grp))
    caps["s4b_copy_c" + tag] = (
        "The copy fraction c of the prediction toward the target's closest trained process P_true, the median over the family's "
        "targets where c is defined (bars: its 95% bootstrap interval over targets), against D, the number of training events "
        "of the target (zero shot drawn at the left, at the place of D = 1; the three arms set slightly apart along D so their "
        "bars do not cover each other); left panel the family t tbar H + X (19 held-out targets), right the family H H + X "
        "(19 held-out targets), the counts with c defined given below. " + PRE + ZS + D2 + "c is undefined, and the target left out, where D^2(true, P_true) on either half of the test events is below the truth's own half-to-half "
        "distance plus the spread of the ranking (the median change of D^2 to its 10 closest processes between the two halves of "
        "the test events). " + ARMS[tag] + "Medians at zero shot / D = 10 / 100 / 1000: " + "; ".join(rd) + ".")
rows = [r for r in cr["rows"] if r["call"] == "scr" and r["true"]["c"] is not None and r["m"]]
_drawn = {r["target"] for r in cr["rows"] if r["call"] == "scr"}
zrows = [r for r in cr["rows"] if r["call"] == "main" and r["D"] == "zs" and r["arm"] in ("qn", "pid") and r["target"] in _drawn
         and r["true"]["c"] is not None]
caps["s4b_copy_scratch"] = (
    "The copy fraction c toward the closest trained process P_true against the error m = med|log(|M|^2_pred/|M|^2_true)| "
    "(log the natural logarithm), one point per arm, target and D (D = 10, 100, 1000 training events), on five held-out "
    "targets (g g -> t tbar H, d dbar -> t tbar H, s sbar -> Z H H, d dbar -> W+ W- H H, e-e+ -> nu_e nubar_e H H): of the "
    f"60 possible points, the {len(rows)} where c is defined are drawn, the others left out; bars: |c - c_R2|, c_R2 the same "
    "measure on the other half of the test events. " + D2 + "Arms (legend): \"fine-tuned, all quantum numbers\" and \"fine-tuned, PDG id, "
    "token\", pretrained on the training catalogue and fine-tuned on the target (an 8-trial learning-rate search per target and "
    "D, the best trial by the validation mu-MSE); \"from scratch, all quantum numbers\" and \"from scratch, PDG id, token\", the same "
    "search and events with no pretraining: they never saw P_true, so their c is what the measure gives without any copying; "
    f"\"zero shot, all quantum numbers\" and \"zero shot, PDG id, token\", the two pretrained networks read on the targets "
    f"unseen (10 possible points, {len(zrows)} with c defined, drawn besides the 60). The fine-tuned and from-scratch points "
    "split each target's test events into halves on their own random draw, the zero-shot points on the draw of the family "
    "figures, so a fine-tune's c here differs slightly from its value there. Points are not marked by target or D.")
TH = ("lowest", "middle", "highest")
for tag, grp in GRP.items():
    rd = "; ".join(f"{FAM[fam]} {TH[j]} third: " + ", ".join(
        f"{NAME[a]} " + " / ".join(f"{pc[f'{fam}/{a}/{D}']['median_m'][j]:.3g}" for D in ("zs", "d10", "d100", "d1000")) for a in grp)
        for fam in ("tth", "multih") for j in range(3))
    caps["s4b_thirds" + tag] = (
        "The median over the family's 19 held-out targets of m = med|Delta|, Delta = log(|M|^2_pred/|M|^2_true) (log the "
        "natural logarithm), on the target's test events in each third of the partonic energy sqrt(s_hat) (per target, the edges at the "
        "33rd and 67th percentiles of its test events' sqrt(s_hat), the same for every arm and D), against D, the number of training events of the "
        "target (zero shot at the left); top row the family t tbar H + X, bottom row the family H H + X (19 held-out targets "
        "each), the lowest third left. " + PRE + ZS + ARMS[tag]
        + "Values at zero shot / D = 10 / 100 / 1000: " + rd + ".")
PROC = {"v4_gg_httx": "g g -> t tbar H", "v4_ddx_httx": "d dbar -> t tbar H", "dc_ssx_zhh": "s sbar -> Z H H",
        "v4_ddx_hhwpwm": "d dbar -> W+ W- H H", "v4_epem_hhvevex": "e-e+ -> nu_e nubar_e H H"}
b = json.load(open(os.path.join(EE, "data", "s4b_build.json")))
W = json.load(open(os.path.join(EE, "data", "storyline4b.json")))["whole"]   # step 2's zero shot: [m, MSE] per arm
NM = {"qn_d100": "fine-tuned, D = 100", "qn_d1000": "fine-tuned, D = 1000", "qn_d10": "all quantum numbers",
      "no_BL_spin_d10": "without B, L, spin", "pid_d10": "PDG id, token", "scr_qn_d10": "from scratch, quantum numbers",
      "scr_pid_d10": "from scratch, PDG id"}
SETS = {"qn": ('Arms (legend, all blue, the pretraining with all quantum numbers: charge, spin, colour, baryon number B, lepton '
               'number L, ...): "zero shot" (dotted), the pretrained network on this process unseen; "fine-tuned, D = 100" '
               '(dashed) and "fine-tuned, D = 1000" (solid), fine-tuned with 100 and 1000 of its events. ',
               ("qn_zs", "qn_d100", "qn_d1000")),
        "d10": ('Arms (legend; the heading\'s "D = 10": each fine-tuned with 10 events): "all quantum numbers" (blue), "without '
                'B, L, spin" (green), "PDG id, token" (the PDG id as a learned token; orange, dashed), three of the six '
                'pretrainings. ', ("qn_d10", "no_BL_spin_d10", "pid_d10")),
        "scr": ('Arms (legend; the heading\'s "D = 10": each trained with 10 events): "fine-tuned, all quantum numbers" (blue); '
                '"from scratch, quantum numbers" (grey, dashed) and "from scratch, PDG id" (vermillion, dotted), the same '
                'learning-rate search and events with no pretraining. ', ("qn_d10", "scr_qn_d10", "scr_pid_d10"))}
for t, p in PROC.items():
    for tag, (txt, arms) in SETS.items():
        ms = []
        for a in arms:
            arm, D = a.rsplit("_", 1)
            if D == "zs":
                ms.append(f"zero shot {W[t]['qn'][0]:.3g}")
            else:
                ms.append(f"{NM[a]} {b[next(k for k in b if k.startswith(f's4bft_{arm}_{t}_d{next(k for k, v in K2D.items() if v == D)}_'))]['m']:.3g}")
        caps[f"s4b_delta_{t}_{tag}"] = (
            f"The distribution of Delta = log(|M|^2_pred/|M|^2_true) (log the natural logarithm) over the 10000 test events of {p}, held out of pretraining, "
            "as a density (1/N) dN/dDelta, each arm drawn over the range its events fill (the zero shot binned on its own "
            "range, which holds all its events; the fine-tunes in fixed bins of 0.05 from -2.95 to 2.95, a bin without events drawn "
            "down to the frame). " + PRE + (ZS if tag == "qn" else ". ") + txt
            + "m = med|Delta| per arm: " + "; ".join(ms) + ". Share of each " + ("fine-tuned or from-scratch" if tag == "scr" else "fine-tuned") + " arm's 10000 events below -2.95 / "
            "above +2.95, outside its bins and not drawn: "
            + "; ".join(f"{NM[a]} {OV[f'{t}/{tag}/{a}'][0] / 100:.2g}% / {OV[f'{t}/{tag}/{a}'][1] / 100:.2g}%"
                        for a in arms if not a.endswith("_zs")) + ".")
for tag in GRP:
    caps["s4bft_mse" + tag] = (
        "MSE = <Delta^2>, Delta = log(|M|^2_pred/|M|^2_true) (log the natural logarithm), the mean over the target's 10000 test "
        "events, against D, the number of training events of the target, one panel per target (the panel's label), five of "
        "the 38 held-out targets. " + PRE + ". Beside them the same target trained from scratch "
        "with the same search and events, on the inputs of the all-quantum-numbers pretraining (black filled hexagons, dashed) and "
        "of the PDG-id token pretraining (black open hexagons, dotted, drawn larger). " + ARMS[tag])
import ee_energy as EEN  # noqa: E402
_cells = EEN.region_cells()
_DESC = {"qn": "the pretraining with all quantum numbers (charge, spin, colour, baryon number B, lepton number L, ...)",
         "no_BL": "the pretraining with all quantum numbers but B and L", "no_BL_spin": "the pretraining with all quantum numbers but B, L and spin",
         "pid": "the pretraining with the PDG id as a learned token", "species": "the pretraining with the PDG id through a linear encoder",
         "species_mass": "the pretraining with the PDG id and the mass through a linear encoder"}
for _cell in sorted(_cells):
    _arm, _t, _D = __import__("s4b_copy").parse(_cell)
    _tag = _cell[len("s4bft_"):]
    _v = _cells[_cell]
    _rd = []
    for _E in ("1000", "3000"):
        _o = _v[_E]["obs"]["fwd_nu"]
        _g = [x["med"] - y["med"] for x, y in zip(_o["dsigma"], _o["own"]) if min(x["n"], y["n"]) >= EEN.NMIN_FIG]
        _rd.append(f"at {_E} GeV the own pool holds {_v[_E]['own_n']} events, the MadEvent sample "
                   f"{sum(x['n'] for x in _o['dsigma'])}, of which {sum(x['n'] for x, y in zip(_o['dsigma'], _o['own']) if y['n'] < EEN.NMIN_FIG)} "
                   f"fall in bins where the own pool has fewer than {EEN.NMIN_FIG} events"
                   + (f"; in the {len(_g)} bin{'s' * (len(_g) != 1)} where both samples hold at least {EEN.NMIN_FIG} events, the MadEvent median minus the own "
                      f"pool's: {', '.join(f'{g:.2f}' for g in _g)}" if _g else f"; no bin holds {EEN.NMIN_FIG} events of both samples"))
    _how = (f"trained from scratch, with no pretraining, on D = {_D[1:]} of its events, on the inputs of "
            + ("all quantum numbers" if _arm == "scr_qn" else "the PDG id as a token") if _arm.startswith("scr")
            else f"fine-tuned from {_DESC[_arm]} on D = {_D[1:]} of its events")
    caps["ee_region_fwd_nu_" + _tag] = (
        f"e-e+ -> nu_e nubar_e H H, held out of pretraining, {_how} (an 8-trial learning-rate "
        "search, the best trial and checkpoint by the validation mu-MSE). Two event samples are read: MadEvent unweighted "
        "events (distributed as |M|^2, hence forward neutrinos) generated at the fixed collider energy sqrt(s) of the column (1000 or 3000 GeV), and the events of the "
        "target's own test pool, drawn by the same sampler as its training events over 250 to 6000 GeV, that fall in the "
        "log-spaced sqrt(s) bin (about +-12% wide) holding that energy. x: 1 - |cos theta_nu|, theta_nu the angle to the beam "
        "of the more forward of the two neutrinos, in log bins of half a decade. Top: the median of "
        "log(|M|^2_pred/|M|^2_true) (log the natural logarithm) over each sample's events in the bin, drawn where the bin "
        f"holds at least {EEN.NMIN_FIG} of them; one y range over the 18 fine-tuned figures of this read (6 pretrainings x "
        "D = 10, 100, 1000), another over the 6 from-scratch ones. Bottom: each sample's share of its "
        "events in the bin (data only, the same at every D). Counts: " + "; ".join(_rd) + ".")
_bc = json.load(open(os.path.join(EE, "data", "s4b_blowup_curves.json")))
caps["s4b_blowup_curves"] = (
    "Top row: V(s) over its minimum over the whole run, V the validation mu-MSE (the mean squared error of the predicted mean on the target's validation events, at each of "
    "about 100 evaluations) and s the training step; bottom row: L(s) over its running minimum (its minimum over steps up to s, the ratio the rule reads), L = exp(2 NLL) of the training loss defined below; "
    "the two rows divide by different minima; both against s/T, T the run's length, for the 714 fine-tuned "
    "and from-scratch best trials (6 pretrainings x 38 held-out targets x D = 10, 100, 1000 training events of the target, "
    "the six pretrainings: all quantum numbers; all but B and L; all but B, L and spin; the PDG id as a token; the PDG id "
    "through a linear encoder; the PDG id and mass through it; plus training from scratch on the inputs of all quantum "
    "numbers and of the PDG-id token, on 5 targets), one column per D, fine-tunes and from-scratch runs pooled (no "
    "from-scratch run blew up); lines: the median over cells, bars: their 16-84% range. "
    "A cell 'blew up' when its validation mu-MSE and its training loss (the per-batch Gaussian negative log-likelihood, "
    "its median per validation interval, as exp(2 NLL), an estimate of its MSE) both rise more than 5x over their running minima at one evaluation and the "
    "best validation mu-MSE after it stays above the minimum before it; 'clean' otherwise (a cell's own rise passes 5x; the median over cells can stay below it, as at D = 10). Cells per panel, blew up / clean: " + "; ".join(
        f"D = {D[1:]}: {_bc[D + '/blew up']['n']} / {_bc[D + '/clean']['n']}" for D in ("d10", "d100", "d1000"))
    + ". Median over cells of the step of the learning-rate peak over T: " + ", ".join(
        f"{_bc[D + '/clean']['lr_peak_over_T']:.2f}" for D in ("d10", "d100", "d1000"))
    + "; of the best checkpoint (the lowest validation mu-MSE, the model read) over T, blew up / clean: " + "; ".join(
        f"{_bc[D + '/blew up']['best_over_T']:.2f} / {_bc[D + '/clean']['best_over_T']:.2f}" for D in ("d10", "d100", "d1000"))
    + "; final over minimum, blew up / clean: " + "; ".join(
        f"{_bc[D + '/blew up']['end_over_min']:.0f} / {_bc[D + '/clean']['end_over_min']:.1f}" for D in ("d10", "d100", "d1000")) + ".")
for _fam in ("tth", "multih"):
    for _D in ("d1000", "d10"):
        caps[f"s4b_copy_profiles_{_fam}_{_D}"] = (
            f"The 19 held-out targets of the family {FAM[_fam]}, one panel each, and the kinematic profile of each beside "
            "its closest trained process. In each panel: the mean of f = ln(|M|^2 s^(n-2)) (n final-state particles) in "
            "bins of one observable x (of sum m_f/sqrt(s), ln y_min with y_min the smallest final-pair 2 p_i.p_j/s, and "
            "ln t_min with t_min the smallest beam-final 2 p_a.p_i/s, the one along which the truth and P_true differ most), "
            "each curve's mean over the target's test events removed so shapes along x are compared, on the target's "
            "test events (bins holding fewer than 10 of them left out). Curves (legend): the truth; P_true, the trained process "
            "closest to the target's truth by D^2 (the variance of the difference of two such profiles, averaged over the "
            "three observables; any trained process, tree or one-loop, '(1-loop)' in its name), its events reweighted so that "
            "within each bin their x follows the target's, named in the panel as 'closest'; P_pred, the trained process "
            "closest by D^2 to the zero-shot prediction, drawn and named 'zero shot's' only where it is not P_true (it is "
            "closest to the prediction by construction, so the copy signal is the prediction following P_true); the pretraining with all quantum numbers (charge, spin, colour, baryon number B, lepton "
            "number L, ...) read on the target unseen (zero shot), and fine-tuned on it with D = "
            f"{_D[1:]} of its events (an 8-trial learning-rate search, the best trial and checkpoint by the validation "
            "mu-MSE). Panels in alphabetical order of the initial state. A prediction that copies its closest trained process "
            "follows the P_true curve, not the truth.")
# step 11b: the from-scratch band on the c figures, and D918's read on the fine-tunes (s4b_copy_read.py sets_fig)
PN = {"v4_gg_httx": "g g -> t tbar H", "v4_ddx_httx": "d dbar -> t tbar H", "dc_ssx_zhh": "s sbar -> Z H H",
      "v4_ddx_hhwpwm": "d dbar -> W+ W- H H", "v4_epem_hhvevex": "e-e+ -> nu_e nubar_e H H"}
_scr = [r for r in cr["rows"] if r["call"] == "scr" and r["arm"] in ("scr_qn", "scr_pid")]
_def = {f: sorted({PN[r["target"]] for r in _scr if r["family"] == f and r["true"]["c"] is not None}) for f in FAM}
_all = {f: sorted({PN[r["target"]] for r in _scr if r["family"] == f}) for f in FAM}
SCR = ('the two from-scratch arms (all quantum numbers and PDG id, token: the same learning-rate search and the same target events, '
       'no pretraining, so no trained process to copy), at D = 10, 100, 1000, on the drawn targets of the family, each target\'s test '
       'events split into halves on their own random draw')
BAND_C = (' Grey band ("from scratch, lowest to highest"): the lowest to the highest c of ' + SCR + ' where c is defined ('
          + "; ".join(f"{FAM[f]}: {', '.join(_def[f])}" for f in FAM) + '): the value c takes with nothing to copy. The band spans single-target values, the points medians over targets; '
          'networks trained from scratch have no zero shot.')
for tag in GRP:
    caps["s4b_copy_c" + tag] += BAND_C
sd = json.load(open(os.path.join(EE, "data", "s4b_copy_sets.json")))
_defS = {f: sorted({PN[r["target"]] for r in sd["rows"] if r["call"] == "scr" and r["arm"] in ("scr_qn", "scr_pid")
                    and r["family"] == f and r["c_S"] is not None}) for f in FAM}
SETS = ("Sets (D918): S_true is the set of trained processes whose D^2 to the target's truth lies within the truth's own "
        "half-to-half spread of the closest one's; S_pred the same for the prediction. ")
for tag, grp in GRP.items():
    caps["s4b_copy_sets" + tag] = (
        "Four shares of a family's 19 held-out targets against D, the number of the target's training events (zero shot drawn at the "
        "left, at the place of D = 1; the arms set slightly apart along D). The first three rows are the set read (D918), its three "
        "outcomes, which add up to 1: first row, the share whose prediction is nearer its own closest (the trained process closest to the prediction) "
        "trained process than its own truth by more than the truth's half-to-half spread (\"nearer pretraining\"); second row, the "
        "share between the two (\"in between\", undecided); third row, the share whose prediction is at least as near its own truth as "
        "its closest trained process (\"nearer own truth\"); fourth row, the share whose S_pred and S_true share a process "
        "(\"sets overlap\"). Open rings (\"verdict: copies\", first row): the cells the set read calls a copier, by the rule of the "
        "zero-shot read on the whole catalogue: over the targets where the truth's other half is defined, more targets nearer "
        "pretraining than nearer own truth, and more than the truth's other half. Left the family t tbar H + X, right H H + X. " + SETS + D2.split(" With t the")[0] + " "
        + PRE + ZS + ARMS[tag] + '"sets shared by chance": the overlap share expected when each prediction set is compared with the '
        "truth sets of the family's other targets, the median over the three drawn pretrainings, bars to their range. "
        "\"truth's other half, nearer pretraining\" (first row): the share of targets whose truth on one half of the test events, read as "
        "a prediction of the other half, is nearer pretraining, the same at every D (targets where it is defined: "
        + "; ".join(f"{FAM[f]} {sd['summary'][f'main/{f}/qn/zs']['null_defined']} of 19" for f in FAM) + "). Grey band (\"from "
        "scratch, lowest to highest\"): the lowest to the highest share of " + SCR + " ("
        + "; ".join(f"{FAM[f]}: {', '.join(_all[f])}" for f in FAM) + "); a share over two or three targets takes only the values 0, 1/3, 1/2, 2/3 or 1. "
        "The band runs between the two input arms, the points are shares over 19 targets; networks trained from scratch have no zero shot. "
        "The band is what the outcomes give with nothing to copy: at D = 10 the from-scratch networks are also nearer pretraining, so a "
        "pretraining's share there is read against it. The fourth row answers the overlap question of the set read: a prediction set "
        "that shares a process with the truth's set lands near the same trained processes as its truth; far above chance, it is a "
        "match, not a copy, and for a fine-tune it means matching the truth.")
    caps["s4b_copy_cS" + tag] = (
        "The pooled copy fraction c_S of the prediction toward the truth's set S_true against D, the number of the target's training "
        "events (zero shot drawn at the left, at the place of D = 1; the arms set slightly apart along D): the median over the family's "
        "held-out targets where c_S is defined (counts at the end), bars its 95% bootstrap interval over targets; left the family t tbar H + X, right H H + X. "
        + SETS + D2 + "c_S = sum_P <q - t, P - t> / sum_P |P - t|^2 over the members P of S_true where c(P) is defined (not within "
        "the truth's noise), a projection of the prediction's error on the set's directions pooled over the set; undefined where no "
        "member is. " + PRE + ZS + ARMS[tag] + "Grey band (\"from scratch, lowest to highest\"): the lowest to the highest c_S of "
        + SCR + " where c_S is defined (" + "; ".join(f"{FAM[f]}: {', '.join(_defS[f])}" for f in FAM) + "). The band spans single-target values, the points medians over targets; networks trained from "
        "scratch have no zero shot. Targets with c_S defined: " + "; ".join(f"{FAM[f]} {sd['summary'][f'main/{f}/qn/zs']['n_c_S']} of 19" for f in FAM) + ".")
# step 11b (2): the copy test on the dsigma distributions (s4b_copy_read.py ds_fig)
dsr = json.load(open(os.path.join(EE, "data", "s4b_copy_dsigma.json")))
_nev = json.load(open(os.path.join(EE, "data", "s4b_copy_dsigma_nb.json")))["v4_ddx_hhwpwm"]["n_events"]
DSE = (f"The {_nev} unweighted MadEvent events of d dbar -> W+ W- H H at a 13 TeV proton-proton collider (one event, one unit of dsigma; "
       "the truth). Each trained process N with the same final state is put on these events with weight |M_N|^2/|M_true|^2 (both "
       "from the same matrix-element code, the leg of each incoming fermion on the incoming fermion of the same sign), its histogram "
       "scaled to the truth's number of events: what the distributions would be if the prediction were N's. ")
_res = {n: sum(1 for o in dsr.values() if o.get("N") == n and o.get("resolved")) for n in ("v4_uux_hhwpwm", "v4_bbx_hhwpwm", "v4_epem_hhwpwm")}
NN = {"v4_uux_hhwpwm": "u ubar", "v4_bbx_hhwpwm": "b bbar"}
OBSN = {"shat": "sqrt(s_hat), the mass of the incoming parton pair", "msys": "m_HH, the mass of the Higgs pair",
        "pt_hh": "pT_HH, the transverse momentum of the Higgs pair", "y_hh": "y_HH, the rapidity of the Higgs pair in the partonic rest frame"}
PRED = {"": ("\"zero shot, all quantum numbers\", the pretraining with all quantum numbers (charge, spin, colour, baryon number "
              "B, lepton number L, ...) read on the target unseen"),
        **{f"_d{D}": (f"\"all quantum numbers, D = {D}\", the pretraining with all quantum numbers (charge, spin, colour, baryon "
                      f"number B, lepton number L, ...) fine-tuned on the target with D = {D} of its events (an 8-trial learning-rate "
                      "search, the best trial and checkpoint by the validation mu-MSE)") for D in (10, 100, 1000)}}
for (x, nm), (st, pr) in ((a, b) for a in OBSN.items() for b in PRED.items()):
    caps["s4b_copy_ds_" + x + st] = (
        f"Events per bin against {nm}, ratio N_ev/N_ev,true to the truth below (one of four observables drawn: sqrt(s_hat), m_HH, pT_HH, y_HH). " + DSE + "Lines (legend): truth; " + pr + ", "
        "events weighted |M|^2_pred/|M|^2_true and not normalised (a wrong rate would show); \"u ubar -> W+ W- H H at these events\" and \"b bbar -> W+ W- H H at these events\", "
        "the two trained neighbours whose distributions differ from the truth's by more than the truth's two halves differ from each "
        "other, on " + " and ".join(f"{_res[n]} ({NN[n]})" for n in ("v4_uux_hhwpwm", "v4_bbx_hhwpwm")) + " of the four observables "
        f"(e+ e- -> W+ W- H H, the third, on {_res['v4_epem_hhwpwm']}, and is not drawn). Bins as in the zero-shot distributions of this target, "
        "neighbouring bins merged where the truth has few events, so the bins differ in width.")
_cs = {n: [o for o in dsr.values() if o.get("N") == n and o.get("c")] for n in ("v4_uux_hhwpwm", "v4_bbx_hhwpwm")}
caps["s4b_copy_ds_c"] = (
    "The copy fraction on the dsigma distributions, c_dsigma = <q - t, N - t>/|N - t|^2, against D, the number of training events of "
    "the target d dbar -> W+ W- H H (zero shot drawn at the left, at the place of D = 1; the two lines set slightly apart along D). "
    "t, q and N are the logarithms of the normalised histograms of the truth, of the prediction (events weighted |M|^2_pred/|M|^2_true) "
    "and of the neighbour N at the target's events, over the bins where the truth has at least 10 events; c_dsigma = 0, the "
    "prediction's error is unrelated to N's difference; c_dsigma = 1, the prediction is N's distribution; the inner product the plain "
    "sum over those bins (the bin rule of the profiles). The zero shot already lies on the truth within its statistical spread "
    "(its distance from the truth below the distance between the truth's two halves), so a copy would show as c_dsigma near 1. " + DSE + "Points: the median "
    "over the observables (sqrt(s_hat), m_HH, pT_HH, y_HH) where ||N - t|| exceeds the truth's half-to-half distance (u ubar -> W+ W- H H: "
    f"{len(_cs['v4_uux_hhwpwm'])} of 4; b bbar -> W+ W- H H: {len(_cs['v4_bbx_hhwpwm'])} of 4), bars their range. The prediction: the "
    "pretraining with all quantum numbers (charge, spin, colour, baryon number B, lepton number L, ...) read on the target unseen "
    "(zero shot) and fine-tuned on it with D of its events (an 8-trial learning-rate search per D, the best trial and checkpoint by "
    "the validation mu-MSE).")
caps["s4b_copy_cos"] = (
    "Whether the prediction's error points toward the truth's set S_true more than toward other trained processes: the cosine "
    "<q - t, P - t>/(|q - t| |P - t|) in the inner product of D^2, per target the median over P in S_true (\"P in S_true\") and over "
    "the trained processes outside it whose events cover the target's bins (\"P not in S_true\"), then the median over the family's "
    "19 targets, bars its 95% bootstrap interval over targets, against D (zero shot drawn at the left, at the place of D = 1; the two "
    "set slightly apart along D); left t tbar H + X, right H H + X. " + SETS + D2 + PRE + ZS.strip() + " The pretraining with all "
    "quantum numbers (charge, spin, colour, baryon number B, lepton number L, ...) only.")
open(os.path.join(HERE, "s11_caps.json"), "w").write(json.dumps(caps, indent=1))
bad = 0
for k, c in caps.items():
    r = subprocess.run([sys.executable, os.path.join(FA, "tools", "check_caption.py"), os.path.join(EE, "figs", k + ".png"), c],
                       capture_output=True, text=True)
    if r.returncode:
        bad += 1
        print(k, r.stdout[-600:], r.stderr[-300:])
print(f"{len(caps) - bad}/{len(caps)} OK")
