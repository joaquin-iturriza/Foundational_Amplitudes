"""Captions of the step 11 figures (copy fraction, fine-tuned delta densities, per-third errors, MSE against D), numbers
from data/s4b_copy_read.json and data/s4b_partc.json. Run: python analysis/extrap_explain/captions/mk_s11.py (writes
s11_caps.json beside it; checks each caption with tools/check_caption.py)"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
EE = os.path.dirname(HERE)
FA = os.path.dirname(os.path.dirname(EE))
sys.path[:0] = [FA, EE]
import storyline4b as S  # noqa: E402

cr = json.load(open(os.path.join(EE, "data", "s4b_copy_read.json")))
pc = json.load(open(os.path.join(EE, "data", "s4b_partc.json")))["thirds"]
PRE = ("Six pretrainings on the same training catalogue of tree and one-loop processes (one run each, same model, data and seed) "
       "differ only in how each particle is described to the network; each is fine-tuned on one held-out target process with D "
       "of its events (an 8-trial learning-rate search per target and D, the best trial by validation loss, its model after the "
       "uncertainty fit) and scored on that target's 10000 test events; zero shot: the pretrained network read on the target unseen. ")
ARMS = {"_key": 'Arms (legend): "all quantum numbers" (charge, spin, colour, baryon number B, lepton number L, ...), "without B, L, '
                'spin" (all quantum numbers but B, L and spin), "PDG id, token" (the PDG id as a learned token). ',
        "_more": 'Arms (legend): "without B, L" (all quantum numbers but B and L), "PDG id, linear" (the PDG id through a linear '
                 'encoder), "PDG id + mass, linear" (the PDG id and the mass through a linear encoder). '}
GRP = {"_key": ("qn", "no_BL_spin", "pid"), "_more": ("no_BL", "species", "species_mass")}
NAME = {"qn": "all quantum numbers", "no_BL": "without B, L", "no_BL_spin": "without B, L, spin", "pid": "PDG id, token",
        "species": "PDG id, linear", "species_mass": "PDG id + mass, linear"}
D2 = ("D^2(A, B): the weighted variance, over 20 equal-population bins of each of three observables (sum m_f/sqrt(s), "
      "ln y_min, ln t_min), of the difference of the two profiles of f = ln(|M|^2 s^(n-2)) after their mean offset is removed, "
      "averaged over the observables; P_true is the trained process (any of the 1153 catalogue processes, its validation events) "
      "closest to the target's truth by D^2. c = <q - t, P_true - t>/|P_true - t|^2 in that quadratic form = (D^2(pred, true) + "
      "D^2(true, P_true) - D^2(pred, P_true))/(2 D^2(true, P_true)), all on one half of the target's test events: c = 0, the "
      "prediction's error is unrelated to P_true's shape; c = 1, the prediction carries P_true's shape difference in full. ")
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
        "of the target (zero shot at the left); left panel the 19 held-out t tbar H + X targets, right the 19 H H + X targets. "
        + PRE + D2 + "c is undefined, and the target left out, where D^2(true, P_true) is below the truth's own half-to-half "
        "distance plus the spread of the ranking. " + ARMS[tag] + "Medians at zero shot / D = 10 / 100 / 1000: " + "; ".join(rd) + ".")
rows = [r for r in cr["rows"] if r["call"] == "scr" and r["true"]["c"] is not None and r["m"]]
caps["s4b_copy_scratch"] = (
    "The copy fraction c toward the closest trained process P_true against the error m = med|log(|M|^2_pred/|M|^2_true)| "
    "(log the natural logarithm), one point per target and D (D = 10, 100, 1000 training events), on the five drawn held-out "
    "targets (g g -> t tbar H, d dbar -> t tbar H, s sbar -> Z H H, d dbar -> W+ W- H H, e-e+ -> nu_e nubar_e H H) where c "
    f"is defined ({len(rows)} points). " + D2 + "Arms (legend): \"fine-tuned, all quantum numbers\" and \"fine-tuned, PDG id, "
    "token\", pretrained on the training catalogue and fine-tuned on the target (an 8-trial learning-rate search per target and "
    "D, the best trial by validation loss); \"from scratch, all quantum numbers\" and \"from scratch, PDG id, token\", the same "
    "search and events with no pretraining: they never saw P_true, so their c is what the measure gives without any copying. "
    "This figure's targets are split into halves on their own draw, so its c of the fine-tunes differs from the family figures'.")
TH = ("lowest", "middle", "highest")
for tag, grp in GRP.items():
    rd = "; ".join(f"{FAM[fam]} {TH[j]} third: " + ", ".join(
        f"{NAME[a]} " + " / ".join(f"{pc[f'{fam}/{a}/{D}']['median_m'][j]:.3g}" for D in ("zs", "d10", "d100", "d1000")) for a in grp)
        for fam in ("tth", "multih") for j in range(3))
    caps["s4b_thirds" + tag] = (
        "The median over the family's 19 held-out targets of m = med|Delta|, Delta = log(|M|^2_pred/|M|^2_true) (log the "
        "natural logarithm), on the target's test events in each third of the partonic energy sqrt(s_hat) (the thirds of step "
        "2's zero-shot read, each holding a third of the target's events), against D, the number of training events of the "
        "target (zero shot at the left); top row t tbar H + X, bottom row H H + X, the lowest third left. " + PRE + ARMS[tag]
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
                ms.append(f"{NM[a]} {b[next(k for k in b if k.startswith(f's4bft_{arm}_{t}_d{dict(d10=2, d100=4, d1000=6)[D]}_'))]['m']:.3g}")
        caps[f"s4b_delta_{t}_{tag}"] = (
            f"The distribution of Delta = ln(|M|^2_pred/|M|^2_true) over the 10000 test events of {p}, held out of pretraining, "
            "as a density (1/N) dN/dDelta (the zero shot binned on its own range, the fine-tunes in bins of 0.05 over -3 to 3, "
            "which hold all their events; a bin without events is drawn a decade below the arm's smallest filled bin). "
            + PRE + txt + "m = med|Delta| per arm: " + "; ".join(ms) + ".")
for tag in GRP:
    caps["s4bft_mse" + tag] = (
        "MSE = <Delta^2>, Delta = log(|M|^2_pred/|M|^2_true) (log the natural logarithm), the mean over the target's 10000 test "
        "events, against D, the number of training events of the target, one panel per target (the panel's label), the five "
        "of the 38 held-out targets whose distributions are drawn. " + PRE + "Beside them the same target trained from scratch "
        "with the same search and events, on the inputs of the quantum-number pretrainings (black filled hexagons, dashed) and "
        "of the PDG-id token pretraining (black open hexagons, dotted, drawn larger). " + ARMS[tag])
open(os.path.join(HERE, "s11_caps.json"), "w").write(json.dumps(caps, indent=1))
bad = 0
for k, c in caps.items():
    r = subprocess.run([sys.executable, os.path.join(FA, "tools", "check_caption.py"), os.path.join(EE, "figs", k + ".png"), c],
                       capture_output=True, text=True)
    if r.returncode:
        bad += 1
        print(k, r.stdout[-600:], r.stderr[-300:])
print(f"{len(caps) - bad}/{len(caps)} OK")
