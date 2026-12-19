#!/usr/bin/env python3
"""extrap_explain steps 9-10 (storyline 4b, fine-tuned half): readout of the 714 s4bft_ sweeps' best trials (design
2026-12-14, plan.yaml extrap_explain step 9 'measure'/'outcome'; step 10 extends part (a) to every probe of step 2's
two families, 19 + 19 targets, so its resolution is counted in targets).

m per cell = median |ln|M|^2_pred - ln|M|^2_true| on the target's 1e4 test events (D636) at the sweep's best trial
(lowest val_loss_no_reg) after its sigma stage, read on its site by storyline4b.py ft_remote
(data/s4bft_m_ccin2p3.json, data/s4bft_m_jeanzay.json).
(a) per family (19 targets) and comparison (ablation_read.COMPARE on these six arms, and the best pID-side arm against
    the best QN-side arm, each side's best the arm of lowest median log10 m on these data): per target the mean over its
    three D cells of log10(m_a/m_b) (= log10 of the ratio of the arms' geometric means over D), D = the median over
    targets with ablation_read.compare's paired bootstrap 95% over targets (storyline4b.analyse_family, step 2's own
    rule); WORSE / BETTER when the interval lies wholly beyond step 2's family band (0.090, the pretrainings' seed-pair
    spread, ablation_read.bands), else LEVEL (design step 10 v2, plan.yaml extrap_explain 2026-12-14T18:06). Per D the
    same on that D's cells, descriptive.
(b) on the five drawn targets: data saving of each fine-tune against its own side's scratch arm, D_scratch/D, where
    the scratch curve (log m against log D, linear between D = 10, 100, 1000) reaches the fine-tune's m; a lower bound
    > 1000/D when scratch at 1000 is still above it; a saving is called only where m_scratch/m_ft > 1.44 at that D,
    'worse' where m_scratch/m_ft < 1/1.44 (the fine-tune worse than scratch), 'same' between.

    python analysis/extrap_explain/s4bft_read.py          # -> data/s4bft_read.json, figs/s4bft_*
    python analysis/extrap_explain/s4bft_read.py selftest
"""
import json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import storyline4b as S  # noqa: E402

A = S.A
DATA = os.path.join(HERE, "data")
DS = (10, 100, 1000)
K2D = {"2": 10, "4": 100, "6": 1000}
SEED_FT = 1.44   # (b): the largest measured single-cell fine-tune seed band (results.tex par:uuddg-split, l.11810)
NAME = re.compile(r"s4bft_(.+?)_((?:v4|dc)_.+)_d(\d)_t\d+$")
QN_SIDE, PID_SIDE = ("qn", "no_BL", "no_BL_spin"), ("pid", "species", "species_mass")
SCRATCH = {"scr_qn": QN_SIDE, "scr_pid": PID_SIDE}
ARMN = {"qn": "all quantum numbers", "no_BL": "without B, L", "no_BL_spin": "without B, L, spin", "pid": "PDG id, token",
        "species": "PDG id, linear", "species_mass": "PDG id + mass, linear"}
TEXP = {"v4_gg_httx": "g g -> t tbar H", "v4_ddx_httx": "d dbar -> t tbar H", "dc_ssx_zhh": "s sbar -> Z H H",
        "v4_ddx_hhwpwm": "d dbar -> W+ W- H H", "v4_epem_hhvevex": "e-e+ -> nu_e nubar_e H H"}
TEX = {"v4_gg_httx": r"$gg\to t\bar tH$", "v4_ddx_httx": r"$d\bar d\to t\bar tH$", "dc_ssx_zhh": r"$s\bar s\to ZHH$",
       "v4_ddx_hhwpwm": r"$d\bar d\to W^+W^-HH$", "v4_epem_hhvevex": r"$e^-e^+\to\nu_e\bar\nu_e HH$"}


def load():
    """{arm: {target: {D: m}}} from both sites' reads; every cell of data/s4bft_cells.json must be read"""
    cells = json.load(open(S.FT_CELLS))
    m = {}
    for site in ("ccin2p3", "jeanzay"):
        m.update(json.load(open(os.path.join(DATA, f"s4bft_m_{site}.json"))))
    miss = sorted(set(cells) - set(m)) + sorted(k for k, v in m.items() if "m" not in v)
    assert not miss, f"cells without m: {miss[:5]} ({len(miss)})"
    out, mse, sha = {}, {}, {}
    for k, v in m.items():
        arm, tgt, d = NAME.match(k).groups()
        out.setdefault(arm, {}).setdefault(tgt, {})[K2D[d]] = v["m"]
        mse.setdefault(arm, {}).setdefault(tgt, {})[K2D[d]] = v["mse"]
        sha.setdefault((tgt, d), set()).add(v["pool_row_sha"])
    # every comparison pairs cells of one (target, D): the same test rows in the same order across its arms (the rows
    # differ between D, so a curve across D is not paired event by event)
    bad = {t: len(s) for t, s in sha.items() if len(s) != 1}
    assert not bad, f"cells of one (target, D) read on different test rows: {bad}"
    return out, mse, rows_check(cells)


def rows_check(cells):
    """data/s4bft_rows_<site>.json (storyline4b.py ft_remote at f080d1257): every cell's test rows as a set equal
    across the three D of its target and to step 2's zero-shot read of that target; each cell's best checkpoint step
    against its T(D) (design step 10 v2: best_step > 0.9 T marks T(D) short). -> {cell: {best_step, T, short}}"""
    r = {}
    for site in ("ccin2p3", "jeanzay"):
        r.update(json.load(open(os.path.join(DATA, f"s4bft_rows_{site}.json"))))
    s2 = r.pop("step2_rows")
    assert all(len(v) == 40 for v in s2.values()), {t: v for t, v in s2.items() if len(v) != 40}   # a sha, not "N reads"
    miss = sorted(set(cells) - set(r))
    assert not miss, f"cells without a rows read: {miss[:5]} ({len(miss)})"
    bad = [k for k in cells if r[k]["pool_row_set_sha"] != s2[NAME.match(k).group(2)]]
    assert not bad, f"cells scored on other test events than step 2's zero-shot read: {bad[:5]} ({len(bad)})"
    one = [k for k in cells if not r[k].get("n_result_json") or r[k].get("best_step") is None]
    assert not one, f"cells without a result json with best_step: {one[:5]} ({len(one)})"
    out = {}
    for k in cells:
        T = int(re.search(r"_t(\d+)$", k).group(1))
        # n_result_json 2: the best trial was run twice (a resubmission); best_step is the one ft_remote read last
        out[k] = {"best_step": r[k]["best_step"], "T": T, "short": r[k]["best_step"] > 0.9 * T,
                  "n_result_json": r[k]["n_result_json"]}
    return out


def saving(ms, mf, d):
    """D_scratch/D for a fine-tune of m mf at d against scratch {D: m}: ('=', f), ('>', f) a lower bound, ('<', f) an
    upper bound (scratch at 10 already below mf); ('worse', m_scr/m_ft) when the fine-tune is worse than scratch at d
    beyond the band; None when m_scratch/m_ft at d is within the band"""
    r = ms[d] / mf
    if r < 1 / SEED_FT:
        return ("worse", float(r))
    if r <= SEED_FT:
        return None
    if mf < ms[DS[-1]]:
        return (">", DS[-1] / d)
    if mf > ms[DS[0]]:
        return ("<", DS[0] / d)
    y, lm = np.log10(mf), [np.log10(ms[x]) for x in DS]
    for (x0, y0), (x1, y1) in zip(zip(DS, lm), zip(DS[1:], lm[1:])):   # the first segment that crosses mf
        if min(y0, y1) <= y <= max(y0, y1) and y0 != y1:
            return ("=", float(10 ** (np.log10(x0) + (y - y0) / (y1 - y0) * (np.log10(x1) - np.log10(x0))) / d))
    return ("=", float(DS[int(np.argmin([abs(v - y) for v in lm]))] / d))   # a flat segment at mf


def geo(x):
    return float(10 ** np.mean(np.log10(x)))


def analyse(m, mse, fam_of, bands, steps=None, rng=None):
    """bands: {family: step 2's band}; (a) per family storyline4b.analyse_family on each target's geometric mean over D"""
    rng = rng or np.random.default_rng(42)
    res = {"a": {}, "b": {}}
    for f in ("tth", "multih"):
        tg = sorted(t for t in m["qn"] if fam_of.get(t) == f)
        assert all(set(m[a]) >= set(tg) and all(set(m[a][t]) == set(DS) for t in tg) for a in QN_SIDE + PID_SIDE), f
        g = {a: {t: [geo([m[a][t][d] for d in DS]), geo([mse[a][t][d] for d in DS])] for t in tg} for a in QN_SIDE + PID_SIDE}
        r = res["a"][f] = S.analyse_family(g, bands[f], rng)
        r["targets"] = tg
        r["per_D"] = {str(d): S.analyse_family({a: {t: [m[a][t][d], mse[a][t][d]] for t in tg} for a in g}, bands[f], rng)
                      for d in DS}
    for t in sorted(m["scr_qn"]):
        res["b"][t] = {}
        for s, side in SCRATCH.items():
            for a in side:
                res["b"][t][a] = {str(d): {"m_ft": m[a][t][d], "m_scr": m[s][t][d], "ratio": m[s][t][d] / m[a][t][d],
                                           "saving": saving(m[s][t], m[a][t][d], d),
                                           "T_short": [c for c in (cell(a, t, d), cell(s, t, d)) if steps and steps[c]["short"]]}
                                  for d in DS}
    if steps:
        res["best_step_over_T"] = {k: v["best_step"] / v["T"] for k, v in sorted(steps.items())}
        res["T_short"] = sorted(k for k, v in steps.items() if v["short"])
        res["two_result_jsons"] = sorted(k for k, v in steps.items() if v.get("n_result_json", 1) > 1)
    return res


def cell(arm, t, d):
    return f"s4bft_{arm}_{t}_d{ {10: 2, 100: 4, 1000: 6}[d]}_t{ {10: 800, 100: 7680, 1000: 8500}[d]}"


COMPS = ("no_BL/qn", "no_BL_spin/qn", "no_BL_spin/no_BL", "pid/qn", "species/pid", "species_mass/pid",
         "species_mass/species", "pid_best/qn_best")


def untrained(r):
    """a t t~ H row with a PDG-id linear arm: those parents never trained the 172.5 GeV top's input column (design
    step 10 v2: no retrain, read apart)"""
    return r["family"] == "tth" and bool({r["a"], r["b"]} & {"species", "species_mass"})


def comp_rows(res):
    """(a)'s rows: per family (best to worst by the all-QN median) the comparisons in COMPS order"""
    order = sorted(res["a"], key=lambda f: res["a"][f]["median_m"]["qn"])
    out = []
    for f in order:
        r = res["a"][f]
        for k in COMPS:
            a, b = (r["best"]["pid"], r["best"]["qn"]) if k == "pid_best/qn_best" else k.split("/")
            out.append({"family": f, "key": k, "a": a, "b": b, **r[k]})
    return out


def draw(m, res, zs, mse=None):
    from tools.plot import draw as pdraw
    from interp_read import YL
    figs = os.path.join(HERE, "figs")
    st = {a: dict(A.ARMS[a]) for a in QN_SIDE + PID_SIDE}
    st["no_BL"]["line"] = "--"; st["species_mass"]["color"] = "grey"   # as storyline4b's figures (cold reads 2026-12-14/15)
    order = sorted(res["a"], key=lambda f: res["a"][f]["median_m"]["qn"])   # best to worst
    groups, recs = [], []
    for f in order:
        tg = res["a"][f]["targets"]
        for d in (0,) + DS:   # 0: zero shot, step 2's read of the same parents on the same test events
            groups.append(f"{S.FAMILIES[f]}, " + ("zero shot" if d == 0 else f"$D={d}$"))
            recs += [{"arm": a, "group": len(groups) - 1, "y": (zs[f][a][t][0] if d == 0 else m[a][t][d])} for a in st for t in tg]
    for tag, grp in S.ARM_SPLIT.items():
        pdraw({"kind": "box", "out": f"{figs}/s4bft_box{tag}", "records": [r for r in recs if r["arm"] in grp],
               "arms": {a: st[a] for a in grp}, "groups": groups, "xscale": "log", "xlabel": YL,
               "legend": "upper right", "row_in": 0.45})
    # (a): one point per comparison and family, its 95% interval over targets, step 2's band shaded
    fam_st = {"tth": {"label": S.FAMILIES["tth"], "color": "blue", "marker": "o"},
              "multih": {"label": S.FAMILIES["multih"], "color": "orange", "marker": "s"},
              "tth_sp": {"label": S.FAMILIES["tth"] + ", top untrained", "color": "blue",
                         "marker": "o", "open": True}}
    rows = comp_rows(res)
    w = {res["a"][f]["band"] for f in res["a"]}
    assert len(w) == 1, w   # one shaded band for both families (step 2: 0.0897 each)
    w = w.pop()
    pdraw({"kind": "ranked", "out": f"{figs}/s4bft_compare", "order": "given", "arms": fam_st, "legend": "lower right",
           "records": [{"arm": "tth_sp" if untrained(r) else r["family"], "label": ("best of each side: " if r["key"] == "pid_best/qn_best" else "") + f"{ARMN[r['a']]} / {ARMN[r['b']]}", "x": 10 ** r["D"],
                        "xerr": [10 ** r["D"] - 10 ** r["ci95"][0], 10 ** r["ci95"][1] - 10 ** r["D"]]} for r in rows],
           "xspan": {"lo": 10 ** -w, "hi": 10 ** w, "label": "seed band"}, "vlines": [1], "xscale": "log",
           "xlabel": r"$\mathrm{median}_{\rm targets}\,\overline{m_a/m_b}$, $m=\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$",
           "h_mult": 2.6, "rule_before": [len(COMPS)], "xticks": [0.8, 1, 1.5, 2, 3]})
    # (b): m against D on the five drawn targets, each fine-tune beside both scratch arms (scratch on each side's inputs)
    sc = {"scr_qn": {"label": "from scratch, all quantum numbers", "color": "k", "marker": "h", "line": "--"},
          "scr_pid": {"label": "from scratch, PDG id, token", "color": "k", "marker": "h", "open": True, "line": ":"}}
    # hexagons: the PDG id, token arm's open square was confused with an open-square scratch (cold read 3, 2026-12-18); the open one drawn larger, so it shows around a filled one at the same point (cold read 2026-12-18)
    sc["scr_pid"]["ms"] = 9
    tg = sorted(m["scr_qn"], key=lambda t: (S.family(t) or "", t))   # TG(res)'s order
    # the same against MSE(log|M|^2) = mean Delta^2 (step 11 part C: "they measure different things", 2026-12-14)
    for q, name, yl in ((m, "s4bft_saving", YL), (mse, "s4bft_mse", r"$\mathrm{MSE}=\langle\Delta^2\rangle$, $\Delta=\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})$")):
        if q is None:
            continue
        for tag, grp in S.ARM_SPLIT.items():
            arms = {a: {**st[a], "marker": st[a].get("marker", "o")} for a in grp} | sc
            recs = [{"panel": i, "arm": a, "x": d, "y": q[a][t][d]} for i, t in enumerate(tg) for a in arms for d in DS]
            pdraw({"kind": "panels", "out": f"{figs}/{name}{tag}", "records": recs, "arms": arms,
                   "panels": [{"label": TEX[t], "xticks": list(DS), "xticklabels": ["10", "100", "1000"]} for t in tg],
                   "ncols": 3, "legend_spare": True, "panel_loc": "upper right", "xscale": "log", "yscale": "log",
                   "xlabel": r"$D$, training events of the target", "ylabel": yl})


ARMD = {"qn": '"all quantum numbers" (charge, spin, colour, baryon number B, lepton number L, ...)',
        "no_BL": '"without $B$, $L$" (all quantum numbers but B and L)', "no_BL_spin": '"without $B$, $L$, spin" (all quantum numbers but B, L and spin)',
        "pid": '"PDG id, token" (the particle\'s PDG id as a learned token)', "species": '"PDG id, linear" (the PDG id through the linear property encoder)',
        "species_mass": '"PDG id + mass, linear" (the PDG id and the mass columns through the linear property encoder)'}
PRE = ("Six pretrainings on the same training catalogue of tree and one-loop processes (one run each, same model, data and seed) differ only "
       "in how each particle is described to the network; each is fine-tuned on one held-out target process with $D$ of its events "
       "(an 8-trial learning-rate search per target and $D$, the best trial by validation loss, its model after the uncertainty fit), "
       "and scored on that target's 1e4 test events. ")


def fam_text(res):
    nm = {"tth": "$t\\bar tH{+}X$ (a t tbar pair and one Higgs)", "multih": "$HH{+}X$ (two or more Higgs bosons)"}
    order = sorted(res["a"], key=lambda f: res["a"][f]["median_m"]["qn"])
    n = {len(res["a"][f]["targets"]) for f in order}
    return order, ("two families of " + (f"{n.pop()} held-out processes each" if len(n) == 1 else "held-out processes ("
                   + ", ".join(f"{len(res['a'][f]['targets'])}" for f in order) + ")")
                   + ", top to bottom: " + " and ".join(nm[f] for f in order))


def label_saving(v):
    return _label_saving(v) + (" (best step past 0.9 T)" if v.get("T_short") else "")


def _label_saving(v):
    s = v["saving"]
    if s is None:
        return "same"
    if s[0] == "worse":
        return f"worse (scratch {1 / s[1]:.2g}x lower)"
    return {"=": "", ">": "above ", "<": "below "}[s[0]] + (f"{s[1]:.0f}" if s[1] >= 10 else f"{s[1]:.2g}")


TOP = (" Every $t\\bar tH{+}X$ target has a top quark at its physical mass, 172.5 GeV, while the pretraining catalogue holds the top only "
       "at 50, 300 and 600 GeV; the two PDG-id linear pretrainings read the top through a linear map of its PDG id (and mass), an input "
       "they never trained, so their $t\\bar tH{+}X$ results are read apart.")


def TG(res):
    """the drawn targets in the saving figures' panel order (family, then name)"""
    return sorted(res["b"], key=lambda t: (S.family(t) or "", t))


def captions(res):
    """one caption per figure, numbers from res; -> captions/s4bft_caps.json"""
    order, fams = fam_text(res)
    caps = {}
    for tag, g in S.ARM_SPLIT.items():
        caps["s4bft_box" + tag] = (
            r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$ (log the natural logarithm) per held-out target process, for "
            + fams + ", each read zero shot (the pretraining alone) and fine-tuned with $D$ = 10, 100, 1000 training events of the target. " + PRE
            + "Boxes: quartiles over the family's processes, middle line the median, whiskers the extremes. Arms (legend, 3 of the 6): "
            + ", ".join(ARMD[a] for a in g) + "." + (TOP if set(g) & {"species", "species_mass"} else ""))
        rd = []
        for t in TG(res):
            r = res["b"][t]
            rd.append(TEXP[t] + ": " + "; ".join(f"{ARMN[a]} " + " / ".join(label_saving(v) for v in r[a].values()) for a in g))
        caps["s4bft_saving" + tag] = (
            r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$ (log the natural logarithm) against $D$, the number of training events of the target, "
            "one panel per target (the panel's label), the five of the 38 held-out targets whose zero-shot kinematic distributions are drawn "
            "(the g g / d dbar -> t tbar H threshold pair and three multi-Higgs processes), in reading order: " + ", ".join(TEXP[t] for t in TG(res)) + ". " + PRE + "Beside them the same target trained from scratch with the same "
            "search and events, on the inputs of the quantum-number pretrainings (black filled hexagons, dashed) and of the PDG-id token pretraining "
            "(black open hexagons, dotted, drawn larger). Arms (legend): " + ", ".join(ARMD[a] for a in g) + ", and the two from-scratch arms. "
            "Read, the data a fine-tune saves, D_scratch/D (the D at which the from-scratch arm on that pretraining's inputs reaches the fine-tune's "
            "error, log-linear between the three D, over the D of the fine-tune; the reference of the three quantum-number arms is the quantum-number "
            "from-scratch arm, that of the three PDG-id arms, PDG id + mass, linear included, the PDG-id token from-scratch arm), at D = 10 / 100 / 1000 "
            "('same' where the two errors are within the seed factor 1.44; 'worse' where the fine-tune's error is more than 1.44 times the "
            "from-scratch one; 'above' a lower bound where scratch at 1000 is still worse; '(best step past 0.9 T)': the best checkpoint "
            "falls in the last tenth of the run's T training steps, so a longer run may do better): " + "; ".join(rd) + "."
            + (TOP if set(g) & {"species", "species_mass"} else ""))
    rows = comp_rows(res)
    b = res["a"][order[0]]["best"]
    caps["s4bft_compare"] = (
        "Does the particle description change the fine-tuned error? " + PRE + "Per held-out target process m = "
        r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$ (log the natural logarithm) on its test events; per row, two pretrainings a / b (the "
        "row's label; " + "; ".join(ARMD[a] for a in QN_SIDE + PID_SIDE) + "): for each process the ratio m_a/m_b averaged geometrically over "
        "D = 10, 100, 1000 (the overline of the x axis), the point the median over the family's processes, the bar its 95% interval from a bootstrap over processes. Legend: "
        + fams + ". The last row of each family ('best of each side: ...') sets the best PDG-id pretraining against the best quantum-number one, each "
        "the one of lowest median m over the family on these data (" + "; ".join(
            f"{S.FAMILIES[f]}: {ARMN[res['a'][f]['best']['pid']]} against {ARMN[res['a'][f]['best']['qn']]}" for f in order) + "). "
        "Open circles (\"top untrained\"): the $t\\bar tH{+}X$ rows with a PDG-id linear pretraining." + TOP + " "
        f"Grey band: a factor {10 ** res['a'][order[0]]['band']:.2f} either side of 1, the spread between two pretrainings that differ only "
        "in their seed, measured on their zero-shot errors (each arm here is one pretraining, so this is the run-to-run spread borrowed "
        "for these fine-tunes; the scatter of the fine-tunes themselves over the 19 processes is in the bars); the dotted line marks equal errors. A row is called worse or better when its interval lies wholly "
        "outside the band: " + "; ".join(f"{S.FAMILIES[r['family']]} {ARMN[r['a']]} / {ARMN[r['b']]} {10 ** r['D']:.2f} "
                                          f"[{10 ** r['ci95'][0]:.2f}, {10 ** r['ci95'][1]:.2f}] {r['verdict'].lower()}" for r in rows) + ".")
    return caps


def selftest():
    ms = {10: 1.0, 100: 0.1, 1000: 0.01}
    assert saving(ms, 0.1, 10) == ("=", 10.0)
    assert saving(ms, 0.001, 100) == (">", 10.0)
    assert saving(ms, 0.95, 10) is None
    assert saving(ms, 0.01 ** 0.5 * 0.1 ** 0.5, 10)[0] == "="   # between grid points, log-linear
    assert saving(ms, 2.0, 10) == ("worse", 0.5)   # a fine-tune worse than scratch beyond the band (2026-12-18)
    assert saving(ms, 1.3, 10) is None   # within the band below scratch: same
    rng = np.random.default_rng(1)
    m = {a: {f"v4_t{i}": {d: (2 if a == "no_BL_spin" else 1) * (1 + 0.01 * i) * (1 + 0.1 * (d == 100)) for d in DS}
             for i in range(19)} for a in QN_SIDE + PID_SIDE}
    m["scr_qn"] = m["scr_pid"] = {"v4_t0": ms}
    r = analyse(m, m, {t: "tth" if i < 10 else "multih" for i, t in enumerate(sorted(m["qn"]))}, {"tth": 0.09, "multih": 0.09}, rng=rng)
    st = {cell(a, t, d): {"best_step": 1, "T": 2, "short": a == "qn" and d == 1000} for a in m for t in m[a] for d in DS}
    rb = analyse(m, m, {t: "tth" if i < 10 else "multih" for i, t in enumerate(sorted(m["qn"]))}, {"tth": 0.09, "multih": 0.09}, st, rng)["b"]["v4_t0"]
    assert rb["qn"]["1000"]["T_short"] == [cell("qn", "v4_t0", 1000)] and not rb["qn"]["10"]["T_short"]
    assert label_saving(rb["qn"]["1000"]).endswith("(best step past 0.9 T)")
    x = r["a"]["tth"]["no_BL_spin/qn"]
    assert x["verdict"] == "WORSE" and abs(x["D"] - np.log10(2)) < 1e-9, x
    assert r["a"]["tth"]["no_BL/qn"]["verdict"] == "LEVEL" and "no_BL_spin/no_BL" in r["a"]["tth"]
    assert len(comp_rows(r)) == 2 * len(COMPS)
    print("selftest ok")


def main():
    if sys.argv[1:] == ["selftest"]:
        return selftest()
    o = json.load(open(os.path.join(DATA, "storyline4b.json")))
    fam_of = {p: f for f, g in o["families"].items() for p in g["qn"]}
    m, mse, steps = load()
    bands = {f: o["result"][f]["band"] for f in ("tth", "multih")}
    # step 2's band per family, the largest of its probes' groups: H3 on both (the design's 0.090)
    assert all(abs(w - A.bands()["H3"]) < 1e-12 for w in bands.values()), bands
    res = analyse(m, mse, fam_of, bands, steps)
    print("cells with best_step > 0.9 T:", res["T_short"])
    json.dump(res, open(os.path.join(DATA, "s4bft_read.json"), "w"), indent=1)
    for f, r in res["a"].items():
        print(f, f"band {r['band']:.4f}", {a: round(v, 3) for a, v in r["median_m"].items()}, "best", r["best"])
        for k in COMPS:
            c = r[k]
            print(f"  {k:24s} D {c['D']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] {c['verdict']}  per D",
                  {d: round(r["per_D"][d][k]["D"], 3) for d in r["per_D"]})
    for t, r in res["b"].items():
        print(t, {a: {d: (round(v["ratio"], 2), v["saving"]) for d, v in x.items()} for a, x in r.items()})
    draw(m, res, o["families"], mse)
    caps = captions(res)
    json.dump(caps, open(os.path.join(HERE, "captions", "s4bft_caps.json"), "w"), indent=1)
    import subprocess
    for n, c in caps.items():
        r = subprocess.run([sys.executable, os.path.join(S.ROOT, "tools", "check_caption.py"), os.path.join(HERE, "figs", n + ".png"), c],
                           cwd=S.ROOT, capture_output=True, text=True)
        print(n, (r.stdout + r.stderr).strip()[-300:])


if __name__ == "__main__":
    main()
