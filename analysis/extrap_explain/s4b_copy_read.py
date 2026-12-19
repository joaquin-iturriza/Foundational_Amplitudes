#!/usr/bin/env python3
"""extrap_explain step 11 part A read (design analysis/extrap_explain/step11_copy_design.txt @22ff8d676, reviewed
2026-12-18): does a fine-tune copy its closest trained process? The copy fraction per target and arm,
    c = (D2(pred, true) + D2(true, P) - D2(pred, P)) / (2 D2(true, P)),
the projection of the prediction's profile error (q - t) onto the direction from the truth to the candidate P (P - t),
D2 being one quadratic form on the R1 bins the truth and the prediction share (same events): c = 0, the error is
orthogonal to P; c = 1, the prediction sits where P's shape is along that direction. P = P_true (the truth's closest
trained process) and P = the pretraining's zero-shot P_pred. Replicate: the same on R2 against each candidate's other
half. c is undefined when D2(true, P) <= noise + resolution (P as near the truth as its own other half): counted apart.

    fetch   (local; a CC CPU job, call again) the five $SCRATCH/mimic_measure_rw_s4b_<p0..p3|scr>_v2.json, each probe's
            candidate lists kept only at the candidates any arm or the truth names -> data/s4b_copy_v2.json
    profiles (local; a CC CPU job, call again) part B's f profiles -> data/s4b_copy_profiles.json
    grid    part B's figures figs/s4b_copy_profiles_<family>_<d1000|d10> from them
    read    -> data/s4b_copy_read.json, figs/s4b_copy_c (c against D per family, all six pretrainings, and c against
            m for the five drawn targets with the from-scratch arms)
    selftest
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

# S4B_V=v3: the compute with the mass variants among the candidates (step 11c), its own data files (v2's kept)
V = os.environ.get("S4B_V", "v2")
SUF = "" if V == "v2" else f"_{V}"
DATA = os.path.join(HERE, "data", f"s4b_copy_{V}.json")
DATA_ALL = os.path.join(HERE, "data", f"s4b_copy_{V}_all.json")   # every covering candidate (fetch_all, step 11b)
OUT = os.path.join(HERE, "data", f"s4b_copy_read{SUF}.json")
OUT_SETS = os.path.join(HERE, "data", f"s4b_copy_sets{SUF}.json")
PARTS = ("p0", "p1", "p2", "p3", "scr")
DS = ("zs", "d10", "d100", "d1000")
NBOOT, SEED = 2000, 0

FETCH_SRC = r"""
import json, os, sys
import numpy as np
from analysis.extrap_explain.mimic_measure import null_copy
parts = sys.argv[1:]
ds = {p: json.load(open(os.path.join(os.environ["SCRATCH"], f"mimic_measure_rw_s4b_{p}_@V@.json"))) for p in parts}
keep = {}
for d in ds.values():   # every candidate any arm or the truth names, per probe, over all parts
    for pr, v in d["probes"].items():
        if "error" not in v:
            keep.setdefault(pr, set()).update([v["P_true"]] + [v[a]["P_pred"] for a in d["reads"] if a in v])
out = {}
for p, d in ds.items():
    names = d["candidate_names"]["all"]
    for pr, v in d["probes"].items():
        if "error" in v:
            continue
        # fetch_all (step 11b) sets this True: every candidate with a finite truth D2, for D918's sets and the chance floor
        idx = (sorted(i for i, x in enumerate(v["true"]) if np.isfinite(x)) if os.environ.get("S4B_ALL")
               else sorted(names.index(n) for n in keep[pr]))
        v["kept"] = [names[i] for i in idx]
        v["null_copy"] = null_copy(v["noise"], v["true_replicate"], v["resolution"])   # needs every candidate
        for k in ("true", "true_replicate"):
            v[k] = [v[k][i] for i in idx]
        for a in d["reads"]:
            if a in v:
                for k in ("cand", "cand_rep"):
                    v[a][k] = [v[a][k][i] for i in idx]
        v.pop("per_obs", None)
    d.pop("candidate_class", None)
    d["candidate_names"] = {"n_all": len(names)}
    out[p] = d
print("S4BCOPY " + json.dumps(out))
"""


def fetch(full=False):
    from analysis.common.readers import site_python
    os.environ.setdefault("SITE_PYTHON_ITEM", "extrap_explain")
    src = (FETCH_SRC.replace('os.environ.get("S4B_ALL")', "True") if full else FETCH_SRC).replace("@V@", V)
    d = site_python(src, list(PARTS), "S4BCOPY", job_timeout=600)
    json.dump(d, open(DATA_ALL if full else DATA, "w"))
    print({p: len(v["probes"]) for p, v in d.items()}, "->", DATA_ALL if full else DATA)


PROF_SRC = r"""
import json, os, sys
from analysis.extrap_explain.mimic_measure import examples_compute
base = os.path.join(os.environ["SCRATCH"], "zz_s4bft_copy")
out = {}
for st in ("qn_zs", "qn_d10", "qn_d1000"):
    for q in sys.argv[1:]:   # one pair per call: examples_compute keys its output by probe
        try:
            out.setdefault(st, {})[q] = examples_compute(os.path.join(base, st), [q])[q.split(":")[0]]
        except (OSError, KeyError, ValueError) as e:   # listed by name, never dropped
            out.setdefault(st, {})[q] = {"error": f"{type(e).__name__}: {e}"}
print("S4BPROF " + json.dumps(out))
"""
PROF = os.path.join(HERE, "data", f"s4b_copy_profiles{SUF}.json")


def profiles():
    """part B's profiles from CC (a CPU job, call again): per target its truth, P_true's truth, the all-QN zero shot's
    P_pred's truth when it differs, and the all-QN predictions zero shot and at D = 10, 1000"""
    from analysis.common.readers import site_python
    os.environ.setdefault("SITE_PYTHON_ITEM", "extrap_explain")
    rows = [r for r in json.load(open(OUT))["rows"] if r["call"] == "main" and r["arm"] == "qn" and r["D"] == "zs"]
    pairs = sorted({f"{r['target']}:{P}" for r in rows for P in (r["P_true"], r["P_pred"])})
    d = site_python(PROF_SRC, pairs, "S4BPROF", job_timeout=5400)
    json.dump(d, open(PROF, "w"))
    print({k: len(v) for k, v in d.items()}, "->", PROF)


def draw_profiles():
    """part B: per family one grid of its 19 targets (D = 1000, and D = 10), each panel the observable where the truth and
    P_true differ most (mimic_measure.ex_gap): the level-removed profiles of f of the truth, P_true's truth (reweighted to
    the target's x inside each bin), the all-QN zero shot's P_pred's truth when it is another process, and the all-QN
    predictions zero shot and fine-tuned"""
    import storyline4b as S
    from mimic_measure import ex_gap, OBS, NMIN, process_tex
    from tools.plot import draw as pdraw
    d = json.load(open(PROF))
    rows = {r["target"]: r for r in json.load(open(OUT))["rows"] if r["call"] == "main" and r["arm"] == "qn" and r["D"] == "zs"}
    arms = {"true": {"label": "truth", "color": "grey", "marker": None, "lw": 5},   # wide, under the fine-tune that covers it (cold read)
            "P": {"label": r"closest trained process $P_{\rm true}$, truth", "color": "vermillion", "marker": None, "line": "--"},
            "Pz": {"label": r"zero shot's closest $P_{\rm pred}$, truth", "color": "purple", "marker": None, "line": "-."},
            "zs": {"label": "all quantum numbers, zero shot", "color": "blue", "marker": None, "line": ":"},
            "ft": {"label": "all quantum numbers, fine-tuned", "color": "blue", "marker": None}}
    out, picked = [], {}
    for D in ("d1000", "d10"):
        for fam in ("tth", "multih"):
            tg = sorted(t for t in rows if S.family(t) == fam)
            recs, panels = [], []
            for i, t in enumerate(tg):
                r = rows[t]
                a, z = d["qn_" + D].get(f"{t}:{r['P_true']}"), d["qn_zs"].get(f"{t}:{r['P_true']}")
                bz = d["qn_zs"].get(f"{t}:{r['P_pred']}") if r["P_pred"] != r["P_true"] else None
                if not a or "error" in a or "error" in z:
                    panels.append({"label": f"{t}: no profile"})
                    continue
                obs = [dict(o, P=o["P_rw"]) for o in a["obs"]]
                j = picked.setdefault(t, int(np.nanargmax([ex_gap(o, "true", "P") for o in obs])))
                o, oz = obs[j], z["obs"][j]
                n = np.array(o["n"])
                ok = np.isfinite(np.array(o["true"], float)) & np.isfinite(np.array(o["P"], float)) & (n >= NMIN)
                w = n * ok
                curves = {"true": o["true"], "P": o["P"], "zs": oz["pred"], "ft": o["pred"]}
                if bz and "error" not in bz:
                    curves["Pz"] = bz["obs"][j]["P_rw"]
                for k, y in curves.items():
                    y = np.array(y, float)
                    lev = float(np.nansum(w * np.nan_to_num(y)) / w.sum())
                    recs += [{"panel": i, "arm": k, "x": o["x"][b], "y": float(y[b] - lev)} for b in np.flatnonzero(ok & np.isfinite(y))]
                # the close trained processes named in the panel (cold reads: drawn but never named)
                lab = process_tex(t) + "\nclosest: " + process_tex(r["P_true"])
                if "Pz" in curves:
                    lab += "\nzero shot's: " + process_tex(r["P_pred"])
                panels.append({"label": lab, "xlabel": OBS[j]})
            base = os.path.join(HERE, "figs", f"s4b_copy_profiles_{fam}_{D}{SUF}")
            pdraw({"kind": "panels", "out": base, "records": recs, "arms": {**arms, "ft": {**arms["ft"], "label": arms["ft"]["label"] + f", $D={D[1:]}$"}},
                   "panels": panels, "ncols": 4, "sharey": False, "legend_spare": True, "panel_loc": "upper left",
                   "ylabel": r"$f-\langle f\rangle$, $f=\ln(|\mathcal{M}|^2 s^{n-2})$ bin mean"})
            out.append(os.path.basename(base))
    return out, picked


def cfrac(d_pt, d_tp, d_pp):
    """the copy fraction from the three D2s (pred-truth, truth-P, pred-P)"""
    return (d_pt + d_tp - d_pp) / (2 * d_tp)


def copy_rows(v, arm, P):
    """c on R1 and on R2 for probe record v, arm, candidate P; None when undefined (P within the truth's noise, or a
    D2 not finite)"""
    i = v["kept"].index(P)
    a = v[arm]
    tp, tp2 = v["true"][i], v["true_replicate"][i]
    vals = [a["D_pred_truth"], tp, a["cand"][i], a["D_pred_truth_R2"], tp2, a["cand_rep"][i]]
    fl = v["noise"] + v["resolution"]
    defined = all(np.isfinite(vals)) and tp > fl and tp2 > fl   # both halves clear of the truth's noise (repo review)
    return {"c": cfrac(*vals[:3]) if defined else None, "c_R2": cfrac(*vals[3:]) if defined else None,
            "D_true_P": tp, "floor": v["noise"] + v["resolution"]}


def boot_median(x, rng):
    x = np.asarray(x, float)
    if not len(x):
        return None
    b = np.median(x[rng.integers(0, len(x), (NBOOT, len(x)))], 1)
    return [float(np.median(x)), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def read():
    import storyline4b as S
    from mimic_measure import outcome
    d = json.load(open(DATA))
    # the scratch call draws its own split over its five targets (mimic_measure.group_splits over the reads' probes):
    # its truth side differs from the main call's, so its rows (scratch and the matched fine-tunes) stay apart
    probes = {}
    for p in PARTS:
        call = "scr" if p == "scr" else "main"
        for pr, v in d[p]["probes"].items():
            if "error" in v:
                probes.setdefault((call, pr), {})["error_" + p] = v["error"]
                continue
            rec = probes.setdefault((call, pr), {})
            for k in ("P_true", "noise", "resolution", "D_true_Ptrue", "P_true_replicate", "null_copy"):
                rec[k] = v[k]
            rec["v"] = {a: v for a in d[p]["reads"] if a in v}
    zs_name = {pr: {a: r["v"][a][a]["P_pred"] for a in r["v"] if a.endswith("_zs")}
               for (call, pr), r in probes.items() if call == "main" and "v" in r}
    m = {}
    for s in ("ccin2p3", "jeanzay"):
        for k, x in json.load(open(os.path.join(HERE, "data", f"s4bft_m_{s}.json"))).items():
            if "m" in x:
                arm, t, D = __import__("s4b_copy").parse(k)
                m[(arm, t, D)] = x["m"]
    rows = []
    errors = {f"{c}/{pr}": {k: x for k, x in r.items() if k.startswith("error")} for (c, pr), r in probes.items()
              if any(k.startswith("error") for k in r)}
    for (call, pr), r in sorted(probes.items()):
        if "v" not in r:
            continue
        for full, v in r["v"].items():
            arm, D = full.rsplit("_", 1)
            zs = {"scr_qn": "qn", "scr_pid": "pid"}.get(arm, arm) + "_zs"   # scratch: its side's zero-shot P_pred
            Pz = zs_name.get(pr, {}).get(zs)
            row = {"call": call, "target": pr, "family": S.family(pr), "arm": arm, "D": D, "m": m.get((arm, pr, D)),
                   "P_true": r["P_true"], "P_pred": v[full]["P_pred"], "P_zs": Pz,
                   "outcome": outcome(v, full), "true": copy_rows(v, full, r["P_true"])}
            if Pz is not None:
                row["zs_pred"] = copy_rows(v, full, Pz)
            rows.append(row)
    rng = np.random.default_rng(SEED)
    summ = {}
    groups = [("main", fam, arm) for fam in ("tth", "multih") for arm in S.ARMS6] + \
             [("scr", None, arm) for arm in ("scr_qn", "scr_pid", "qn", "pid")]
    for call, fam, arm in groups:
            for D in DS:
                sel = [x for x in rows if x["call"] == call and fam in (None, x["family"]) and x["arm"] == arm and x["D"] == D]
                if not sel:
                    continue
                o = {"n": len(sel)}
                for P in ("true", "zs_pred"):
                    c = [x[P]["c"] for x in sel if P in x and x[P]["c"] is not None]
                    rep = [abs(x[P]["c"] - x[P]["c_R2"]) for x in sel if P in x and x[P]["c"] is not None]
                    o[P] = {"median": boot_median(c, rng), "n_defined": len(c),
                            "median_abs_c_minus_cR2": float(np.median(rep)) if rep else None,
                            "n_undefined": sum(P in x and x[P]["c"] is None for x in sel)}
                o["outcomes"] = {k: sum(x["outcome"] == k for x in sel) for k in ("truth", "undecided", "pretraining")}
                o["P_pred_is_P_true"] = sum(x["P_pred"] == x["P_true"] for x in sel)
                summ[f"{call}/{fam or 'drawn5'}/{arm}/{D}"] = o
    nulls = {f"{c}/{pr}": r["null_copy"] for (c, pr), r in probes.items() if "v" in r}
    out = {"src": {"v2": "data/s4b_copy_v2.json (mimic_measure compute @f244f94f4, FA-ccin2p3-6da1beaa fe14a93e 7eadba5f "
                  "b49032b9 ca47a1fd)", "v3": "data/s4b_copy_v3.json (mimic_measure compute @9ff1819ea, mass variants among "
                  "the candidates: FA-ccin2p3-4686b00f ed614520 8568013b 42d1801a e298a11b)"}[V], "n_targets": sum("v" in r for (c, _), r in probes.items() if c == "main"),
           "P_true": {f"{c}/{pr}": r.get("P_true") for (c, pr), r in probes.items()}, "errors": errors,
           "null_copy": nulls, "summary": summ, "rows": rows}
    json.dump(out, open(OUT, "w"), indent=1)
    for k, o in summ.items():
        t = o["true"]["median"]
        print(f"{k:28s} n {o['n']:2d}  c(P_true) {('%.3f [%.3f, %.3f]' % tuple(t)) if t else '-':24s} "
              f"undef {o['true']['n_undefined']:2d}  outcomes {o['outcomes']}")
    print("->", OUT)
    print(draw(out))


def set_rows(v, arm):
    """step 11b (design @ revision 1), D918's sets on one probe record (every covering candidate,
    data/s4b_copy_v2_all.json) and arm: S_true, S_pred (mimic_measure.near_set at the truth's and the arm's
    resolution), overlap, the sets_of outcome (his D918 read); ours: c_S, the pooled projection on S_true's members with
    c defined, sum <q-t, P-t> / sum |P-t|^2 (<q-t, P-t> = (D_pt + D_tP - D_qP)/2), on R1 and R2; chance alignment, the
    median cosine <q-t, P-t>/sqrt(D_pt D_tP) over S_true and over the candidates outside it"""
    from mimic_measure import near_set, sets_of
    a = v[arm]
    if [np.isfinite(x) for x in a["cand"]] != [np.isfinite(x) for x in v["true"]]:
        raise ValueError(f"cand and true cover different candidates ({arm})")   # S_pred taken over true's covering set
    St = near_set(v["kept"], v["true"], v["resolution"])
    Sp = near_set(v["kept"], a["cand"], a["resolution"])
    o = sets_of({arm: a, "P_true_replicate": v["P_true_replicate"]}, {"S_true": St, arm: Sp}, arm)
    defd = [P for P in (St or []) if copy_rows(v, arm, P)["c"] is not None]
    def pooled(dpt, tp, cand):
        num = sum((dpt + tp[v["kept"].index(P)] - cand[v["kept"].index(P)]) / 2 for P in defd)
        return num / sum(tp[v["kept"].index(P)] for P in defd) if defd else None
    def cos(P):
        i = v["kept"].index(P)
        dpt, tp = a["D_pred_truth"], v["true"][i]
        return (dpt + tp - a["cand"][i]) / 2 / np.sqrt(dpt * tp) if np.isfinite(a["cand"][i]) and dpt > 0 and tp > 0 else None
    cin = [x for x in (cos(P) for P in (St or [])) if x is not None]
    cout = [x for x in (cos(P) for P in v["kept"] if P not in (St or [])) if x is not None]
    return {"S_true": St, "S_pred": Sp, "overlap": o["overlap"], "outcome": o["outcome"],
            "c_S": pooled(a["D_pred_truth"], v["true"], a["cand"]),
            "c_S_R2": pooled(a["D_pred_truth_R2"], v["true_replicate"], a["cand_rep"]), "n_S_defined": len(defd),
            "cos_in": float(np.median(cin)) if cin else None, "cos_out": float(np.median(cout)) if cout else None,
            "n_out": len(cout), "n_covering": int(np.isfinite(v["true"]).sum())}


def sets():
    """step 11b read -> data/s4b_copy_sets.json: per target and arm set_rows (a probe whose cand and true cover
    different candidates listed under errors); per call, family, arm and D: the sets_of outcome counts, beside the null
    over the probes where it is defined; overlap against chance (mimic_measure.chance_overlap); the median pooled c_S
    (95% bootstrap over targets) and the cosine chance alignment cos_in / cos_out (probes with candidates outside)"""
    import storyline4b as S
    from mimic_measure import chance_overlap
    d = json.load(open(DATA_ALL))
    rows, errors = [], {}
    for p in PARTS:
        call = "scr" if p == "scr" else "main"
        for pr, v in d[p]["probes"].items():
            if "error" in v:
                continue
            for full in d[p]["reads"]:
                if full in v:
                    arm, D = full.rsplit("_", 1)
                    try:
                        sr = set_rows(v, full)
                    except ValueError as e:   # listed by name, the read goes on
                        errors[f"{call}/{pr}/{full}"] = str(e)
                        continue
                    rows.append({"call": call, "target": pr, "family": S.family(pr), "arm": arm, "D": D,
                                 "null_copy": v.get("null_copy"), **sr})
    rng = np.random.default_rng(SEED)
    summ = {}
    groups = [("main", fam, arm) for fam in ("tth", "multih") for arm in S.ARMS6] + \
             [("scr", None, arm) for arm in ("scr_qn", "scr_pid", "qn", "pid")]
    for call, fam, arm in groups:
        for D in DS:
            sel = [x for x in rows if x["call"] == call and fam in (None, x["family"]) and x["arm"] == arm and x["D"] == D]
            if not sel:
                continue
            ex, sd = chance_overlap([(x["S_true"], x["S_pred"]) for x in sel])
            summ[f"{call}/{fam or 'drawn5'}/{arm}/{D}"] = {
                "n": len(sel), "c_S": boot_median([x["c_S"] for x in sel if x["c_S"] is not None], rng),
                "n_c_S": sum(x["c_S"] is not None for x in sel),
                "c_S_R2_dev": float(np.median([abs(x["c_S"] - x["c_S_R2"]) for x in sel if x["c_S"] is not None and x["c_S_R2"] is not None] or [np.nan])),
                "outcomes": {k: sum(x["outcome"] == k for x in sel) for k in ("truth", "undecided", "pretraining")},
                "null_copy": sum(x["null_copy"] is True for x in sel),
                "null_defined": sum(x["null_copy"] is not None for x in sel),
                "outcomes_null_defined": {k: sum(x["outcome"] == k for x in sel if x["null_copy"] is not None)
                                          for k in ("truth", "undecided", "pretraining")},
                "cos_in": boot_median([x["cos_in"] for x in sel if x["cos_in"] is not None], rng),
                "cos_out": boot_median([x["cos_out"] for x in sel if x["cos_out"] is not None and x["n_out"] > 0], rng),
                "n_out_median": float(np.median([x["n_out"] for x in sel])),
                "overlap": sum(x["overlap"] is True for x in sel), "n_sets": sum(x["overlap"] is not None for x in sel),
                "overlap_chance": ex, "overlap_chance_sd": sd,
                "n_S_true_median": float(np.median([len(x["S_true"]) for x in sel if x["S_true"]] or [np.nan]))}
    out = {"src": DATA_ALL, "summary": summ, "rows": rows, "errors": errors}
    json.dump(out, open(OUT_SETS, "w"), indent=1)
    for k, o in summ.items():
        f = lambda m: ("%.2f [%.2f, %.2f]" % tuple(m)) if m else "-"
        print(f"{k:28s} c_S {f(o['c_S']):22s} ({o['n_c_S']:2d}) {o['outcomes']} null {o['null_copy']} overlap {o['overlap']}/{o['n_sets']} chance {o['overlap_chance']:.1f} cos in/out {f(o['cos_in'])} / {f(o['cos_out'])}")
    return out


def profile_count():
    """step 11b (3c): part B's visual count computed: per target, on the panel's drawn observable (the one where the
    truth and P_true differ most), the all-QN zero shot and the D = 1000 / 10 fine-tunes 'follow P_true' when
    ex_gap(pred, P_true) < ex_gap(pred, truth) -> printed and data/s4b_copy_profile_count.json"""
    import storyline4b as S
    from mimic_measure import ex_gap
    d = json.load(open(PROF))
    rows = {r["target"]: r for r in json.load(open(OUT))["rows"] if r["call"] == "main" and r["arm"] == "qn" and r["D"] == "zs"}
    out = {}
    for t, r in sorted(rows.items()):
        z = d["qn_zs"].get(f"{t}:{r['P_true']}")
        if not z or "error" in z:
            out[t] = {"error": "no profile"}
            continue
        if r["true"]["c"] is None:   # the truth and P_true within noise: 'follows' would read noise (design review)
            out[t] = {"family": S.family(t), "not resolved": True}
            continue
        zo = [dict(o, P=o["P_rw"]) for o in z["obs"]]
        j = int(np.nanargmax([ex_gap(o, "true", "P") for o in zo]))
        rec = {"family": S.family(t), "obs": j}
        for st in ("qn_zs", "qn_d10", "qn_d1000"):
            a = d[st].get(f"{t}:{r['P_true']}")
            if not a or "error" in a:
                continue
            o = dict(a["obs"][j], P=a["obs"][j]["P_rw"])
            gP, gT = ex_gap(o, "pred", "P"), ex_gap(o, "pred", "true")
            rec[st] = None if not (np.isfinite(gP) and np.isfinite(gT)) else bool(gP < gT)
        out[t] = rec
    cnt = {f"{fam}/{st}": [sum(v.get(st) is True for v in out.values() if v.get("family") == fam),
                           sum(v.get(st) is not None for v in out.values() if v.get("family") == fam)]
           for fam in ("tth", "multih") for st in ("qn_zs", "qn_d10", "qn_d1000")}
    json.dump({"targets": out, "count": cnt}, open(os.path.join(HERE, "data", f"s4b_copy_profile_count{SUF}.json"), "w"), indent=1)
    print(cnt)
    return cnt



# step 11b (2): the copy test on the dsigma distributions, on the two drawn targets with a trained same-final-state
# neighbour N (neighbour_pools.DS_PAIRS)
NBDS = os.path.join(HERE, "data", "s4b_copy_dsigma_nb.json")
NBDS_OUT = os.path.join(HERE, "data", "s4b_copy_dsigma.json")
NBDS_SRC = r"""
import json, sys
sys.path.insert(0, "analysis/extrap_explain")
from neighbour_pools import dsigma, DS_PAIRS
print("NBDS " + json.dumps(dsigma(list(DS_PAIRS))))
"""


def ds_fetch():
    """(local; a CC CPU job, call again) neighbour_pools.dsigma -> data/s4b_copy_dsigma_nb.json"""
    from analysis.common.readers import site_python
    os.environ.setdefault("SITE_PYTHON_ITEM", "extrap_explain")
    d = site_python(NBDS_SRC, [], "NBDS", job_timeout=3600)
    json.dump(d, open(NBDS, "w"))
    print({t: v.get("error") or {n: x.get("error", "ok") for n, x in v["N"].items()} for t, v in d.items()})


def _nlog(h, ok):
    h = np.asarray(h, float)[ok]
    return np.log(h / h.sum())


def ds_c(t_, q, N, ok):
    """c_dsigma = <q - t, N - t> / |N - t|^2 on the log of the histograms normalised over the bins ok"""
    t, q, N = _nlog(t_, ok), _nlog(q, ok), _nlog(N, ok)
    return float(np.dot(q - t, N - t) / np.dot(N - t, N - t))


def ds_read():
    """per target, neighbour N and observable: the pre-check (resolved when |N@H - t| exceeds the truth's half-to-half
    distance |t_A - t_B|, both on the log of the normalised histograms over the bins where the truth, each half, N and
    every arm's prediction are filled, the truth with >= NMIN events), then c_dsigma for the all-QN and PDG-id token
    arms zero shot and at D = 10, 100, 1000 (step 10's histograms, s4bft_dsigma.tables) -> data/s4b_copy_dsigma.json"""
    import storyline4b as S
    import s4bft_dsigma as F
    from mimic_measure import NMIN
    nb = json.load(open(NBDS))
    bad = {t: v["error"] for t, v in nb.items() if "error" in v}
    assert not bad, f"refused: {bad}"
    r, _ = F.load()
    tab = F.tables(r, json.load(open(os.path.join(HERE, "data", "storyline4b.json"))))
    states = [f"{a}_{D}" for a in ("qn", "pid") for D in ("zs", "d10", "d100", "d1000")]
    out = {}
    for t, v in nb.items():
        for n, h in v["N"].items():
            if "error" in h:
                out[f"{t}/{n}"] = {"error": h["error"]}
                continue
            for x, g in tab[t]["obs"].items():
                hx = h[x]
                assert all(np.array_equal(hx["truth"], g[s]["truth"]) for s in g if "truth" in g[s]), (t, x)
                ok = np.asarray(hx["truth"]) >= NMIN
                for k in ("truth_A", "truth_B", "N", "N_A", "N_B"):
                    ok &= np.asarray(hx[k]) > 0
                for s in states:
                    ok &= np.asarray(g[s]["pred"]) > 0
                tl, Nl = _nlog(hx["truth"], ok), _nlog(hx["N"], ok)
                dN, dh = float(np.linalg.norm(Nl - tl)), float(np.linalg.norm(_nlog(hx["truth_A"], ok) - _nlog(hx["truth_B"], ok)))
                rec = {"target": t, "N": n, "obs": x, "n_bins": int(ok.sum()), "d_N_t": dN, "d_halves": dh,
                       "resolved": dN > dh, "selfcheck_N": h["selfcheck_N"], "selfcheck_H": v["selfcheck_H"]}
                # the prediction's own distance from the truth, beside the halves' (a cold read: is q - t at noise level?)
                rec["d_q_t"] = {s: float(np.linalg.norm(_nlog(g[s]["pred"], ok) - tl)) for s in states}
                if rec["resolved"]:
                    rec["c"] = {s: ds_c(hx["truth"], g[s]["pred"], hx["N"], ok) for s in states}
                    # replicate: the halves' own c (q fixed): N_A against t_A, N_B against t_B
                    rec["c_halves"] = {s: [ds_c(hx[f"truth_{a}"], g[s]["pred"], hx[f"N_{a}"], ok) for a in "AB"] for s in states}
                out[f"{t}/{n}/{x}"] = rec
    json.dump(out, open(NBDS_OUT, "w"), indent=1)
    for k, o in out.items():
        print(k, o.get("error") or f"bins {o['n_bins']} |N-t| {o['d_N_t']:.3f} halves {o['d_halves']:.3f}"
              + ("  c " + " ".join(f"{s} {c:+.2f}" for s, c in o["c"].items()) if o.get("c") else "  not resolved"))
    return out


def ds_fig():
    """step 11b (2) figures, d dbar -> W+ W- H H (the drawn target whose same-final-state neighbours are resolved):
    figs/s4b_copy_ds_<obs>[_<d10|d100|d1000>], the truth's dsigma histogram against the all-QN zero shot (or its
    fine-tune with D events) and the two resolved neighbours N@H (each normalised to the truth's events), ratio to the truth; figs/s4b_copy_ds_c, c_dsigma against D toward
    each resolved neighbour (all quantum numbers), the median over the observables where it is resolved, bars their range"""
    import storyline4b as S
    import s4bft_dsigma as F
    from tools.plot import draw as pdraw
    t = "v4_ddx_hhwpwm"
    nb = json.load(open(NBDS))[t]["N"]
    res = json.load(open(NBDS_OUT))
    r, _ = F.load()
    tab = F.tables(r, json.load(open(os.path.join(HERE, "data", "storyline4b.json"))))
    st6 = F.arm_sets()[0]
    NL = {"v4_uux_hhwpwm": r"$u\bar u\to W^+W^-HH$", "v4_bbx_hhwpwm": r"$b\bar b\to W^+W^-HH$"}
    assert set(NL) == {o["N"] for o in res.values() if o.get("target") == t and o.get("resolved")}, "resolved neighbours changed"
    NS = {"v4_uux_hhwpwm": {"color": "k", "line": "--"}, "v4_bbx_hhwpwm": {"color": "vermillion", "line": "-."}}
    figs = os.path.join(HERE, "figs")
    tp = {"kind": "truepred", "ylabel": S.NEV, "ratio_label": r"$N_{\rm ev}/N_{\rm ev,true}$", "log_ratio": True, "pow_ticks": True,
          "fit_top": True, "fit_pad": 0.03, "legend": "upper right", "legend_locs": ["upper right", "upper left", "lower left", "lower right"],
          "ratio_h": 0.5, "h_mult": 1.6}
    out = []
    # one figure per observable and state of the all-QN pretraining: zero shot (s4b_copy_ds_<obs>) and fine-tuned at
    # D = 10, 100, 1000 (s4b_copy_ds_<obs>_<D>), each against the two resolved neighbours (three arms a figure)
    SL = {"zs": ("zero shot, all quantum numbers", ":"), "d10": ("all quantum numbers, $D=10$", "-"),
          "d100": ("all quantum numbers, $D=100$", "-"), "d1000": ("all quantum numbers, $D=1000$", "-")}
    for x, g in tab[t]["obs"].items():
        for st, (lb, ls) in SL.items():
            a0 = f"qn_{st}"
            recs = {a0: dict(g[a0])}
            for n in NL:
                h = nb[n][x]
                N = np.asarray(h["N"], float)
                recs[n] = {"edges": g[a0]["edges"], "truth": h["truth"], "pred": (N * sum(h["truth"]) / N.sum()).tolist()}
            mr = F.merged(recs)
            arms = {a0: {**st6["qn"], "label": lb, "line": ls},
                    **{n: {**NS[n], "label": NL[n] + " at these events"} for n in NL}}
            rk = [dict(mr[a], arm=a) for a in arms]
            xl = {"shat": r"$\sqrt{\hat s}$ [GeV]", "msys": r"$m_{HH}$ [GeV]"}.get(x) or S.XLAB[x]
            base = f"{figs}/s4b_copy_ds_{x}" + ("" if st == "zs" else f"_{st}")
            pdraw({**tp, "arms": arms, **S.ratio_axis(rk), **({"xscale": "log"} if x in S.LOGX else {}), "out": base,
                   "records": rk, "xlabel": xl,
                   "legend_title": r"$d\bar d\to W^+W^-HH$"})
            out.append(os.path.basename(base))
    recs = []
    for n, dx in zip(NL, (0.94, 1.06)):
        for D, xv in XD.items():
            c = [o["c"][f"qn_{D}"] for o in res.values() if o.get("target") == t and o.get("N") == n and o.get("c")]
            m = float(np.median(c))
            recs.append({"panel": 0, "arm": n, "x": xv * dx, "y": m, "yerr": [m - min(c), max(c) - m]})
    base = f"{figs}/s4b_copy_ds_c"
    pdraw({"kind": "panels", "out": base, "records": recs,
           "arms": {n: {**NS[n], "marker": "o" if i == 0 else "s", "label": "toward " + NL[n]} for i, n in enumerate(NL)},
           "panels": [{"label": r"$d\bar d\to W^+W^-HH$", "xticks": list(XD.values()), "xticklabels": ["zero\nshot", "10", "100", "1000"],
                       "hline": 0}],
           "panel_loc": "lower right", "xscale": "log", "xlabel": r"$D$, training events of the target",
           "ylim": [-1, 1], "fixed_y": True,
           "ylabel": r"$c_{d\sigma}=\langle q-t,\,N-t\rangle/\|N-t\|^2$"})
    out.append(os.path.basename(base))
    return out

XD = {"zs": 1, "d10": 10, "d100": 100, "d1000": 1000}   # zero shot drawn at D = 1, labelled "zero shot"
CLAB = r"$c=\langle q-t,\,P_{\rm true}-t\rangle/\|P_{\rm true}-t\|^2$"   # D2's inner product; c from the three D2s (cfrac)


def draw(res):
    """c against D per family (the family median over targets where c is defined, its 95% bootstrap interval), three
    pretrainings per figure (storyline4b.ARM_SPLIT); and on the five drawn targets c against m for the fine-tunes
    and the from-scratch arms of the scratch call (the false-copy control, matched on m)"""
    import storyline4b as S
    from s4bft_dsigma import arm_sets
    from tools.plot import draw as pdraw
    figs = os.path.join(HERE, "figs")
    st6 = arm_sets()[0]
    out = []
    # one y range over both figures of the six pretrainings (cold read 2026-12-19: the halves of one comparison on
    # different scales); the arms side by side at each D (x times DODGE) so equal values do not hide each other
    meds = [res["summary"][f"main/{f}/{a}/{D}"]["true"]["median"] for f in ("tth", "multih") for a in S.ARMS6 for D in XD]
    lo, hi = min(m[1] for m in meds if m), max(m[2] for m in meds if m)
    ylim = [lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo)]
    DODGE = (0.88, 1.0, 1.14)
    for tag, grp in S.ARM_SPLIT.items():
        recs = []
        for i, fam in enumerate(("tth", "multih")):
            for a, dx in zip(grp, DODGE):
                for D, x in XD.items():
                    med = res["summary"][f"main/{fam}/{a}/{D}"]["true"]["median"]
                    if med:
                        recs.append({"panel": i, "arm": a, "x": x * dx, "y": med[0], "yerr": [med[0] - med[1], med[2] - med[0]]})
        # the no-training floor on c's own scale (step 11b (3b)): the range of the from-scratch c over the family's
        # drawn targets with c defined, both input arms (the scratch call's own split), at D = 10, 100, 1000
        for i, fam in enumerate(("tth", "multih")):
            for D in ("d10", "d100", "d1000"):
                v = [r["true"]["c"] for r in res["rows"] if r["call"] == "scr" and r["arm"] in ("scr_qn", "scr_pid")
                     and r["D"] == D and r["family"] == fam and r["true"]["c"] is not None]
                if v:
                    recs.append({"panel": i, "arm": "scr_band", "x": XD[D], "y": float(np.median(v)), "lo": min(v), "hi": max(v)})
        base = f"{figs}/s4b_copy_c{tag}{SUF}"
        pdraw({"kind": "panels", "out": base, "records": recs,
               "arms": {**{a: {**st6[a], "marker": st6[a].get("marker", "o")} for a in grp},
                        "scr_band": {"label": "from scratch, lowest to highest", "color": "0.5", "band": True}},
               "panels": [{"label": S.FAMILIES[f], "xticks": list(XD.values()), "xticklabels": ["zero\nshot", "10", "100", "1000"],
                           "hline": 0} for f in ("tth", "multih")],
               "panel_loc": "lower right", "xscale": "log", "xlabel": r"$D$, training events of the target",
               "legend_panel": 1, "legend": "upper right",   # the H H panel is empty above c = 0.3 (cold read: it hid t t~ H's bars)
               "ylim": ylim, "fixed_y": True, "ylabel": r"$\mathrm{median}_{\rm targets}\,c$"})
        out.append(os.path.basename(base))
    sc = {"qn": {**st6["qn"], "label": "fine-tuned, all quantum numbers", "marker": "o", "line": ""},
          "pid": {**st6["pid"], "label": "fine-tuned, PDG id, token", "marker": "s", "line": ""},
          "scr_qn": {"label": "from scratch, all quantum numbers", "color": "k", "marker": "h", "line": ""},
          "scr_pid": {"label": "from scratch, PDG id, token", "color": "k", "marker": "h", "open": True, "line": "", "ms": 9}}
    sc["qn_zs"] = {**st6["qn"], "label": "zero shot, all quantum numbers", "marker": "D", "open": True, "line": ""}
    sc["pid_zs"] = {**st6["pid"], "label": "zero shot, PDG id, token", "marker": "D", "open": True, "line": "", "ms": 8}
    zm = json.load(open(os.path.join(HERE, "data", "storyline4b.json")))["whole"]   # step 2's zero-shot m, same events
    drawn = {r["target"] for r in res["rows"] if r["call"] == "scr"}
    pt = lambda r, arm, x: {"panel": 0, "arm": arm, "x": x, "y": r["true"]["c"], "yerr": abs(r["true"]["c"] - r["true"]["c_R2"])}
    recs = [pt(r, r["arm"], r["m"]) for r in res["rows"] if r["call"] == "scr" and r["true"]["c"] is not None and r["m"]]
    recs += [pt(r, r["arm"] + "_zs", zm[r["target"]][r["arm"]][0]) for r in res["rows"]
             if r["call"] == "main" and r["D"] == "zs" and r["arm"] in ("qn", "pid") and r["target"] in drawn
             and r["true"]["c"] is not None]
    base = f"{figs}/s4b_copy_scratch{SUF}"
    pdraw({"kind": "panels", "out": base, "records": recs, "arms": sc, "panels": [{"label": "five targets"}],
           "panel_loc": "lower right", "xscale": "log", "ylim": _span([r["y"] for r in recs], [r["yerr"] for r in recs]),
           "xlabel": r"$m=\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$", "ylabel": CLAB})
    out.append(os.path.basename(base))
    return out



def copier(o):
    """D918's copy verdict on one summary cell, the zero-shot read's rule (results.tex par. 'The set of nearly-closest
    pretraining processes'): over the targets with the null defined, more nearer pretraining than nearer own truth and
    than the null"""
    od = o["outcomes_null_defined"]
    return od["pretraining"] > od["truth"] and od["pretraining"] > o["null_copy"]


def draw_sets():
    """step 11b (3b), D918's read on the fine-tunes from data/s4b_copy_sets.json, three pretrainings per figure
    (storyline4b.ARM_SPLIT): figs/s4b_copy_sets<tag>, the share of the family's targets whose prediction is nearer a
    pretraining process than its own truth (sets_of outcome 'pretraining') and the share whose prediction set shares a
    process with the truth's set, beside its chance share (each prediction set against the family's other targets'
    truth sets); figs/s4b_copy_cS<tag>, the pooled c_S (median over targets, 95% bootstrap); both with the from-scratch
    arms of the scratch call (no pretraining) on the family's drawn targets, as a range"""
    import storyline4b as S
    from s4bft_dsigma import arm_sets
    from tools.plot import draw as pdraw
    d = json.load(open(OUT_SETS))
    sm, rows = d["summary"], d["rows"]
    st6 = arm_sets()[0]
    figs = os.path.join(HERE, "figs")
    FAMS = ("tth", "multih")
    DODGE = (0.88, 1.0, 1.14)
    scr = lambda fam, D: [x for x in rows if x["call"] == "scr" and x["family"] == fam and x["D"] == D
                          and x["arm"] in ("scr_qn", "scr_pid")]
    out = []
    for tag, grp in S.ARM_SPLIT.items():
        arms = {**{a: {**st6[a], "marker": st6[a].get("marker", "o")} for a in grp},
                "scr_band": {"label": "from scratch, lowest to highest", "color": "0.5", "band": True},
                "chance": {"label": "sets shared by chance", "color": "k", "marker": "x", "line": ":", "key": True},
                "null": {"label": "truth's other half, nearer pretraining", "color": "k", "marker": "+", "line": ":"},
                "copier": {"label": "verdict: copies", "color": "k", "marker": "o", "open": True, "ms": 11,
                           "line": "", "key": True}}
        # rows: D918's three outcomes (nearer pretraining, in between, nearer own truth), then the overlap of the sets
        OUT_ROW = {"pretraining": 0, "undecided": 2, "truth": 4}
        recs = []
        for i, fam in enumerate(FAMS):
            for a, dx in zip(grp, DODGE):
                for D, x in XD.items():
                    o = sm[f"main/{fam}/{a}/{D}"]
                    for k, r in OUT_ROW.items():
                        recs.append({"panel": r + i, "arm": a, "x": x * dx, "y": o["outcomes"][k] / o["n"]})
                    recs.append({"panel": 6 + i, "arm": a, "x": x * dx, "y": o["overlap"] / o["n_sets"]})
                    if copier(o):
                        recs.append({"panel": i, "arm": "copier", "x": x * dx, "y": o["outcomes"]["pretraining"] / o["n"]})
            o0 = sm[f"main/{fam}/qn/zs"]   # the null: the truth's own other half judged a copy (the same for every arm and D)
            for x in XD.values():
                recs.append({"panel": i, "arm": "null", "x": x, "y": o0["null_copy"] / o0["null_defined"]})
            for D, x in XD.items():   # the chance share differs by arm (0.06-0.15): its median over the figure's arms, bars to their range
                ch = [sm[f"main/{fam}/{a}/{D}"]["overlap_chance"] / sm[f"main/{fam}/{a}/{D}"]["n_sets"] for a in grp]
                m = float(np.median(ch))
                recs.append({"panel": 6 + i, "arm": "chance", "x": x, "y": m, "yerr": [m - min(ch), max(ch) - m]})
            for D in ("d10", "d100", "d1000"):
                v = scr(fam, D)
                if v:
                    ov = [float(bool(x["overlap"])) for x in v if x["overlap"] is not None]
                    by = {}
                    for x in v:
                        by.setdefault(x["arm"], []).append(x)
                    for k, r in OUT_ROW.items():
                        f = [sum(y["outcome"] == k for y in g) / len(g) for g in by.values()]
                        recs.append({"panel": r + i, "arm": "scr_band", "x": XD[D], "y": float(np.mean(f)), "lo": min(f), "hi": max(f)})
                    fo = [sum(bool(y["overlap"]) for y in g) / len(g) for g in by.values()]
                    recs.append({"panel": 6 + i, "arm": "scr_band", "x": XD[D], "y": float(np.mean(ov)), "lo": min(fo), "hi": max(fo)})
        lab = {"tth": S.FAMILIES["tth"], "multih": S.FAMILIES["multih"]}
        pan = [{"label": f"{lab[f]}: {row}", "xticks": list(XD.values()), "xticklabels": ["zero\nshot", "10", "100", "1000"]}
               for row in ("nearer pretraining", "in between", "nearer own truth", "sets overlap") for f in FAMS]
        base = f"{figs}/s4b_copy_sets{tag}{SUF}"
        pdraw({"kind": "panels", "out": base, "records": recs, "arms": arms, "panels": pan, "ncols": 2,
               "panel_loc": "lower right", "xscale": "log", "xlabel": r"$D$, training events of the target",
               "legend_panel": 1, "legend": "upper right", "ylim": [-0.05, 1.3], "fixed_y": True,
               "ylabel": "share of targets"})
        out.append(os.path.basename(base))
        recs = []
        for i, fam in enumerate(FAMS):
            for a, dx in zip(grp, DODGE):
                for D, x in XD.items():
                    m = sm[f"main/{fam}/{a}/{D}"]["c_S"]
                    if m:
                        recs.append({"panel": i, "arm": a, "x": x * dx, "y": m[0], "yerr": [m[0] - m[1], m[2] - m[0]]})
            for D in ("d10", "d100", "d1000"):
                v = [x["c_S"] for x in scr(fam, D) if x["c_S"] is not None]
                if v:
                    recs.append({"panel": i, "arm": "scr_band", "x": XD[D], "y": float(np.median(v)), "lo": min(v), "hi": max(v)})
        base = f"{figs}/s4b_copy_cS{tag}{SUF}"
        pdraw({"kind": "panels", "out": base, "records": recs, "arms": {k: arms[k] for k in list(grp) + ["scr_band"]},
               "panels": [{"label": lab[f], "xticks": list(XD.values()), "xticklabels": ["zero\nshot", "10", "100", "1000"],
                           "hline": 0} for f in FAMS],
               "panel_loc": "lower right", "xscale": "log", "xlabel": r"$D$, training events of the target",
               "legend_panel": 1, "legend": "upper right",
               "ylim": _span([r["y"] - r["yerr"][0] if "yerr" in r else r["lo"] for r in recs] +
                             [r["y"] + r["yerr"][1] if "yerr" in r else r["hi"] for r in recs], [0] * (2 * len(recs))),
               "fixed_y": True, "ylabel": r"$\mathrm{median}_{\rm targets}\,c_S$"})
        out.append(os.path.basename(base))
    return out


def draw_cos():
    """step 11b: the chance alignment beside c_S (design revision 1): the median over targets of the cosine of the
    prediction's error q - t with P - t, over S_true's members against over the trained processes outside S_true,
    all quantum numbers, against D -> figs/s4b_copy_cos"""
    import storyline4b as S
    from tools.plot import draw as pdraw
    sm = json.load(open(OUT_SETS))["summary"]
    recs = []
    for i, fam in enumerate(("tth", "multih")):
        for k, dx in (("cos_in", 0.94), ("cos_out", 1.06)):
            for D, x in XD.items():
                m = sm[f"main/{fam}/qn/{D}"][k]
                if m:
                    recs.append({"panel": i, "arm": k, "x": x * dx, "y": m[0], "yerr": [m[0] - m[1], m[2] - m[0]]})
    base = os.path.join(HERE, "figs", f"s4b_copy_cos{SUF}")
    pdraw({"kind": "panels", "out": base, "records": recs,
           "arms": {"cos_in": {"label": r"$P\in S_{\rm true}$", "color": "blue", "marker": "o"},
                    "cos_out": {"label": r"$P\notin S_{\rm true}$", "color": "grey", "marker": "s", "line": "--"}},
           "panels": [{"label": S.FAMILIES[f], "xticks": list(XD.values()), "xticklabels": ["zero\nshot", "10", "100", "1000"],
                       "hline": 0} for f in ("tth", "multih")],
           "panel_loc": "lower right", "xscale": "log", "xlabel": r"$D$, training events of the target",
           "legend_panel": 1, "legend": "upper right", "ylim": [-1, 1], "fixed_y": True,
           "ylabel": r"$\mathrm{median}\,\langle q-t,P-t\rangle/(\|q-t\|\,\|P-t\|)$"})
    return [os.path.basename(base)]

def _span(y, e, pad=0.1):
    """[lo, hi] holding every point and its bar, a share pad of the span either side (cold read 2026-12-19: the
    default range ran -3.5 to 6 over data in -1.6 to 1.0)"""
    lo, hi = min(a - b for a, b in zip(y, e)), max(a + b for a, b in zip(y, e))
    return [lo - pad * (hi - lo), hi + pad * (hi - lo)]


def selftest():
    from mimic_measure import Profile, D2
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 1, (4000, 3))
    E = [np.linspace(0.1, 0.9, 9)] * 3
    t = np.sin(3 * x[:, 0]) + x[:, 1]
    P = Profile(x, t + 0.5 * x[:, 2] ** 2, E)
    w = Profile(x, np.zeros(len(x)), E).n.astype(float)
    for k in (0.0, 0.3, 1.0):   # a prediction moved a share k of the way to P plus an orthogonal-ish error
        q = t + k * 0.5 * x[:, 2] ** 2 + 0.05 * np.cos(7 * x[:, 0])
        T, Q = Profile(x, t, E), Profile(x, q, E)
        c = cfrac(D2(Profile(x, q - t, E), None, w), D2(T, P, w), D2(Q, P, w))
        # the direct projection: <q - t, P - t> / |P - t|^2 in D2's weighted, level-removed form, per observable
        num = den = 0.0
        for j in range(3):
            ww = w[j] / w[j].sum()
            a, b = Q.m[j] - T.m[j], P.m[j] - T.m[j]
            a, b = a - (ww * a).sum(), b - (ww * b).sum()
            num, den = num + (ww * a * b).sum(), den + (ww * b * b).sum()
        assert np.isclose(c, num / den), (k, c, num / den)
    assert abs(c - 1) < 0.1
    v = {"kept": ["A", "B"], "true": [1.0, 0.01], "true_replicate": [1.1, 0.02], "noise": 0.02, "resolution": 0.01,
         "x": {"cand": [0.5, 1.0], "cand_rep": [0.6, 1.0], "D_pred_truth": 0.5, "D_pred_truth_R2": 0.6}}
    assert np.isclose(copy_rows(v, "x", "A")["c"], 0.5) and copy_rows(v, "x", "B")["c"] is None
    # set_rows on a toy probe: S_true = {A, B} (within resolution 0.1 of A's 1.0), C outside
    v = {"kept": ["A", "B", "C"], "true": [1.0, 1.05, 3.0], "true_replicate": [1.0, 1.05, 3.0], "noise": 0.0,
         "resolution": 0.1, "P_true_replicate": "A",
         "x": {"cand": [0.6, 0.9, 3.0], "cand_rep": [0.6, 0.9, 3.0], "D_pred_truth": 0.4, "D_pred_truth_R2": 0.4,
               "resolution": 0.1, "P_pred_replicate": "A", "D_pred_Ppred_rep_bins": 0.6, "D_pred_truth_rep": 0.4}}
    r = set_rows(v, "x")
    # pooled: ((0.4 + 1.0 - 0.6)/2 + (0.4 + 1.05 - 0.9)/2) / (1.0 + 1.05)
    assert r["S_true"] == ["A", "B"] and np.isclose(r["c_S"], (0.4 + 0.275) / 2.05), r
    assert r["n_out"] == 1 and np.isclose(r["cos_out"], (0.4 + 3.0 - 3.0) / 2 / np.sqrt(0.4 * 3.0)) and r["outcome"] == "truth"
    cell = lambda t, p, n: {"outcomes_null_defined": {"truth": t, "undecided": 0, "pretraining": p}, "null_copy": n}
    assert copier(cell(6, 12, 0)) and not copier(cell(8, 6, 0)) and not copier(cell(3, 3, 0)) and not copier(cell(1, 2, 2))
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ds_fig", "sets_fig", "ds_fetch", "ds_read", "fetch", "fetch_all", "sets", "profile_count", "read", "profiles", "grid", "selftest"])
    {"ds_fig": lambda: print(ds_fig()), "sets_fig": lambda: print(draw_sets() + draw_cos()), "ds_fetch": ds_fetch, "ds_read": ds_read, "fetch": fetch, "fetch_all": lambda: fetch(True), "sets": sets, "profile_count": profile_count, "read": read, "profiles": profiles, "grid": lambda: print(draw_profiles()), "selftest": selftest}[ap.parse_args().cmd]()
