#!/usr/bin/env python3
"""KIT comparison at fixed other divergence variable, in the divergence-free bulk, with a relative error measure
(kit_benchmark step 37, D598). Eval-only: existing predictions.h5 of each run and the KIT files' truth, read on CC.

    python tools/kit_zoom.py collect     (a CPU job on CC; call again once it has ended to read it)
    python tools/kit_zoom.py plot [--figs analysis/kit_benchmark/figs/zoom]
    python tools/kit_zoom.py paper-med   -> figs/deck/kitvm_paper_{median,bulk}_med: the draft's KIT figures in median |ln ratio|

Per event D = log10 pred - log10 truth (|M|^2; t t~ one loop: |V|). Two measures of a set of events: MSE(D) and the
mean relative error <|10^D - 1|> = <|pred - true| / true>, unweighted (the largest amplitudes do not dominate it).
(a) Bulk core: bulk_test events with every singular variable above its cut; a variable's cut is the lower edge of the
    bins above which the truth's bulk median log10|M|^2 against log10 of it has local slope above half the limit
    exponent (soft -2, collinear -1, threshold -1); t t~ also sqrt s < 1739 GeV, the first Sudakov stratum's edge.
    Both measures also in bins of each variable over the whole bulk.
(b) Hard families binned in the family's singular variable (5 bins a decade) with the other divergence variable in a
    fixed band: u u~ g collinear at x in [0.45, 0.55], soft at angle y/x in [0.28, 0.32]; u u~ g g g->gg collinear at
    energy share z in [0.33, 0.37], q->qg collinear at the collinear gluon's x in [0.25, 0.35], soft at the softest
    gluon's min_i s_ig/(s x) in [0.14, 0.17]. t t~ has no second divergence variable (at fixed beta sqrt s is fixed,
    at high sqrt s beta = 1): its families keep every event.
(c) Every error is drawn as the median and the mean of |Delta|, Delta = pred/true - 1, and as MSE(ln), the draft's
    natural log (MSE(ln) = ln(10)^2 MSE(D)); medians of log|M|^2 in ln too.
Drawn arms (D604): the draft's KIT figures' (kit_vs_mlp paper figures, names and styles from kit_figures.MODELS):
transformer + asymptotic factor, transformer (uug hp1918, uugg hp0798, t t~ hp0131), the MLP on log invariants (t t~:
plus log(s_tt - 4 m_t^2)) and on raw invariants (our reruns, seeds 0-2: median over seeds of each per-seed number).
Collected, not drawn: the emission-scale transformers (searched, and at the factor's HPs: steps 37/38).
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DATA = os.path.join(ROOT, "analysis/kit_benchmark/data")
OUT = os.path.join(DATA, "kit_zoom.json")
PROCS = ["ee_uug_me2", "ee_uugg_me2", "ee_tt_virt_finite"]
MLP = "runs/kit_mlp/kit_A_{p}_n100000_t14400_mlpmlp_s{s}"
MLPR = "runs/kit_mlp/kit_A_{p}_n100000_t14400_mlpraw_s{s}"
RUNS = {"ee_uug_me2": {"factor": ["runs/kit/kit_A_ee_uug_me2_n100000_t1831_hpo_asym_cont"],
                       "emission": ["runs/kit_hpo_uug_T/trial_1493"],
                       "emis_m": ["runs/kit/kit_A_ee_uug_me2_n100000_t1831_hpo_emis_matched"],
                       "scratch": ["runs/kit_hpo_uug_plain/trial_1918"],
                       "MLP log": [MLP.format(p="ee_uug_me2", s=s) for s in range(3)],
                       "MLP raw": [MLPR.format(p="ee_uug_me2", s=s) for s in range(3)]},
        "ee_uugg_me2": {"factor": ["runs/kit/kit_A_ee_uugg_me2_n100000_t1831_hpo_asym_cont"],
                        "emission": ["runs/kit_hpo_uugg_T/trial_1196"],
                        "emis_m": ["runs/kit/kit_A_ee_uugg_me2_n100000_t1831_hpo_emis_matched"],
                        "scratch": ["runs/kit_hpo_uugg_plain/trial_0798"],
                        "MLP log": [MLP.format(p="ee_uugg_me2", s=s) for s in range(3)],
                        "MLP raw": [MLPR.format(p="ee_uugg_me2", s=s) for s in range(3)]},
        "ee_tt_virt_finite": {"factor": ["runs/kit/kit_A_ee_tt_virt_finite_n100000_t1831_hpo_asym_cont"],
                              "scratch": ["runs/kit_hpo_ttvirt_thr/trial_0131"],
                              "MLP thr": [MLP.format(p="ee_tt_virt_finite", s=s) for s in range(3)],
                              "MLP raw": [MLPR.format(p="ee_tt_virt_finite", s=s) for s in range(3)]},
        # step 39 (D600 (b)): the three arms at the plain search's best clean trial hp1668 (its scores copied lxplus -> CC)
        "fa_ee_ttg_me2": {"factor": ["runs/kit/kit_A_fa_ee_ttg_me2_n100000_t1831_hpo_asym_hp1668"],
                          "emis_m": ["runs/kit/kit_A_fa_ee_ttg_me2_n100000_t1831_hpo_emis_hp1668"],
                          "scratch": ["runs/kit_hpo_ttg_plain/trial_1668"]}}
# family -> (singular variable, other variable, its band)
FAMS = {"ee_uug": {"coll_y": ("y", "x", (0.45, 0.55)), "soft_x": ("x", "a", (0.28, 0.32))},
        "ee_uugg": {"coll_gg_y": ("ygg", "z", (0.33, 0.37)), "coll_qg_y": ("yqg", "xg", (0.25, 0.35)),
                    "soft_x": ("x", "a", (0.14, 0.17))},
        "ee_tt": {"threshold_beta": ("beta", None, None), "sudakov_sqrts": ("sqrts", None, None)},
        # t t~ g (step 39): soft at gluon-top 1 - cos in [0.8, 1.2] (uniform top direction in the pair frame), the
        # quasi-collinear family at x in [0.25, 0.35] (generated 0.2-0.4), the pair threshold has no second variable
        "fa_ee_ttg": {"soft_x": ("x", "ctg", (0.8, 1.2)), "coll_tg": ("ctg", "x", (0.25, 0.35)),
                      "threshold_beta": ("beta", None, None)}}
# bulk variable -> the limit's exponent of |M|^2 (None: an upper cut instead)
BULKV = {"ee_uug": {"x": -2, "y": -1}, "ee_uugg": {"x": -2, "ygg": -1, "yqg": -1},
         "ee_tt": {"beta": -1, "sqrts": None}, "fa_ee_ttg": {"x": -2}}
SQRTS_MAX = 1739.0

SITE = r'''
import json, os, sys
import numpy as np, h5py
sys.path.insert(0, ".")
from tools import kit_hardps as kh
RUNS, FAMS, BULKV, SQRTS_MAX = json.loads(sys.argv[1]), json.loads(sys.argv[2]), json.loads(sys.argv[3]), float(sys.argv[4])
NB = int(sys.argv[5]) if len(sys.argv) > 5 else 0   # the bulk read on bulk_test[:NB], NB < 0 its last -NB (0: all)
SB = slice(None) if NB == 0 else (slice(None, NB) if NB > 0 else slice(NB, None))
PD, NMIN = 5, 20
def dot(a, b):
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)
def variables(stem, p):
    P = p[:, 0] + p[:, 1]; s = dot(P, P); rs = np.sqrt(s)
    if stem == "ee_uug":
        q, qb, g = p[:, 2], p[:, 3], p[:, 4]
        x, y = 2 * g[:, 0] / rs, np.minimum(2 * dot(q, g), 2 * dot(qb, g)) / s
        return {"x": x, "y": y, "a": y / x}
    if stem == "ee_uugg":
        q, qb, g1, g2 = p[:, 2], p[:, 3], p[:, 4], p[:, 5]
        e = np.stack([g1[:, 0], g2[:, 0]], 1)
        ygg = 2 * dot(g1, g2) / s
        yqg = np.stack([2 * dot(a, g) / s for g in (g1, g2) for a in (q, qb)], 1)   # (q g1, qb g1, q g2, qb g2)
        gj = yqg.argmin(1) // 2                       # the gluon of the most collinear quark-gluon pair
        k = e.argmin(1)                               # the softer gluon
        xs = 2 * e.min(1) / rs
        ymin = np.where(k == 0, np.minimum(yqg[:, :2].min(1), ygg), np.minimum(yqg[:, 2:].min(1), ygg))
        return {"x": xs, "ygg": ygg, "yqg": yqg.min(1), "z": e.min(1) / e.sum(1),
                "xg": 2 * e[np.arange(len(e)), gj] / rs, "a": ymin / xs, "yqg4": yqg, "xg2": 2 * e / rs[:, None]}
    if stem == "fa_ee_ttg":   # tools/kit_ttg.py: x of the gluon, 1 - cos of its angle to the top, beta of the pair
        t, tb, g = p[:, 2], p[:, 3], p[:, 4]
        ctg = 1 - (t[:, 1:] * g[:, 1:]).sum(-1) / (np.linalg.norm(t[:, 1:], axis=1) * np.linalg.norm(g[:, 1:], axis=1))
        tt = t + tb
        return {"x": 2 * g[:, 0] / rs, "ctg": ctg, "beta": np.sqrt(np.clip(1 - 4 * dot(t, t) / dot(tt, tt), 1e-30, None))}
    t = p[:, 2]
    return {"beta": np.sqrt(np.clip(1 - 4 * dot(t, t) / s, 1e-30, None)), "sqrts": rs}
def measures(d):
    r = np.abs(10.0 ** d - 1)
    # lnmed: median |ln(pred/true)| = ln(10) median |D| (D636, preproc_settle's headline measure)
    return {"n": int(d.size), "mse": float(np.mean(d ** 2)), "rel": float(np.mean(r)), "relmed": float(np.median(r)),
            "med": float(np.median(d)), "lnmed": float(np.log(10.0) * np.median(np.abs(d)))}
def binned(v, t, preds, lo=None, nlin=0):
    # nlin > 0: nlin equal bins in v itself (a bulk variable spanning under a decade, the t t~ beta, gets as many bins
    # as the u u~ g (g) bulk figures' 5 a decade give them, 8)
    lv = v if nlin else np.log10(v)
    e = np.linspace(lv.min(), lv.max(), nlin + 1) if nlin else np.arange(np.floor(lv.min() * PD) / PD, lv.max() + 1.0 / PD, 1.0 / PD)
    i = np.clip(np.digitize(lv, e) - 1, 0, len(e) - 2) if nlin else np.digitize(lv, e) - 1
    up = (lambda z: float(z)) if nlin else (lambda z: float(10 ** z))
    r = {"vmin": float(v.min()), "vmax": float(v.max()), "lo": [], "hi": [], "x": [], "truth": [], "arms": {a: [{"pred": [], "mse": [], "rel": [], "relmed": [], "lnmed": [], "n": []} for _ in P]
                                                             for a, P in preds.items()}}
    for b in range(len(e) - 1):
        m = i == b
        if m.sum() < NMIN:
            continue
        r["lo"].append(up(e[b])); r["hi"].append(up(e[b + 1]))
        r["x"].append(float(np.median(v[m]))); r["truth"].append(float(np.median(t[m])))
        for a, P in preds.items():
            for j, q in enumerate(P):
                M = measures(q[m] - t[m])
                o = r["arms"][a][j]
                o["pred"].append(float(np.median(q[m]))); o["mse"].append(M["mse"]); o["rel"].append(M["rel"])
                o["relmed"].append(M["relmed"]); o["lnmed"].append(M["lnmed"]); o["n"].append(M["n"])
    return r
out = {}
for proc, arms in RUNS.items():
    stem, tk = (proc[:-4], "log10_me2") if proc.endswith("_me2") else ("ee_tt", "log10_abs_" + proc[len("ee_tt_"):])
    o = out[proc] = {"missing": [], "check": {}, "fams": {}, "bulk_bins": {}, "cuts": {}, "bulk_first": NB}
    H = {}
    for a, dirs in arms.items():
        H[a] = []
        for d in dirs:
            f = d + "/kit_benchmark/predictions.h5"
            if os.path.exists(f):
                H[a].append(h5py.File(f, "r"))
            else:
                o["missing"].append(d)
        if not H[a]:
            del H[a]
    with h5py.File(kh.h5_path(stem), "r") as T:
        g = T["bulk_test"]["bulk"]
        V, t = variables(stem, g["momenta"][SB]), g[tk][SB]
        preds = {a: [P["bulk_test"]["bulk"][tk][SB] for P in Ps] for a, Ps in H.items()}
        keep = np.ones(len(t), bool)
        if stem == "ee_tt":   # the bulk figure's beta: 8 linear bins (the 5-a-decade grid gives 4 over 0.27-0.98)
            o["bulk_lin"] = {"beta": binned(V["beta"], t, preds, nlin=8)}
        for v, ex in BULKV[stem].items():
            b = o["bulk_bins"][v] = binned(V[v], t, preds)
            if ex is None:
                o["cuts"][v] = ["max", SQRTS_MAX]
                keep &= V[v] < SQRTS_MAX
                continue
            lx, ly = np.log10(b["x"]), np.array(b["truth"])
            sl = np.diff(ly) / np.diff(lx)
            low = np.flatnonzero(sl < ex / 2.0)
            cut = b["lo"][low[-1] + 1] if low.size else b["lo"][0]
            o["cuts"][v] = ["min", cut, sl.round(3).tolist()]
            keep &= V[v] >= cut
        o["core"] = {"n": int(keep.sum()), "frac": float(keep.mean()),
                     "arms": {a: [measures(q[keep] - t[keep]) for q in P] for a, P in preds.items()}}
        o["bulk"] = {a: [measures(q - t) for q in P] for a, P in preds.items()}
        for fam, (sv, ov, band) in FAMS[stem].items():
            sts = sorted(s for s in T["hard_test"] if s.startswith(fam + "_"))
            Vh = {}
            for s in sts:
                for k, x in variables(stem, T["hard_test"][s]["momenta"][:]).items():
                    Vh.setdefault(k, []).append(x)
            Vh = {k: np.concatenate(x) for k, x in Vh.items()}
            x = np.concatenate([T["hard_test"][s]["singular_var"][:] for s in sts])
            th = np.concatenate([T["hard_test"][s][tk][:] for s in sts])
            ph = {a: [np.concatenate([P["hard_test"][s][tk][:] for s in sts]) for P in Ps] for a, Ps in H.items()}
            # every event of each KIT hard_test stratum, as evaluate.py scores it (read by `kept`)
            o.setdefault("strata", {}).update({s: {a: [measures(P["hard_test"][s][tk][:] - T["hard_test"][s][tk][:]) for P in Ps]
                                                   for a, Ps in H.items()} for s in sts})
            if ov == "xg":   # the file's collinear pair: the quark-gluon pair whose s_qg/s is its singular_var
                j = np.argmin(np.abs(np.log(Vh["yqg4"] / x[:, None])), 1)
                Vh["yqg"], Vh["xg"] = Vh["yqg4"][np.arange(len(x)), j], Vh["xg2"][np.arange(len(x)), j // 2]
                o["check_min_pair"] = float(np.mean(j != Vh["yqg4"].argmin(1)))
            o["check"][fam] = float(np.max(np.abs(Vh[sv] / x - 1)))   # our variable against the file's singular_var
            o["fams"][fam] = {"all": binned(x, th, ph)}
            if ov is not None:
                m = (Vh[ov] >= band[0]) & (Vh[ov] <= band[1])
                o["fams"][fam]["band"] = binned(x[m], th[m], {a: [q[m] for q in P] for a, P in ph.items()})
                o["fams"][fam]["band_frac"] = float(m.mean())
                # the deepest decade of the family against the other variable: 8 equal bins over its 1-99% range
                d = x < 10 ** (np.floor(np.log10(x.min()) + 1e-9) + 1)
                w = Vh[ov][d]
                e = np.linspace(*np.quantile(w, [0.01, 0.99]), 9)
                i = np.clip(np.digitize(w, e) - 1, 0, 7)
                sc = o["fams"][fam]["scan"] = {"var": ov, "deep": [float(x[d].min()), float(x[d].max())], "x": [], "n": [],
                                               "arms": {a: [{"mse": [], "rel": [], "relmed": []} for _ in P] for a, P in ph.items()}}
                for b in range(8):
                    mb = i == b
                    if mb.sum() < NMIN:
                        continue
                    sc["x"].append(float(np.median(w[mb]))); sc["n"].append(int(mb.sum()))
                    for a, P in ph.items():
                        for j, q in enumerate(P):
                            M = measures(q[d][mb] - th[d][mb])
                            sc["arms"][a][j]["mse"].append(M["mse"]); sc["arms"][a][j]["rel"].append(M["rel"]); sc["arms"][a][j]["relmed"].append(M["relmed"])
print("KITZOOM " + json.dumps(out))
'''


# preproc_settle's one-seed bars (design review 2026-11-29): the three-seed spread of median |ln ratio| of one LLoCa
# setup on u ubar g, 1e5 bulk events (finetune_mechanism D539: batch 2048, 1953 steps, each arm's own searched trial for
# d539u, hp1333 for d539s; seed 42 of d539u is its search's chosen trial). d539s blew up in seeds 43, 44 of "off"
# (d539s.json blowups): listed apart by the reader, never pooled
_D5U = {"off": ["ftmech_d539_uug_1e5_off_b2048/trial_0020", "ftmech_d539_uug_1e5_off_b2048_s43", "ftmech_d539_uug_1e5_off_b2048_s44"],
        "eps1e-8": ["ftmech_d539_uug_1e5_eps1e-8_b2048/trial_1812", "ftmech_d539_uug_1e5_eps1e-8_b2048_s43",
                    "ftmech_d539_uug_1e5_eps1e-8_b2048_s44"]}
SPREAD_RUNS = {"ee_uug_me2": {**{f"d539u {a}": ["runs/" + r for r in v] for a, v in _D5U.items()},
                              **{f"d539s {a}": [f"runs/ftmech_d539s_uug_1e5_{a}_s{sd}" for sd in (42, 43, 44)]
                                 for a in ("off", "eps1e-8")}}}
SPREAD_OUT = os.path.join(DATA, "kit_zoom_spread.json")


def collect(runs=None, out=OUT, marker="KITZOOM", site="ccin2p3", bulk_first=0, job=None):
    from analysis.common.readers import site_python
    import shlex
    args = [shlex.quote(json.dumps(x)) for x in (runs or RUNS, FAMS, BULKV)] + [str(SQRTS_MAX), str(int(bulk_first))]
    d = site_python(SITE, args, marker, site=site, timeout=3000, job=job)
    json.dump(d, open(out, "w"))
    print(f"-> {out}")


def spread(key="lnmed"):   # key="mse": the same spread in log-MSE (a reference kept only as evaluate.py scores)
    """per arm of SPREAD_RUNS: median |ln ratio| of each seed on the bulk core, the whole bulk and each family's deepest
    bin (in its band), and max/min over the seeds that count: a d539u arm's seed 42 is its search's chosen trial (the
    lowest validation of 16, biased low) and is left out; a run that blew up (d539s.json/d539u.json blowups: validation
    above 10x its best so far, D398) is listed apart with the evaluation where it first did, never in max/min"""
    if not os.path.exists(SPREAD_OUT):
        collect(SPREAD_RUNS, SPREAD_OUT)
    d = json.load(open(SPREAD_OUT))
    fm = os.path.join(ROOT, "analysis/finetune_mechanism/data")
    blown = {}
    for tag in ("d539s", "d539u"):
        j, raw = json.load(open(os.path.join(fm, f"{tag}.json"))), json.load(open(os.path.join(fm, f"{tag}_raw.json")))
        for k in j.get("blowups", []):
            c = np.array(raw[k]["val_mse_curve"], float)
            blown[f"{tag}|{k}"] = int(np.argmax(c > 10 * np.minimum.accumulate(c)))   # first evaluation past 10x
    res = {}
    for p, o in d.items():
        for a in o["bulk"]:
            tag, arm = a.split()
            seeds = [42, 43, 44]
            keep = [i for i, sd in enumerate(seeds) if not (tag == "d539u" and sd == 42)
                    and f"{tag}|uug|1e5|{arm}|{sd}" not in blown]
            apart = {sd: blown[f"{tag}|uug|1e5|{arm}|{sd}"] for sd in seeds if f"{tag}|uug|1e5|{arm}|{sd}" in blown}
            rows = {"core": [r[key] for r in o["core"]["arms"][a]], "bulk": [r[key] for r in o["bulk"][a]]}
            for f, F in o["fams"].items():
                rows[f] = [r[key][0] for r in F.get("band", F["all"])["arms"][a]]
            bad = {k: v for k, v in rows.items() if not all(np.isfinite(v[i]) for i in keep)}
            assert not bad, f"{p}|{a}: non-finite counted seed values (an empty bin?) {bad}"   # NaN would slip through max/min
            res[f"{p}|{a}"] = {"counted_seeds": [seeds[i] for i in keep], "blown_up_at_eval": apart,
                               **{k: {"seeds": v, "max_over_min": float(max(v[i] for i in keep) / min(v[i] for i in keep))
                                      if len(keep) > 1 else None} for k, v in rows.items()}}
    for k, v in res.items():
        print(k, "seeds", v["counted_seeds"], "blown up (seed: eval)", v["blown_up_at_eval"],
              " ".join(f"{r}={x['max_over_min']:.2f}" if x["max_over_min"] else f"{r}=n/a"
                       for r, x in v.items() if isinstance(x, dict) and "seeds" in x))
    print("SPREAD " + json.dumps(res))
    # the bars (last JSON line, tools/verify_claims.py): the widest counted spread over the arms, core, whole bulk, hard bins
    sp = [(r, x["max_over_min"]) for v in res.values() for r, x in v.items() if isinstance(x, dict) and x.get("max_over_min")]
    print(json.dumps({"bar": {"core": max((m for r, m in sp if r == "core"), default=None), "bulk": max((m for r, m in sp if r == "bulk"), default=None),
                              "hard": max((m for r, m in sp if r not in ("core", "bulk")), default=None)}}))


def _seedmed(rows, k):
    """per-bin value k of one arm: its one run, or the median over its seeds"""
    return np.median(np.array([r[k] for r in rows], float), axis=0)


VLAB = {"x": r"soft gluon $x=2E_g/\sqrt{s}$", "y": r"collinear $y=s_{qg}/s$",
        "ygg": r"gluon-gluon collinear $y=s_{gg}/s$", "yqg": r"quark-gluon collinear $y=s_{qg}/s$",
        "beta": r"top velocity $\beta$", "sqrts": r"$\sqrt{s}$ [GeV]",
        "a": r"gluon angle $\min_i s_{ig}/(s\,x)$", "z": r"gluon energy share $z=E_{\rm soft}/(E_{\rm soft}+E_{\rm hard})$",
        "xg": r"collinear gluon $x_g=2E_g/\sqrt{s}$"}
VLAB_UUG = dict(VLAB, a=r"gluon angle $y/x$, $y=\min s_{qg}/s$", x=r"gluon energy $x=2E_g/\sqrt{s}$")
# the draft's natural log (Sec. 7, kit_vs_mlp paper figures): MSE(ln) = ln(10)^2 MSE(log10), medians ln(10) log10
LN = float(np.log(10))
SCALE = {"rel": 1.0, "relmed": 1.0, "mse": LN ** 2}
CAP = {"rel": 1e6, "relmed": 1e6, "mse": 1e200}
MEAS = {"relmed": r"median $|\Delta|$, $\Delta=|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true}-1$",
        "rel": r"mean $|\Delta|$, $\Delta=|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true}-1$",
        "mse": r"MSE$(\log|\mathcal{M}|^2)$"}
MEAS_TT = {"relmed": r"median $|\Delta|$, $\Delta=V_{\rm pred}/V_{\rm true}-1$",
           "rel": r"mean $|\Delta|$, $\Delta=V_{\rm pred}/V_{\rm true}-1$", "mse": r"MSE$(\log|V|)$"}
CUT = "divergence-free cut"
# the draft's arms in its legend order (kit_vs_mlp.PAPER_ORDER), D604: the emission-scale arms are collected, not drawn
ORDER = ["factor", "scratch", "MLP log", "MLP thr", "MLP raw"]
ORDER_EMIS = ["factor", "emis_m", "emission", "scratch"]   # the factor-vs-emission-scale figures (steps 37/38)
# t t~ g (step 39): all three arms at one HP point, so the emission-scale arm is drawn under its plain name
TTG_STYLE = {"emis_m": "emission"}
PROCESS_TTG = r"$e^+e^-\to t\bar t g$"
XLAB_TTG = {"soft_x": r"soft gluon $x=2E_g/\sqrt{s}$", "coll_tg": r"gluon-top angle $1-\cos\theta_{tg}$",
            "threshold_beta": r"$t\bar t$ pair velocity $\beta$", "bulk_x": r"bulk, gluon $x=2E_g/\sqrt{s}$"}


def _arms(p):
    from tools.kit_figures import model_style
    return {a: model_style(a) for a in ORDER if a in RUNS[p]}


def _panels(ps, axs, rows, xlab, ylab, proc, logx=True, cap=1e200):
    """one panel per (x, {arm: y}) row, every arm in ORDER's style"""
    from matplotlib.ticker import NullFormatter
    from tools.kit_figures import clip_plot, off_entry
    from tools.kit_vs_mlp import PAPER_OFF
    for ax, (x, ys, extra) in zip(axs, rows):
        fin = [v for a in ys["y"] for v in np.ravel(ys["y"][a]) if np.isfinite(v)]
        # above `cap` a value sits on the top edge, hollow (the draft's convention for off-scale medians): |Delta| beyond
        # 1e6 (an overshoot by six decades, up to 10^231 for the raw-invariant MLP at 45 TeV) and any overflow
        hi = min(10 * max(fin), cap) if fin else 1.0
        off = False
        for a, (name, c, mk, ls) in ys["sty"].items():
            if a in ys["y"]:
                off |= clip_plot(ax, x, ys["y"][a], 0, hi, None, color=c, marker=mk, ls=ls, label=name)
        if off:
            off_entry(ax, PAPER_OFF)
        if extra:
            extra(ax)
        if logx:
            ax.set_xscale("log"); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_yscale("log")
        ax.set_xlabel(xlab(ax)); ax.set_ylabel(ylab)
        ps.process_label(ax, proc, loc="upper right")


def plot(figs):
    import plot_style as ps
    from matplotlib.ticker import NullFormatter
    from tools.kit_figures import XLAB, model_style
    from tools.kit_vs_mlp import PROCESS, _grid, _legend
    os.makedirs(figs, exist_ok=True)
    d = json.load(open(OUT))
    written = []
    for p in PROCS:
        o, sty = d[p], _arms(p)
        meas = MEAS_TT if p.startswith("ee_tt") else MEAS
        vl = VLAB_UUG if p == "ee_uug_me2" else VLAB
        print(f"{p}: missing {o['missing']}; variable check {o['check']}; cuts "
              + "; ".join(f"{v} {c[0]} {c[1]:.3g}" for v, c in o["cuts"].items())
              + f"; core {o['core']['n']} events ({100 * o['core']['frac']:.1f}% of the bulk)")
        for a, rows in o["core"]["arms"].items():
            b = o["bulk"][a]
            print(f"  CORE {p} {a}: rel {_seedmed(rows, 'rel'):.3g} (median {_seedmed(rows, 'relmed'):.3g}) "
                  f"mse {_seedmed(rows, 'mse'):.3g} | whole bulk rel {_seedmed(b, 'rel'):.3g} mse {_seedmed(b, 'mse'):.3g}")
        fams = list(o["fams"])
        key = lambda f: "band" if "band" in o["fams"][f] else "all"
        for m, ylab in meas.items():
            # (a) the bulk binned in each singular variable, the cut marked
            vs = list(o["bulk_bins"])
            fig, axs, spare = _grid(len(vs))
            rows = []
            for v in vs:
                b = o["bulk_bins"][v]
                cut = o["cuts"][v][1]
                rows.append((b["x"], {"sty": sty, "y": {a: SCALE[m] * _seedmed(r, m) for a, r in b["arms"].items()}},
                             lambda ax, cut=cut: ax.axvline(cut, color="0.5", ls=":", label=CUT)))
            _panels(ps, axs, rows, lambda ax, it=iter(vs): vl[next(it)], ylab, PROCESS[p], cap=CAP[m])
            _legend(axs, spare, PROCESS[p], (0, "upper left"))
            written.append(ps.save(fig, os.path.join(figs, f"kitzoom_bulk_{m}_{p}")))
            # (b, c) every family per bin of its singular variable, the other variable in its band
            fig, axs, spare = _grid(len(fams))
            rows = []
            for f in fams:
                b = o["fams"][f][key(f)]
                ys = {a: SCALE[m] * _seedmed(r, m) for a, r in b["arms"].items()}
                rows.append((b["x"], {"sty": sty, "y": ys}, None))
                for a, y in ys.items():
                    print(f"  {m.upper()} {p} {f} {key(f)} {a}: " + " ".join(f"{x:.2g}:{v:.3g}" for x, v in zip(b["x"], y)))
            _panels(ps, axs, rows, lambda ax, it=iter(fams): XLAB.get(next(it), ""), ylab, PROCESS[p], cap=CAP[m])
            _legend(axs, spare, PROCESS[p], (0, "upper right"))
            written.append(ps.save(fig, os.path.join(figs, f"kitzoom_fam_{m}_{p}")))
            # the deepest decade of each family against its other variable (the soft-collinear corners)
            sf = [f for f in fams if "scan" in o["fams"][f]]
            if sf:
                fig, axs, spare = _grid(len(sf))
                rows = []
                for f in sf:
                    sc = o["fams"][f]["scan"]
                    ys = {a: SCALE[m] * _seedmed(r, m) for a, r in sc["arms"].items()}
                    rows.append((sc["x"], {"sty": sty, "y": ys}, None))
                    for a, y in ys.items():
                        print(f"  SCAN {m} {p} {f} deepest {sc['deep'][0]:.1e}-{sc['deep'][1]:.1e} vs {sc['var']} {a}: "
                              + " ".join(f"{x:.2g}:{v:.3g}" for x, v in zip(sc["x"], y)))
                _panels(ps, axs, rows, lambda ax, it=iter(sf): vl[o["fams"][next(it)]["scan"]["var"]], ylab, PROCESS[p],
                        logx=False, cap=CAP[m])
                _legend(axs, spare, PROCESS[p], (0, "upper left"))
                written.append(ps.save(fig, os.path.join(figs, f"kitzoom_scan_{m}_{p}")))
        # the medians at fixed other variable
        if any(key(f) == "band" for f in fams):
            fig, axs, spare = _grid(len(fams))
            for ax, f in zip(axs, fams):
                b = o["fams"][f][key(f)]
                name, c, _, ls = model_style("truth")
                ax.plot(b["x"], LN * np.asarray(b["truth"]), color=c, ls=ls, label=name)
                for a, (name, c, mk, ls) in sty.items():
                    if a in b["arms"]:
                        ax.plot(b["x"], LN * _seedmed(b["arms"][a], "pred"), color=c, marker=mk, ls=ls, label=name)
                ax.set_xscale("log"); ax.xaxis.set_minor_formatter(NullFormatter())
                ax.set_xlabel(XLAB.get(f, f)); ax.set_ylabel(r"median $\log|\mathcal{M}|^2$")
                ps.process_label(ax, PROCESS[p], loc="upper right")
            _legend(axs, spare, PROCESS[p], (0, "lower left"))
            written.append(ps.save(fig, os.path.join(figs, f"kitzoom_median_{p}")))
    # the draft's median figure (kit_vs_mlp kitvm_paper_median: u u~ g collinear and soft, t t~ high energy in TeV and
    # threshold, whole strata) with median |Delta| in place of the median log|M|^2 (D604)
    fig, axs = ps.figure(ncols=2, nrows=2)
    axs = list(np.ravel(axs))
    for i, (p, fs) in enumerate((("ee_uug_me2", ("coll_y", "soft_x")), ("ee_tt_virt_finite", ("sudakov_sqrts", "threshold_beta")))):
        rows = []
        for f in fs:
            b = d[p]["fams"][f]["all"]
            sx = 1e-3 if f == "sudakov_sqrts" else 1.0
            rows.append((sx * np.asarray(b["x"]), {"sty": _arms(p), "y": {a: _seedmed(r, "relmed") for a, r in b["arms"].items()}}, None))
        labs = iter(fs)
        _panels(ps, axs[2 * i:2 * i + 2], rows, lambda ax: (lambda f: r"$\sqrt{s}$ [TeV]" if f == "sudakov_sqrts" else XLAB[f])(next(labs)),
                (MEAS_TT if p.startswith("ee_tt") else MEAS)["relmed"], PROCESS[p], cap=CAP["relmed"])
    axs[2].set_xticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
    from tools.kit_vs_mlp import LEG_PT, PAPER_OFF
    for i in (1, 3):   # one legend per process row, as the draft's
        hl = {}
        for a in axs[i - 1:i + 1]:
            for h, l in zip(*a.get_legend_handles_labels()):
                hl.setdefault(l, h)
        if PAPER_OFF in hl:
            hl[PAPER_OFF] = hl.pop(PAPER_OFF)
        ps.legend(axs[i], "lower left", handles=list(hl.values()), labels=list(hl), fontsize=LEG_PT)
    written.append(ps.save(fig, os.path.join(figs, "kitzoom_paper_relmed")))
    # D598/D600: factor vs emission scales, at the factor's HPs (step 38) and at their own search's (step 37), the plain
    # transformer beside; every family at fixed other variable, median |Delta| and MSE(ln)
    from tools.kit_figures import model_style as _ms
    for p in ("ee_uug_me2", "ee_uugg_me2"):
        o = d[p]
        sty = {a: _ms(a) for a in ORDER_EMIS if a in RUNS[p]}
        fams = list(o["fams"])
        for m in ("relmed", "mse"):
            fig, axs, spare = _grid(len(fams))
            rows = [(o["fams"][f]["band"]["x"], {"sty": sty, "y": {a: SCALE[m] * _seedmed(r, m) for a, r in
                     o["fams"][f]["band"]["arms"].items() if a in sty}}, None) for f in fams]
            _panels(ps, axs, rows, lambda ax, it=iter(fams): XLAB.get(next(it), ""), MEAS[m], PROCESS[p], cap=CAP[m])
            _legend(axs, spare, PROCESS[p], (0, "upper right"))
            written.append(ps.save(fig, os.path.join(figs, f"kitzoom_emis_{m}_{p}")))
        for a in sty:
            if a in o["core"]["arms"]:
                print(f"  EMIS {p} {a}: core relmed {_seedmed(o['core']['arms'][a], 'relmed'):.3g} mse(ln) "
                      f"{LN ** 2 * _seedmed(o['core']['arms'][a], 'mse'):.3g} | bulk mse(ln) {LN ** 2 * _seedmed(o['bulk'][a], 'mse'):.3g}")
    # step 39 (D600 (b)): t t~ g, the three arms at one HP point (the plain search's best clean trial): every family at
    # fixed other variable (the pair threshold has none: at fixed sqrt s its beta fixes x) and the bulk binned in x,
    # median |Delta| and MSE(ln); then the median log|M|^2 against each limit variable beside the truth
    p = "fa_ee_ttg_me2"
    if p in d:
        o = d[p]
        sty = {a: _ms(TTG_STYLE.get(a, a)) for a in ("factor", "emis_m", "scratch") if a in o["bulk"]}
        fams = [f for f in ("soft_x", "coll_tg", "threshold_beta") if f in o["fams"]]
        key = lambda f: "band" if "band" in o["fams"][f] else "all"
        print(f"{p}: missing {o['missing']}; variable check {o['check']}; core {o['core']['n']} events "
              f"({100 * o['core']['frac']:.1f}%), cut x >= {o['cuts']['x'][1]:.3g}")
        for a in sty:
            print(f"  TTG {a}: core relmed {_seedmed(o['core']['arms'][a], 'relmed'):.3g} mse(ln) "
                  f"{LN ** 2 * _seedmed(o['core']['arms'][a], 'mse'):.3g} | bulk relmed {_seedmed(o['bulk'][a], 'relmed'):.3g} "
                  f"mse(ln) {LN ** 2 * _seedmed(o['bulk'][a], 'mse'):.3g}")
        for m in ("relmed", "mse"):
            fig, axs, spare = _grid(len(fams) + 1)
            rows = []
            for f in fams:
                b = o["fams"][f][key(f)]
                ys = {a: SCALE[m] * _seedmed(r, m) for a, r in b["arms"].items() if a in sty}
                rows.append((b["x"], {"sty": sty, "y": ys}, None))
                for a, y in ys.items():
                    print(f"  TTG {m} {f} {key(f)} {a}: " + " ".join(f"{x:.2g}:{v:.3g}" for x, v in zip(b["x"], y)))
            b = o["bulk_bins"]["x"]
            rows.append((b["x"], {"sty": sty, "y": {a: SCALE[m] * _seedmed(r, m) for a, r in b["arms"].items() if a in sty}},
                         lambda ax, cut=o["cuts"]["x"][1]: ax.axvline(cut, color="0.5", ls=":", label=CUT)))
            labs = iter([XLAB_TTG[f] for f in fams] + [XLAB_TTG["bulk_x"]])
            _panels(ps, axs, rows, lambda ax: next(labs), MEAS[m], PROCESS_TTG, cap=CAP[m])
            _legend(axs, spare, PROCESS_TTG, (0, "upper right"))
            written.append(ps.save(fig, os.path.join(figs, f"kitzoom_ttg_{m}")))
        fig, axs, spare = _grid(len(fams))
        for ax, f in zip(axs, fams):
            b = o["fams"][f][key(f)]
            name, c, _, ls = model_style("truth")
            ax.plot(b["x"], LN * np.asarray(b["truth"]), color=c, ls=ls, label=name)
            for a, (name, c, mk, ls) in sty.items():
                ax.plot(b["x"], LN * _seedmed(b["arms"][a], "pred"), color=c, marker=mk, ls=ls, label=name)
            ax.set_xscale("log"); ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel(XLAB_TTG[f]); ax.set_ylabel(r"median $\log|\mathcal{M}|^2$")
            ps.process_label(ax, PROCESS_TTG, loc="upper right")
        _legend(axs, spare, PROCESS_TTG, (0, "lower left"))
        written.append(ps.save(fig, os.path.join(figs, "kitzoom_ttg_median")))
    # the core, every process: both measures side by side
    fig, (a1, a2) = ps.figure(ncols=2)
    for k in ORDER:
        name, c, mk, _ = model_style(k)
        for ax, m in ((a1, "relmed"), (a2, "mse")):
            pts = [(i, SCALE[m] * _seedmed(d[p]["core"]["arms"][k], m)) for i, p in enumerate(PROCS) if k in d[p]["core"]["arms"]]
            if pts:
                ax.plot(*zip(*pts), ls="", color=c, marker=mk, label=name)
    for ax, lab in ((a1, MEAS["relmed"]), (a2, MEAS["mse"])):
        ax.set_yscale("log"); ax.set_xticks(range(len(PROCS)))
        ax.set_xticklabels([r"$u\bar ug$", r"$u\bar ugg$", r"$t\bar t$ 1L"]); ax.set_xlim(-0.5, len(PROCS) - 0.5)
        ax.set_ylabel(lab)
    ps.legend(a1, "upper left", fontsize=ps.LEGEND_MIN_PT)
    ps.make_room(a1)
    written.append(ps.save(fig, os.path.join(figs, "kitzoom_core")))
    for w in written:
        print("FIGURE", w)


def _ln(rows):
    """median |ln ratio| of one arm's rows, when the collection has it (collections before preproc_settle step 7 do not)"""
    return {"lnmed": float(_seedmed(rows, "lnmed"))} if "lnmed" in rows[0] else {}


def summary():
    """the numbers of docs/results.tex (tools/verify_claims.py reads the last JSON line), per process and arm, in the
    draft's natural log: MSE(ln) and median |Delta| on the bulk core and the whole bulk, and in each family's deepest
    bin (other variable in its band where the family has one; Sudakov: the highest sqrt s bin)"""
    d = json.load(open(OUT))
    out = {}
    for p, o in d.items():
        for a in o["bulk"]:
            r = out.setdefault(p, {})[a.replace(" ", "_")] = {   # a claim key has no spaces
                "core": {"mse": LN ** 2 * _seedmed(o["core"]["arms"][a], "mse"), "relmed": _seedmed(o["core"]["arms"][a], "relmed"),
                         **_ln(o["core"]["arms"][a])},
                "bulk": {"mse": LN ** 2 * _seedmed(o["bulk"][a], "mse"), "relmed": _seedmed(o["bulk"][a], "relmed"),
                         **_ln(o["bulk"][a])}}
            for f, F in o["fams"].items():   # <family>: in its band (where it has one), <family>_all: every event
                i = -1 if f.startswith("sudakov") else 0
                for k, b in ((f, F.get("band", F["all"])), (f + "_all", F["all"])):
                    r[k] = {"x": b["x"][i], "mse": float(LN ** 2 * _seedmed(b["arms"][a], "mse")[i]),
                            "relmed": float(_seedmed(b["arms"][a], "relmed")[i]),
                            **({"lnmed": float(_seedmed(b["arms"][a], "lnmed")[i])} if "lnmed" in b["arms"][a][0] else {})}
        out[p]["core_frac"] = o["core"]["frac"]
    print(json.dumps(out, default=float))


def stability():
    """the largest validation jump of every KIT run with a mu-MSE curve (kit_curves*.json, 50 evaluations): J =
    max_t val_t / min_{s<=t} val_s, where it sits, the final over the best value, and the blow-up verdict
    (tools/kit_curves.py blowup: validation and training together; 'no train curve' where the collection kept none).
    NLL curves (negative values) are skipped: their ratios mean nothing."""
    import glob
    from tools.kit_curves import blowup
    rows = {}
    for f in sorted(glob.glob(os.path.join(DATA, "kit_curves*.json"))):
        d = json.load(open(f))
        for k, r in (d.items() if isinstance(d, dict) else []):
            if not isinstance(r, dict) or "val" not in r:
                continue
            v = np.array([x for x in r["val"] if x is not None], float)
            if len(v) < 10 or (v <= 0).any():
                continue
            q = v / np.minimum.accumulate(v)
            t = r.get("train")
            # a training curve at or below zero (a signed NLL) cannot be read by the ratio rule: none, as blowup refuses it
            t = None if t is None or None in t or min(t) <= 0 else t
            verdict = blowup(v, t)["verdict"]   # validation read with training
            rows[k] = (os.path.basename(f), len(v), float(q.max()), int(q.argmax()), float(v.min()), float(v[-1] / v.min()),
                       verdict)
    for k, (f, n, j, at, best, last, verdict) in sorted(rows.items()):
        print(f"JUMP {k:75s} {j:8.2f}x at eval {at:2d}/{n}  best {best:.2e}  last/best {last:.2f}  {verdict}  ({f})")
    json.dump(rows, open(os.path.join(DATA, "kit_stability.json"), "w"), indent=0)


LNMED = {"me2": r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$",
         "virt": r"$\mathrm{med}\,|\log(|V|_{\rm pred}/|V|_{\rm true})|$"}


def paper_med(figs):
    """the draft's two KIT figures (kit_vs_mlp kitvm_paper_median, kitvm_paper_bulk; Sec. 7) in the median of
    |ln(pred/true)| (D714): the same four panels (u u~ g collinear and soft, t t~ one loop high energy in TeV and
    threshold, whole strata) and the bulk per process, from kit_zoom.json (bins of a fifth of a decade, where the
    median figure's KIT bins are a quarter); the MLPs are our reruns, median over seeds 0-2 (the bulk figure's MSE took
    Bakar's own evaluation, whose per-event predictions we do not have)"""
    import plot_style as ps
    from tools.kit_vs_mlp import LEG_PT, PROCESS
    d = json.load(open(OUT))
    out = []
    fig, axs = ps.figure(ncols=2, nrows=2)
    axs = list(np.ravel(axs))
    for i, (p, fs) in enumerate((("ee_uug_me2", ("coll_y", "soft_x")), ("ee_tt_virt_finite", ("sudakov_sqrts", "threshold_beta")))):
        rows = []
        for f in fs:
            b = d[p]["fams"][f]["all"]
            sx = 1e-3 if f == "sudakov_sqrts" else 1.0
            ys = {a: _seedmed(r, "lnmed") for a, r in b["arms"].items() if a in ORDER}
            rows.append((sx * np.asarray(b["x"]), {"sty": _arms(p), "y": ys}, None))
            for a, y in ys.items():
                print(f"PAPER_MED {p} {f} {a}: " + " ".join(f"{x:.3g}:{v:.3g}" for x, v in zip(sx * np.asarray(b["x"]), y)))
        labs = iter(fs)
        from tools.kit_figures import XLAB
        _panels(ps, axs[2 * i:2 * i + 2], rows, lambda ax: (lambda f: r"$\sqrt{s}$ [TeV]" if f == "sudakov_sqrts" else XLAB[f])(next(labs)),
                LNMED["virt" if p.startswith("ee_tt") else "me2"], PROCESS[p])
    axs[2].set_xticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
    for i in (1, 3):   # one legend per process row, as the draft's
        hl = {}
        for a in axs[i - 1:i + 1]:
            for h, l in zip(*a.get_legend_handles_labels()):
                hl.setdefault(l, h)
        ps.legend(axs[i], "lower left", handles=list(hl.values()), labels=list(hl), fontsize=LEG_PT)
    out.append(ps.save(fig, os.path.join(figs, "kitvm_paper_median_med")))
    fig, ax = ps.figure()
    seen = {}
    for j, a in enumerate(ORDER):
        pts = [(i - 0.3 + 0.15 * j, float(_seedmed(d[p]["bulk"][a], "lnmed"))) for i, p in enumerate(PROCS) if a in d[p]["bulk"]]
        if not pts:
            continue
        name, c, mk, _ = _arms("ee_tt_virt_finite" if a == "MLP thr" else "ee_uug_me2")[a]
        ax.plot(*zip(*pts), mk, ls="", color=c, label=name)
        print(f"PAPER_BULK_MED {a}: " + " ".join(f"{v:.3g}" for _, v in pts))
    ax.set_xticks(range(3), [r"$u\bar ug$", r"$u\bar ugg$", r"$t\bar t$, one loop"]); ax.set_xlim(-0.6, 2.6)
    ax.set_yscale("log"); ax.set_ylabel(r"$\mathrm{med}\,|\log(X_{\rm pred}/X_{\rm true})|$")   # X = |M|^2, |V| on t t~: in the caption
    ax.set_ylim(0.5 * min(min(l.get_ydata()) for l in ax.get_lines()), None)   # the lowest marker whole inside
    ps.legend(ax, "upper left", fontsize=LEG_PT); ps.make_room(ax)
    out.append(ps.save(fig, os.path.join(figs, "kitvm_paper_bulk_med")))
    for w in out:
        print("FIGURE", w)


# the colours and markers of `versus` arms, in the order given (one arm set, one order, in every figure of a comparison)
VS_STYLE = [("vermillion", "s"), ("sky", "P"), ("blue", "o"), ("orange", "D"), ("grey", "v"), ("green", "^"),
            ("purple", "x"), ("black", "*")]


def versus(arms, ref, out_dir, tag):
    """median |ln ratio| of several arms, each from its own collection (kit_benchmark step 26: the final-setup rerun
    against the packaged models of kit_zoom.json and every earlier model). arms: [(collection json, {process: arm key}
    or one arm key; a key "<collection json>#<arm>" reads that process's arm from another collection), legend name)] in
    legend order; an arm a process lacks is left out of its figures, its colour kept; ref: the index of the arm every R is taken against. One tools/plot.py
    "metric" spec per process and family (every event of its strata, against the family's singular variable) and per
    process over the whole bulk binned in its first bulk variable, with every arm the process has; a JSON summary (last
    line) per process and arm: on the bulk core, the whole bulk and each family's deepest bin (Sudakov: its highest
    sqrt s bin) the arm's value, the ref's and R = arm / ref, and R's range over the bins both have."""
    from tools.kit_vs_mlp import PROCESS
    # each axis its formula (CLAUDE.md figure rules)
    XF = {"coll_y": r"$y=s_{qg}/s$", "coll_qg_y": r"$y=s_{qg}/s$", "coll_gg_y": r"$y=s_{gg}/s$",
          "soft_x": r"$x=2E_g/\sqrt{s}$", "threshold_beta": r"$\beta=\sqrt{1-4m_t^2/s}$", "x": r"$x=2E_g/\sqrt{s}$",
          "beta": r"$\beta=\sqrt{1-4m_t^2/s}$"}
    cols = {}
    A = []   # (name, collection, {process: arm key}, label, style)
    for i, (f, key, label) in enumerate(arms):
        cols.setdefault(f, json.load(open(f)))
        c, mk = VS_STYLE[i]
        A.append((f"a{i}", cols[f], key, {"label": label, "color": c, "marker": mk}))
    proc = dict(PROCESS, ee_tt_born=r"$e^+e^-\to t\bar t$, Born")
    ylab = lambda p: (LNMED["virt"] if p == "ee_tt_virt_finite" else
                      r"$\mathrm{med}\,|\log(|B|_{\rm pred}/|B|_{\rm true})|$" if p == "ee_tt_born" else LNMED["me2"])

    def get(a, p):
        """(collection's process block, arm key) of arm a on process p, None when it lacks the process or the arm"""
        _, C, key, _ = a
        k = key.get(p) if isinstance(key, dict) else key
        if k is not None and "#" in k:   # {process: "<collection json>#<arm>"}: this process's arm from another collection
            f, k = k.split("#", 1); C = cols.setdefault(f, json.load(open(f)))
        return (C[p], k) if k is not None and p in C and k in C[p].get("bulk", {}) else None

    procs = [p for p in dict.fromkeys(q for _, C, _, _ in A for q in C) if get(A[0], p)]   # the processes of the first (new) arm
    summ, specs = {}, []
    for p in procs:
        have = [(a, get(a, p)) for a in A if get(a, p)]
        r0 = get(A[ref], p)
        S = summ.setdefault(p, {})
        for a, (blk, k) in have:
            r = S.setdefault(a[3]["label"], {})
            for reg in ("core", "bulk"):
                rows = lambda d: d["core"]["arms"] if reg == "core" else d["bulk"]
                v = float(_seedmed(rows(blk)[k], "lnmed"))
                w = float(_seedmed(rows(r0[0])[r0[1]], "lnmed")) if r0 else None
                r[reg] = {"val": v, "ref": w, "R": v / w if w else None}
        fams = next(iter(have))[1][0]["fams"]
        for f in fams:
            recs = []
            sud = f == "sudakov_sqrts"; sx = 1e-3 if sud else 1.0
            ref_xy = None
            if r0 and f in r0[0]["fams"]:
                F0 = r0[0]["fams"][f]["all"]; ref_xy = dict(zip(np.round(np.log10(F0["x"]), 3), _seedmed(F0["arms"][r0[1]], "lnmed")))
            for a, (blk, k) in have:
                if f not in blk["fams"] or k not in blk["fams"][f]["all"]["arms"]:
                    continue
                F = blk["fams"][f]["all"]; x = np.asarray(F["x"], float); y = np.asarray(_seedmed(F["arms"][k], "lnmed"), float)
                recs += [{"arm": a[0], "x": float(u * sx), "y": float(v)} for u, v in zip(x, y)]
                # the same arm over bulk_test binned in the family's variable (same 5-a-decade grid): the curve runs
                # from inside the training range into the limit (Joaquin 2026-12-04, "show the training region clearly")
                fv = FAMS[p[:-4] if p.endswith("_me2") else "ee_tt"][f][0]
                B = blk.get("bulk_bins", {}).get(fv)
                if B and k in B["arms"]:
                    recs += [{"arm": a[0], "x": float(u * sx), "y": float(w)} for u, w in zip(B["x"], _seedmed(B["arms"][k], "lnmed"))]
                i = -1 if sud else 0
                rr = None
                if ref_xy:
                    q = [(v / ref_xy[kx]) for kx, v in zip(np.round(np.log10(x), 3), y) if kx in ref_xy]
                    rr = [float(min(q)), float(max(q))] if q else None
                lx = round(float(np.log10(x[i])), 3)
                S[a[3]["label"]][f] = {"x": float(x[i]), "val": float(y[i]),
                                       "ref": None if not ref_xy or lx not in ref_xy else float(ref_xy[lx]),
                                       "R": None if not ref_xy or lx not in ref_xy else float(y[i] / ref_xy[lx]), "R_range": rr}
            spec(specs, out_dir, tag, f, p, recs, A, r"$\sqrt{s}$ [TeV]" if sud else XF[f], ylab(p), proc[p],
                 span(have[0][1][0], FAMS[p[:-4] if p.endswith("_me2") else "ee_tt"][f][0], sx))
        v = next(iter(have[0][1][0]["bulk_bins"]))
        recs = []
        lin = all(v in blk.get("bulk_lin", {}) for _, (blk, _) in have)   # one binning for every arm, never mixed
        for a, (blk, k) in have:
            if v not in blk["bulk_bins"] or k not in blk["bulk_bins"][v]["arms"]:
                continue
            B = blk["bulk_lin"][v] if lin else blk["bulk_bins"][v]; sq = v == "sqrts"
            recs += [{"arm": a[0], "x": float(u * (1e-3 if sq else 1.0)), "y": float(w)}
                     for u, w in zip(B["x"], _seedmed(B["arms"][k], "lnmed"))]
        spec(specs, out_dir, tag, "bulk_" + v, p, recs, A, r"$\sqrt{s}$ [TeV]" if v == "sqrts" else XF[v], ylab(p), proc[p],
             span(have[0][1][0], v, 1e-3 if v == "sqrts" else 1.0))
    if out_dir:   # --figs "": the summary alone (a % src line of docs/results.tex never rewrites a sent figure's spec)
        os.makedirs(out_dir, exist_ok=True)
        for sp in specs:
            json.dump(sp, open(sp["out"] + ".spec.json", "w"), indent=1)
            print("SPEC", sp["out"] + ".spec.json")
    print(json.dumps(summ, default=float))


def kept(coll, arm, scores, run):
    """log-MSE (MSE of log10 pred - log10 truth, evaluate.py's logmse) per KIT stratum of one collected arm against a
    reference kept only as evaluate.py scores (kit_fig_*.json runs.<run>.strata); an arm of several seeds is read at
    their median, as everywhere else in this tool (_seedmed)"""
    C, K = json.load(open(coll)), json.load(open(scores))["runs"][run]["strata"]
    out = {}
    for p, o in C.items():
        if arm not in o.get("bulk", {}):
            continue
        assert "strata" in o, f"{coll}: no per-stratum measures for {p}; collect again with this tool"
        ours = {"bulk": float(_seedmed(o["bulk"][arm], "mse")),
                **{s: float(_seedmed(v[arm], "mse")) for s, v in o["strata"].items()}}
        for k, ref in K.items():
            s = "bulk" if k.startswith("bulk_test/") else k.split("/")[1]
            if s in ours:
                out[s] = {"val": ours[s], "ref": ref["logmse"], "R": ours[s] / ref["logmse"]}
                print(f"{p} {s:32s} {ours[s]:10.3g} {ref['logmse']:10.3g}  R {ours[s] / ref['logmse']:.3g}")
    missing = [k for k in K if ("bulk" if k.startswith("bulk_test/") else k.split("/")[1]) not in out]
    assert not missing, f"strata of the reference without a value of ours: {missing}"
    print("KEPT " + json.dumps(out))


def span(blk, v, sx):
    """the bulk events' range of variable v (the min and max of v over the bulk events, never the bins' outer edges,
    which reach past them), shaded on every versus figure (D807: "show the training region clearly"); None when the
    block has no bulk bins of v or was collected before the range was recorded (collect again)"""
    B = blk.get("bulk_bins", {}).get(v)
    return B and "vmin" in B and {"lo": B["vmin"] * sx, "hi": B["vmax"] * sx, "label": "bulk events' range"} or None


def spec(specs, out_dir, tag, name, p, recs, A, xlab, ylab, proc, xspan=None):
    """one tools/plot.py metric spec: the arms with records, in A's order"""
    xs = [q["x"] for q in recs]; ys = [q["y"] for q in recs]
    # under a decade of x (the bulk's beta, 0.25-0.95) a log axis labels its minor ticks on top of each other: linear
    lin = max(xs) < 10 * min(xs)
    specs.append({"kind": "metric", "out": os.path.join(out_dir, f"{tag}_{p}_{name}"), "records": recs,
                  "arms": {a[0]: a[3] for a in A if any(q["arm"] == a[0] for q in recs)},
                  "xscale": "linear" if lin else "log",
                  "yscale": "log", "xlabel": xlab, "ylabel": ylab, "process": proc, "process_loc": "lower left",
                  "legend": "upper left", "room": True, "ylim": [min(ys) / 2, max(ys) * 2],   # room grows it for the legend
                  # x, y, beta are at most 1: past 1 the 10^0 tick label of a 7-decade axis left the canvas (u u~ g soft)
                  "xlim": [0, 1.05 * max(xs)] if lin else [min(xs) / 2, 1.0 if max(xs) <= 1 and min(xs) < 1e-3 else max(xs) * 2]})
    if xspan:
        specs[-1]["xspan"] = xspan
    if lin:   # the bulk beta figure (fresh-reader check 2026-12-07): y tight to the data, room adds the headroom; small legend
        specs[-1].pop("ylim"); specs[-1]["legend_pt"] = "min"
    if len(specs[-1]["arms"]) > 4:   # six arms (step 29's read): the full-size legend sat on the curves at threshold and Sudakov
        specs[-1]["legend_pt"] = "min"
    if len(specs[-1]["arms"]) > 6:   # eight arms (step 31's B pairs): one column ran the legend into the curves at threshold
        specs[-1]["ncol"] = 2


def main():   # dup-ok: argparse collect/plot boilerplate, every kit tool has it
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--runs", help="a JSON file {process: {arm: [run dir, ...]}} in place of RUNS (e.g. preproc_settle's)")
    c.add_argument("--out", default=OUT)
    c.add_argument("--site", default="ccin2p3", help="where the runs are (lxplus-trained runs read there)")
    c.add_argument("--bulk-first", type=int, default=0, help="read the bulk on the first N bulk_test events only (a "
                   "run set with __valtest runs, whose validation is bulk_test's last 1e5: N = 100000); N < 0 the last -N; 0 all")
    c.add_argument("--job", action="store_true", help="read as a CPU job on any Slurm site (call again to read), not "
                   "on its login node (CC always runs as a job)")
    sub.add_parser("stability")
    sub.add_parser("summary")
    sub.add_parser("spread").add_argument("--key", default="lnmed", choices=["lnmed", "mse"])
    pm = sub.add_parser("paper-med"); pm.add_argument("--figs", default=os.path.join(ROOT, "analysis/kit_benchmark/figs/deck"))
    v = sub.add_parser("versus", help="arms of several collections side by side in median |ln ratio| (plot.py specs)")
    v.add_argument("--arm", action="append", required=True, help="<collection json>#<arm key, or a JSON {process: key}>="
                   "<legend name>, in legend order (repeat)")
    v.add_argument("--ref", type=int, default=1, help="the index of the arm R is taken against")
    v.add_argument("--figs", default=os.path.join(ROOT, "analysis/kit_benchmark/figs/zoom")); v.add_argument("--tag", required=True)
    p = sub.add_parser("plot"); p.add_argument("--figs", default=os.path.join(ROOT, "analysis/kit_benchmark/figs/zoom"))
    k = sub.add_parser("kept", help="log-MSE per KIT stratum of a collected arm against evaluate.py scores kept in a kit_fig_*.json")
    k.add_argument("--arm", required=True, help="<collection json>#<arm key>")
    k.add_argument("--ref", required=True, help="<kit_fig_*.json>#<run name>")
    a = ap.parse_args()
    if a.cmd == "kept":
        return kept(*a.arm.split("#", 1), *a.ref.split("#", 1))
    if a.cmd == "collect":
        assert not a.runs or a.out != OUT, "collect --runs needs its own --out (kit_zoom.json is RUNS' read)"
        return collect(json.load(open(a.runs)) if a.runs else None, a.out, site=a.site, bulk_first=a.bulk_first, job=a.job or None)
    if a.cmd == "versus":
        arms = []
        for x in a.arm:
            f, rest = x.split("#", 1); key, label = rest.split("=", 1)
            arms.append((f, json.loads(key) if key.startswith("{") else key, label))
        return versus(arms, a.ref, a.figs, a.tag)
    if a.cmd == "paper-med":
        return paper_med(a.figs)
    {"stability": stability, "summary": summary, "spread": lambda: spread(a.key)}.get(a.cmd, lambda: plot(a.figs))()


if __name__ == "__main__":
    main()
