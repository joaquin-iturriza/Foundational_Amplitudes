"""fg_preproc step 2: read the catalog_v4 F_g / F_R pretraining pair under its passed design (plan show fg_preproc).

    python analysis/fg_preproc/pair_read.py fetch --g runs/<F_g run> --r runs/<F_R run> [--site jeanzay] [--tag T]
    python analysis/fg_preproc/pair_read.py analyse [--tag T]
    python analysis/fg_preproc/pair_read.py selftest

fetch (a short read on the site holding both runs): per run, every probe its catcase_read wrote
($SCRATCH/zz_catcase_read_<run with / as _>/<axis>/<probe>.npz, q and t the predicted and true ln|M|^2,
scripts/job_catalog_v3_short.sh), m = med|q - t| = med|ln(|M|^2_pred/|M|^2_true)| and MSE(ln|M|^2); and every trained
process's m on the run's own validation events (the last preds_val.npz under the run dir, i.e. sigma_stage's: a
HETEROSC run's model is its final one, D276). Written to data/pair_<T>.json.

analyse: per held-out probe log10(m_g/m_R) against d_g, how far the probe's median T_g lies outside the range of its
trained neighbours' median T_g (data/fg_levels.json; neighbours: trained processes of the same final-state species
counts, tg_read.levels' rule), and d_R the same on T_R, carried per row. Only the design's probe sets are scored
(DESIGN_SETS: H1 H2 H2p5 H5 HD5 H7E H7c DAN); other sets the read wrote are counted apart. Groups: held out with d_g = 0, with d_g > 0, held-out loop-induced, held out
with no trained neighbour; trained processes (all, loop-induced, Z', 2HDM, the rest). Thresholds from
data/seed_noise.json (seed_noise.py): a probe differs when |log10(m_g/m_R)| > the pooled 90% quantile (0.21), a group
when |median signed log10(m_g/m_R)| > 0.05 (the design's rounding of the largest seed-pair set median, 0.048); the
Spearman rho of log10(m_g/m_R) against d_g over d_g > 0 is set against the largest |rho| the seed pairs' log10 m
ratios give against the same d_g over the same population (design sets, d_g > 0, not loop-induced; catalog_v4 seed
runs' saved reads, seed_noise.RUNS). Verdict as the design's
outcome. Writes data/pair_<T>_summary.json and figures figs/pair_<T>_m (m_g against m_R per group, log axes) and
figs/pair_<T>_ratio_dg (log10(m_g/m_R) against d_g, the seed band drawn).
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, HERE]
DATA = os.path.join(HERE, "data")
FIGS = os.path.join(HERE, "figs")
from tg_read import outside, species  # noqa: E402

PROBE_TH = None      # from seed_noise.json at analyse time
GROUP_TH = 0.05      # the design's group threshold (seed_noise.json set_median_abs_max 0.048)

REMOTE = r'''
import glob, json, os, sys
import numpy as np
out = {}
for run in sys.argv[1:]:
    d = os.path.join(os.environ["SCRATCH"], "zz_catcase_read_" + run.replace("/", "_"))
    reads = {}
    for f in sorted(glob.glob(os.path.join(d, "*", "*.npz"))):
        if ".prev" in os.path.basename(os.path.dirname(f)):   # an earlier, replaced read of that axis
            continue
        with np.load(f) as z:
            e = z["q"].astype(np.float64) - z["t"].astype(np.float64)
        b = float(np.median(e))   # the probe's level offset med(ln pred - ln true); shape: med|e - b|
        reads.setdefault(os.path.basename(os.path.dirname(f)), {})[os.path.basename(f)[:-4]] = {
            "med": float(np.median(np.abs(e))), "mse": float(np.mean(e ** 2)), "n": int(e.size),
            "bias": b, "shape": float(np.median(np.abs(e - b)))}
    pv = sorted(glob.glob(os.path.join(run, "**", "preds_val.npz"), recursive=True))
    val, kind = {}, None
    if pv:
        with np.load(pv[-1]) as z:
            with np.errstate(divide="ignore"):
                e = (np.log(np.abs(z["raw_pred"].astype(np.float64).ravel()))
                     - np.log(np.abs(z["raw_truth"].astype(np.float64).ravel())))
            pid, names = z["process_id"].ravel(), [str(x) for x in z["names"]]
            kind = str(z["truth_kind"]) if "truth_kind" in z.files else "rebuilt"
        for i in np.unique(pid):
            x = e[pid == i]
            xf = x[np.isfinite(x)]
            val[names[int(i)]] = {"med": float(np.median(np.abs(x))), "mse": float(np.mean(xf ** 2)),
                                  "bias": float(np.median(xf)), "shape": float(np.median(np.abs(xf - np.median(xf)))),
                                  "n": int(x.size), "nonfinite": int((~np.isfinite(x)).sum())}
    out[run] = {"dir": d, "reads": reads, "val": val, "val_file": pv[-1] if pv else None, "val_kind": kind}
print("PAIRREAD " + json.dumps(out))
'''


def refixed(pair):
    """pair with its HD5 read of held-out g g -> Z H (13 TeV) replaced by loopflag's (data/loopflag.json, as read):
    the old read predates 6a06a45d1, which gave that pool its order features [1, 0, 2, 2]; loopflag's read is the
    pool's whole test split (2000 events, recipe n_test) with them. The same statistics as REMOTE."""
    f = os.path.join(DATA, "loopflag.json")
    lf = json.load(open(f))["reads"]
    for k, a in (("g", "g"), ("r", "R")):
        x = lf[f"{a}/asis"].get("hd_gg_zh_loop")
        hd = pair["runs"][pair[k]]["reads"].get("HD5", {})
        if x is None or "hd_gg_zh_loop" not in hd:
            continue
        e = np.array(x["q"], np.float64) - np.array(x["t"], np.float64)
        b = float(np.median(e))
        hd["hd_gg_zh_loop"] = {"med": float(np.median(np.abs(e))), "mse": float(np.mean(e ** 2)), "n": int(e.size),
                               "bias": b, "shape": float(np.median(np.abs(e - b))), "src": "loopflag.json"}
    return pair


def fetch(a):
    from analysis.common.readers import site_python
    r = site_python(REMOTE, [a.g, a.r], "PAIRREAD", site=a.site, job=False, timeout=60)   # a login read under a minute (D544; 24 s measured)
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = {"site": a.site, "commit": commit, "g": a.g, "r": a.r, "runs": r}
    json.dump(out, open(os.path.join(DATA, f"pair_{a.tag}.json"), "w"), indent=1)
    for k in (a.g, a.r):
        print(k, {ax: len(v) for ax, v in r[k]["reads"].items()}, "trained (val):", len(r[k]["val"]), r[k]["val_file"])


def distances(levels, k="T_g"):
    """{process: d or None (no trained neighbour)} for every non-trained process of fg_levels.json: how far its median
    T (k = T_g or T_R) lies outside the range of its trained neighbours' medians, neighbours by final-state species
    counts alone (tg_read.levels' rule, the design's)"""
    P = {n: v for n, v in levels.items() if "error" not in v and v.get("finite", True)}
    by = {}
    for n, v in P.items():
        if "train" in v["sets"]:
            by.setdefault(species(v["pdgs"]), []).append(v[k][2])
    return {n: (outside(v[k][2], min(by[c]), max(by[c])) if (c := species(v["pdgs"])) in by else None)
            for n, v in P.items() if "train" not in v["sets"]}


def trained_group(n):
    return "loop" if n.endswith("_loop") else "zp" if n.startswith("v4_zp_") else "thdm" if n.startswith("v4_thdm_") else "other"


def held_group(n, d):
    return "held_loop" if n.endswith("_loop") else "held_none" if d is None else "held_in" if d == 0 else "held_out"


def spearman(x, y):
    from scipy.stats import spearmanr
    return float(spearmanr(x, y).statistic) if len(x) > 2 else None


def seed_null(dist):
    """the largest |rho| of the seed pairs' per-probe log10 m ratio against d_g over d_g > 0, and each pair's rho"""
    import glob
    import seed_noise as sn
    base = {os.path.relpath(f, os.path.join(sn.SR, sn.RUNS[0])): f
            for f in glob.glob(os.path.join(sn.SR, sn.RUNS[0], "*", "*.npz"))}
    rhos = {}
    for r in sn.RUNS[1:]:
        xs, ys = [], []
        for rel, f in sorted(base.items()):
            p = os.path.basename(rel)[:-4]
            g = os.path.join(sn.SR, r, rel)
            # the pair's rho population: the design's sets, the d_g > 0 group (held_out: loop-induced apart)
            if (os.path.dirname(rel) in DESIGN_SETS and not p.endswith("_loop") and dist.get(p)
                    and os.path.exists(g)):
                ma, mb = sn.med_err(f), sn.med_err(g)
                if ma > 0 and mb > 0:
                    xs.append(dist[p])
                    ys.append(np.log10(mb / ma))
        rhos[r] = {"n": len(xs), "rho": spearman(xs, ys)}
    return max(abs(v["rho"]) for v in rhos.values() if v["rho"] is not None), rhos


# the probe sets the passed design reads (plan show fg_preproc, measure (2)); others the read wrote are counted apart
DESIGN_SETS = ("H1", "H2", "H2p5", "H5", "HD5", "H7E", "H7c", "DAN")


def table(pair, dist, probe_th, dist_R=None):
    """one row per scored read: held-out probes (axis, probe) of DESIGN_SETS and trained processes (val)"""
    G, R = pair["runs"][pair["g"]], pair["runs"][pair["r"]]
    dist_R = dist_R or {}
    rows = []
    for ax in sorted((set(G["reads"]) | set(R["reads"])) & set(DESIGN_SETS)):
        for p in sorted(set(G["reads"].get(ax, {})) & set(R["reads"].get(ax, {}))):
            g, r = G["reads"][ax][p], R["reads"][ax][p]
            d = dist.get(p)
            rows.append({"axis": ax, "name": p, "d_g": d, "d_R": dist_R.get(p), "group": held_group(p, d), "m_g": g["med"], "m_R": r["med"],
                         "mse_g": g["mse"], "mse_R": r["mse"], "n": min(g["n"], r["n"])})
    for p in sorted(set(G["val"]) & set(R["val"])):
        g, r = G["val"][p], R["val"][p]
        rows.append({"axis": "val", "name": p, "d_g": None, "d_R": None, "group": "train_" + trained_group(p), "m_g": g["med"],
                     "m_R": r["med"], "mse_g": g["mse"], "mse_R": r["mse"], "n": min(g["n"], r["n"])})
    for x in rows:
        ok = x["m_g"] > 0 and x["m_R"] > 0
        x["lr"] = float(np.log10(x["m_g"] / x["m_R"])) if ok else None
        x["differs"] = bool(ok and abs(x["lr"]) > probe_th)
    return rows


GROUPS = {"held_in": "held out, $d_g=0$", "held_out": "held out, $d_g>0$", "held_loop": "held out, loop-induced",
          "held_none": "held out, no trained neighbour", "train": "trained, all", "train_loop": "trained, loop-induced",
          "train_zp": "trained, $Z'$", "train_thdm": "trained, 2HDM", "train_other": "trained, the rest"}


def summarise(rows, probe_th, null_rho):
    S = {}
    for gname in GROUPS:
        sel = [x for x in rows if x["lr"] is not None and (x["group"] == gname or
                                                           (gname == "train" and x["group"].startswith("train_")))]
        if not sel:
            continue
        lr = np.array([x["lr"] for x in sel])
        S[gname] = {"n": len(sel), "med_m_g": float(np.median([x["m_g"] for x in sel])),
                    "med_m_R": float(np.median([x["m_R"] for x in sel])), "med_lr": float(np.median(lr)),
                    "med_mse_g": float(np.median([x["mse_g"] for x in sel])),
                    "med_mse_R": float(np.median([x["mse_R"] for x in sel])),
                    "worse": int(sum(x["differs"] and x["lr"] > 0 for x in sel)),
                    "better": int(sum(x["differs"] and x["lr"] < 0 for x in sel)),
                    "differs": bool(abs(np.median(lr)) > GROUP_TH)}
    out = [x for x in rows if x["group"] == "held_out" and x["lr"] is not None]
    rho = spearman([x["d_g"] for x in out], [x["lr"] for x in out])
    lr = lambda g: S.get(g, {}).get("med_lr")
    yes = (lr("held_out") is not None and lr("held_out") > GROUP_TH and lr("held_in") is not None
           and abs(lr("held_in")) <= GROUP_TH and rho is not None and rho > null_rho)
    no = any(lr(g) is not None and lr(g) > GROUP_TH for g in ("held_in", "train"))
    verdict = "yes (coverage)" if yes and not no else "no (the target itself)" if no else "neither"
    return S, {"rho": rho, "n": len(out), "null_rho": null_rho}, verdict


def figures(rows, tag):
    out = os.path.join(FIGS, f"pair_{tag}")
    lab = r"\mathrm{med}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|"
    # four panels: held out inside / outside the trained span / with no trained neighbour, and the trained processes;
    # the loop-induced and BSM processes marked inside their panel
    pan = {"held_in": 0, "held_loop": 0, "held_out": 1, "held_none": 2}
    pts = [x for x in rows if x["m_g"] > 0 and x["m_R"] > 0]
    # Joaquin's example (2026-12-08, "ZZZ in daniel's heldout") marked apart
    named = {("DAN", "dc_ddx_zzz"): "ddzzz", ("DAN", "dc_uux_zzz"): "uuzzz"}
    arm = lambda x: named.get((x["axis"], x["name"])) or ("loop" if x["name"].endswith("_loop") else
                                                          "bsm" if x["group"] in ("train_zp", "train_thdm") else "proc")
    recs = [{"panel": pan.get(x["group"], 3), "arm": arm(x), "x": x["m_R"], "y": x["m_g"]} for x in pts]
    # kind diag: one x = y range on every panel from the data, opened until no label or legend covers a point
    spec = {"kind": "diag", "out": out + "_m", "records": recs,
            "panels": [{"label": r"held out, $d_g=0$"}, {"label": r"held out, $d_g>0$"},
                       {"label": "held out, no trained neighbour"}, {"label": "trained"}],
            "arms": {"proc": {"label": "process", "color": "C0", "marker": "o"},
                     "loop": {"label": "loop-induced", "color": "C2", "marker": "*", "ms": 9},
                     "bsm": {"label": r"$Z'$ or 2HDM", "color": "C3", "marker": "s", "key": True},
                     "ddzzz": {"label": r"$d\bar d\to ZZZ$", "color": "C1", "marker": "D", "ms": 7},
                     "uuzzz": {"label": r"$u\bar u\to ZZZ$", "color": "C4", "marker": "v", "ms": 8}},
            "diag_label": r"$y=x$", "xlabel": f"${lab}$, $T_R$", "ylabel": f"${lab}$, $T_g$",
            "xscale": "log", "yscale": "log", "legend": "lower right", "ncol": 2, "legend_pt": "min"}
    held = [x for x in rows if x["group"].startswith("held_") and x["lr"] is not None and x["d_g"] is not None]
    arms = {"held_out": {"label": r"held out, $d_g>0$", "color": "C1", "marker": "s", "line": ""},
            "held_in": {"label": r"held out, $d_g=0$", "color": "C0", "marker": "o", "line": "", "open": True},
            "held_loop": {"label": "held out, loop-induced", "color": "C2", "marker": "*", "line": "", "ms": 9},
            "band": {"label": r"seed spread, $\pm0.21$", "color": "grey", "marker": None, "line": "--"},
            "band_lo": {"label": None, "color": "grey", "marker": None, "line": "--"}}
    # the d_g = 0 points spread over x in [-0.3, -0.05] (seeded), left of the d_g > 0 ones: one column is unreadable
    jit = np.random.default_rng(0).uniform(-0.3, -0.05, len(held))
    r2 = [{"arm": x["group"], "x": float(j) if x["d_g"] == 0 else x["d_g"], "y": x["lr"]} for x, j in zip(held, jit)]
    if held:
        lo, hi = -0.3, max(x["d_g"] for x in held)
        r2 += [{"arm": b, "x": v, "y": s * PROBE_TH} for b, s in (("band", 1), ("band_lo", -1)) for v in (lo, hi)]
    spec2 = {"kind": "metric", "out": out + "_ratio_dg", "records": r2,
             "arms": {k: v for k, v in arms.items() if any(r["arm"] == k for r in r2)},
             "xlabel": r"$d_g=\max(\min_{\rm nb}\bar T_g-\bar T_g,\,\bar T_g-\max_{\rm nb}\bar T_g,\,0)$",
             "ylabel": r"$\log_{10}(\mathrm{med}\,|\Delta|_{T_g}/\mathrm{med}\,|\Delta|_{T_R})$", "legend": "upper left", "room": True}
    for s in (spec, spec2):
        p = s["out"] + ".spec.json"
        json.dump(s, open(p, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools/plot.py"), p], check=True)


def analyse(a, pair=None, levels=None, noise=None, null=None, draw=True):
    global PROBE_TH
    pair = pair or refixed(json.load(open(os.path.join(DATA, f"pair_{a.tag}.json"))))
    levels = levels or json.load(open(os.path.join(DATA, "fg_levels.json")))["processes"]
    noise = noise or json.load(open(os.path.join(DATA, "seed_noise.json")))
    PROBE_TH = noise["pooled_abs_q"]["90"]
    dist = distances(levels)
    null_rho, null_pairs = null if null is not None else seed_null(dist)
    rows = table(pair, dist, PROBE_TH, distances(levels, "T_R"))
    G, R = pair["runs"][pair["g"]], pair["runs"][pair["r"]]
    extra = {ax: len(v) for ax, v in G["reads"].items() if ax not in DESIGN_SETS}
    assert G["val_kind"] == R["val_kind"], ("arms scored on different truths", G["val_kind"], R["val_kind"])
    # every probe of fg_levels' held-out sets that neither arm read (the read's b-free selection, NOB=1, and pools
    # not generated), and any read by one arm only (a probe that errored in one read)
    expected = {(ax, n) for n, v in levels.items() for ax in v["sets"] if ax in DESIGN_SETS}
    got = {k: {(ax, n) for ax, v in pair["runs"][run]["reads"].items() if ax in DESIGN_SETS for n in v} for k, run in (("g", pair["g"]), ("R", pair["r"]))}
    missing = {"neither": len(expected - got["g"] - got["R"]), "expected": len(expected),
               "g_only": sorted("/".join(x) for x in got["g"] - got["R"]), "R_only": sorted("/".join(x) for x in got["R"] - got["g"])}
    S, rho, verdict = summarise(rows, PROBE_TH, null_rho)
    for g, s in S.items():
        print(f"{GROUPS[g]:32s} n={s['n']:4d}  med m_g {s['med_m_g']:.3f}  med m_R {s['med_m_R']:.3f}  "
              f"med log10(m_g/m_R) {s['med_lr']:+.3f}{' *' if s['differs'] else ''}  probes worse {s['worse']} better "
              f"{s['better']}  (MSE med {s['med_mse_g']:.3g} vs {s['med_mse_R']:.3g})")
    print(f"Spearman rho over d_g > 0: {rho['rho']} (n={rho['n']}), seed-pair null max|rho| {null_rho:.3f}; verdict: {verdict}")
    if "held_none" in S:   # outside the design's yes/no rule (no d_g), said beside the verdict
        print(f"  beside it: held out with no trained neighbour, n={S['held_none']['n']}, med log10(m_g/m_R) "
              f"{S['held_none']['med_lr']:+.3f}{' (beyond the group threshold)' if S['held_none']['differs'] else ''}")
    print("sets read but not in the design (not scored):", extra)
    print("reads:", len([x for x in rows if x["axis"] != "val"]), "probes in both arms; of", missing["expected"],
          "held-out probes in fg_levels.json", missing["neither"], "read by neither; one arm only:", missing["g_only"], missing["R_only"])
    summ = {"pair": {k: pair[k] for k in ("g", "r", "site", "commit")}, "probe_th": PROBE_TH, "group_th": GROUP_TH, "design_sets": DESIGN_SETS, "extra_sets": extra,
            "groups": S, "rho": rho, "null_pairs": null_pairs if null is None else None, "verdict": verdict,
            "missing": missing, "rows": rows}
    if draw:   # the last {...} line: the numbers docs/results.tex quotes (tools/verify_claims.py)
        probe = {x["name"]: {"m_g": x["m_g"], "m_R": x["m_R"], "d_g": x["d_g"]} for x in rows if x["axis"] in ("DAN", "H5", "HD5")}
        print(json.dumps({"groups": {g: {k: s[k] for k in ("n", "med_lr", "med_m_g", "med_m_R")} for g, s in S.items()},
                          "rho": rho["rho"], "rho_n": rho["n"], "null_rho": null_rho, "verdict": verdict,
                          "n_probes": len([x for x in rows if x["axis"] != "val"]), "extra_sets": extra,
                          "probe": {k: probe[k] for k in ("dc_ddx_zzz", "dc_uux_zzz", "v4_gg_zh_loop", "hd_gg_zh_loop")
                                    if k in probe}}))
        json.dump(summ, open(os.path.join(DATA, f"pair_{a.tag}_summary.json"), "w"), indent=1)
        figures(rows, a.tag)
    return summ


_TEX = {1: "d", 2: "u", 3: "s", 4: "c", 5: "b", 6: "t", 11: "e^-", 13: r"\mu^-", 15: r"\tau^-", 12: r"\nu_e",
        14: r"\nu_\mu", 16: r"\nu_\tau", 21: "g", 22: r"\gamma", 23: "Z", 24: "W^+", 25: "H", 35: "h_2", 36: "h_3",
        37: "H^+", 5000001: "Y_1"}
_ANTI = {11: "e^+", 13: r"\mu^+", 15: r"\tau^+", 24: "W^-", 37: "H^-"}


def tex(pdgs):
    """$a b \\to c d ...$ from PDG ids (first two incoming)"""
    one = lambda i: _TEX[i] if i > 0 else _ANTI.get(-i) or r"\bar " + _TEX[-i]
    return "$" + " ".join(map(one, pdgs[:2])) + r"\to " + " ".join(map(one, pdgs[2:])) + "$"


def named(a):
    """Per-process m_g and m_R, named rows grouped by class (tools/plot.py kind rows), from the summary analyse wrote:
    figs/pair_<T>_dan (Daniel's held-out set, DAN, by F_g's branch: no external gluon with a colourless or a coloured
    final state, external gluons) and figs/pair_<T>_ext (the processes D919 extended F_g to: loop-induced trained and
    held out, Z', 2HDM). Rows best F_R first within a class."""
    S = json.load(open(os.path.join(DATA, f"pair_{a.tag}_summary.json")))["rows"]
    pd = {n: v["pdgs"] for n, v in json.load(open(os.path.join(DATA, "fg_levels.json")))["processes"].items()}
    lab = r"\mathrm{med}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|"
    arms = {"g": {"label": r"$\ln|\mathcal{M}|^2-\ln F_g$", "color": "C0", "marker": "o", "ms": 4, "zorder": 3},  # above the open squares: equal rows show both
            "R": {"label": r"$\ln|\mathcal{M}|^2-\ln F_R$", "color": "C1", "marker": "s", "ms": 4, "open": True}}

    def dan(x):
        p = pd[x["name"]]
        return 2 if 21 in p else 1 if any(abs(i) <= 6 for i in p[2:]) else 0

    def ext(x):
        return {"held_loop": 1, "train_loop": 0, "train_zp": 2, "train_thdm": 3}.get(x["group"])
    sets = {"dan": ([x for x in S if x["axis"] == "DAN"], dan,
                    ["no gluon, colourless final state", "no gluon, quarks in the final state", "external gluons"]),
            "ext": ([x for x in S if ext(x) is not None], ext,
                    ["loop-induced, trained", "loop-induced, held out", r"$Z'$, trained", "2HDM, trained"])}
    # the one process read twice (two held-out sets): its events named in the row
    twice = {"v4_gg_zh_loop": r", $\sqrt{\hat s}<6$ TeV", "hd_gg_zh_loop": ", pp 13 TeV"}
    for k, (xs, cls, P) in sets.items():
        recs = []
        for x in sorted(xs, key=lambda x: (cls(x), x["m_R"])):
            row = tex(pd[x["name"]])
            row = row[:-1] + "$" + twice[x["name"]] if x["name"] in twice else row
            recs += [{"panel": cls(x), "row": row, "arm": arm, "x": x["m_" + arm]} for arm in ("g", "R")]
        spec = {"kind": "rows", "out": os.path.join(FIGS, f"pair_{a.tag}_{k}"), "records": recs, "arms": arms,
                "panels": [{"label": t} for t in P], "xlabel": f"${lab}$", "xscale": "log", "legend": "upper left", "legend_pt": "min",
                "panel_loc": "upper right", "legend_panel": 2,
                "row_in": 0.13}
        p = spec["out"] + ".spec.json"
        json.dump(spec, open(p, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools/plot.py"), p], check=True)
        th = json.load(open(os.path.join(DATA, f"pair_{a.tag}_summary.json")))["probe_th"]
        for c, t in enumerate(P):   # the numbers the hand-back quotes, per class
            v = [x for x in xs if cls(x) == c]
            lr = np.log10([x["m_g"] / x["m_R"] for x in v])
            print(json.dumps({"fig": k, "class": t, "n": len(v), "med_m_g": round(float(np.median([x["m_g"] for x in v])), 3),
                              "med_m_R": round(float(np.median([x["m_R"] for x in v])), 3),
                              "med_log10_ratio": round(float(np.median(lr)), 3),
                              "g_better": int((lr < -th).sum()), "g_worse": int((lr > th).sum())}))


def selftest():
    """a synthetic pair: trained neighbours at T_g medians 0 and 1; probe A inside (0.5), B outside by 2, C by 4;
    F_g worse on B and C in proportion to d_g, equal elsewhere"""
    lv = {"t1": {"pdgs": [1, -1, 23, 23], "sets": ["train"], "T_g": [0] * 5},
          "t2": {"pdgs": [2, -2, 23, 23], "sets": ["train"], "T_g": [1] * 5},
          "A": {"pdgs": [1, -1, 23, 23], "sets": ["H1"], "T_g": [.5] * 5},
          "B": {"pdgs": [1, -1, 23, 23], "sets": ["H1"], "T_g": [3] * 5},
          "C": {"pdgs": [1, -1, 23, 23], "sets": ["H2"], "T_g": [5] * 5},
          "L": {"pdgs": [1, -1, 23, 23], "sets": ["H2"], "T_g": [9] * 5},
          "hd_gg_zh_loop": {"pdgs": [21, 21, 23, 25], "sets": ["HD5"], "T_g": [2] * 5}}
    for v in lv.values():
        v["T_R"] = v["T_g"]
    lv["N"] = {"pdgs": [1, -1, 22, 22], "sets": ["H1"], "T_g": [0] * 5, "T_R": [0] * 5}   # no trained neighbour
    d = distances(lv)
    assert d == {"A": 0, "B": 2, "C": 4, "L": 8, "hd_gg_zh_loop": 1, "N": None}, d
    rd = lambda m: {"med": m, "mse": m * m, "n": 10}
    g = {"reads": {"H1": {"A": rd(.1), "B": rd(.3)}, "H2": {"C": rd(1.0), "L": rd(2.0)}, "HD5": {"hd_gg_zh_loop": rd(.5)},
                   "H3": {"X": rd(9.0)}}, "val": {"t1": rd(.1), "t2": rd(.1)}, "val_kind": "exact"}
    r = {"reads": {"H1": {"A": rd(.1), "B": rd(.1)}, "H2": {"C": rd(.1), "L": rd(.1)}, "HD5": {"hd_gg_zh_loop": rd(.5)},
                   "H3": {"X": rd(.1)}}, "val": {"t1": rd(.1), "t2": rd(.1)}, "val_kind": "exact"}
    pair = {"g": "G", "r": "R", "site": "x", "commit": "x", "runs": {"G": g, "R": r}}
    noise = {"pooled_abs_q": {"90": 0.21}}
    s = analyse(None, pair, lv, noise, null=(0.5, None), draw=False)
    assert s["groups"]["held_in"]["med_lr"] == 0 and not s["groups"]["held_in"]["differs"]
    assert abs(s["groups"]["held_out"]["med_lr"] - 1) < 1e-9 and s["groups"]["held_out"]["worse"] == 3
    assert s["groups"]["held_loop"]["n"] == 1 and s["groups"]["train"]["n"] == 2 and s["rho"]["rho"] == 1.0
    assert s["verdict"] == "yes (coverage)", s["verdict"]
    assert s["missing"] == {"neither": 1, "expected": 6, "g_only": [], "R_only": []}, s["missing"]
    assert s["extra_sets"] == {"H3": 1} and all(x["axis"] != "H3" for x in s["rows"])   # H3 not in the design
    r["val"]["t1"] = rd(.01)   # F_R ten times better on a trained process: the target itself
    assert analyse(None, pair, lv, noise, null=(0.5, None), draw=False)["verdict"] == "no (the target itself)"
    print("selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "analyse", "named", "selftest"])
    ap.add_argument("--g", default="runs/fgpre_v4_targetFg_T16770_s42")
    ap.add_argument("--r", default="runs/fgpre_v4_targetR_T16770_s42")
    ap.add_argument("--site", default="jeanzay")
    ap.add_argument("--tag", default="fgpre_v4")
    a = ap.parse_args()
    {"fetch": fetch, "analyse": analyse, "named": named, "selftest": lambda a: selftest()}[a.cmd](a)
