"""fg_preproc fine-tune comparison (design passed 2026-12-14T20:14; Joaquin 2026-12-14 'compare how they fine tune on a
few representative cases, F_g vs F_R and daniel's catalog vs our catalog with quantum numbers'; D944 two separate
comparisons): the reruns of each fgft_full_ search's pick at seeds 42-44 (ft_rerun.py), scored on the case's test split.

    python analysis/fg_preproc/ft_read.py site <search> ...          on the site: per rerun its per-event test errors
                                                                      (analysis/ft_edge/reread.one), FGFT <json>
    python analysis/fg_preproc/ft_read.py fetch --site S <search> ... the site half as a CPU job there (site run --job;
                                                                      call again to read it: exit 75 = not ended)
    python analysis/fg_preproc/ft_read.py collect <job output file>  -> data/ft_read_<tag>.npz (tag from the searches)
    python analysis/fg_preproc/ft_read.py analyse [--best]            -> data/ft_read[_best].json, figs/fgft_* (reruns: also
                                                                      _mse, _region, _delta_<case>, _truepred_<case>)
    python analysis/fg_preproc/ft_read.py curves [--site S] [--reruns] the best trials' validation curves (NLL and mu-MSE,
                                                                      their sweep result JSONs; a CC CPU job: call again
                                                                      to read it) -> data/ft_curves_best.json
    python analysis/fg_preproc/ft_read.py claims                      analyse, then one JSON line for docs/results.tex claims
                                                                      (per case G, band, bar = band x G_0, seed spread, NLL
                                                                      rises; the pair's zero-shot m of the target cases)
    python analysis/fg_preproc/ft_read.py selftest

Per run, r = ln(|M|^2_pred/|M|^2_true) per test event: m = med|r|, b = med r, MSE(ln|M|^2) = mean r^2, m per
sqrt(s_hat) quintile (the five equal-count quintiles of the case's test events). Per comparison and case:
G = gmean_seeds(m_A) / gmean_seeds(m_B) (A = F_R or Daniel's, B = F_g or ours; G_mse the same on MSE), band B = max(2.38, s), s the larger
3-seed max/min of m of the two arms; (ii) per pool set against its floor G_0 (the design's outcome).
"""
import base64, glob, hashlib, io, json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
DATA, FIGS = os.path.join(HERE, "data"), os.path.join(HERE, "figs")
SEEDS = (42, 43, 44)
BAND = 2.38      # source: ft_edge readout.band(3162), the design's measured fine-tune band at D_train 3162
NQ = 5
CASES = {"v4_epem_hvmvmxz": r"$e^+e^-\to H\nu_\mu\bar\nu_\mu Z$", "v4_uux_addxgz": r"$u\bar u\to\gamma d\bar d gZ$",
         "v4_gg_zh_loop": r"$gg\to ZH$", "v4_uux_ddxz": r"$u\bar u\to d\bar d Z$", "v4_udx_dxhu": r"$u\bar d\to\bar d Hu$",
         "dc_gg_gttx": r"$gg\to gt\bar t$", "dc_sxsx_sxsxh": r"$\bar s\bar s\to\bar s\bar s H$",
         "dc_udx_wpvevex": r"$u\bar d\to W^+\nu_e\bar\nu_e$"}
# the design's comparisons: (A, B), cases, floor (G_0) and the floor read beside
COMP = {"target": {"A": "R", "B": "Fg", "cases": ["v4_epem_hvmvmxz", "v4_uux_addxgz", "v4_gg_zh_loop"], "floor": None},
        "catalogue_our_pools": {"A": "danqn", "B": "v4qn", "cases": ["v4_epem_hvmvmxz", "v4_uux_addxgz", "v4_gg_zh_loop"],
                                "floor": "v4_udx_dxhu", "beside": "v4_uux_ddxz"},
        "catalogue_daniel_pools": {"A": "danqn", "B": "v4qn", "cases": ["dc_gg_gttx", "dc_sxsx_sxsxh"],
                                   "floor": "dc_udx_wpvevex"}}
ARMS = {"Fg": (r"target $\ln(|\mathcal{M}|^2/F_g)$", "blue", "o"), "R": (r"target $\ln(|\mathcal{M}|^2/F_R)$", "vermillion", "s"),
        "v4qn": ("our catalogue", "blue", "o"), "danqn": ("Daniel's catalogue", "vermillion", "s")}
YNLL = r"$\langle(y-\mu)^2/2\sigma^2+\ln\sigma\rangle_{\rm val}$"   # HETEROSC Gaussian NLL (losses.py:37), standardized y
YMSE = r"$\langle(y-\mu)^2\rangle_{\rm val}$"
YMSELN = r"$\langle\ln^2(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})\rangle$"   # MSE(ln|M|^2); the name made the label overrun the canvas
YM = r"$\mathrm{med}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$"


def search(arm, case):
    return f"fgft_full_{arm}_{case}"


# ---------------------------------------------------------------- site half
def site(searches):
    from analysis.ft_edge.reread import last_attempt, one
    out = {}
    for tok in searches:   # <search> (its reruns, seeds 42-44) or <search>@<hp_idx> (one search trial, key "best")
        s, _, hp = tok.partition("@")
        for seed in (["best"] if hp else SEEDS):
            rd = last_attempt(os.path.join(ROOT, "runs", s, f"trial_{int(hp) if hp else 9000 + seed:04d}"))
            try:
                rec = one(rd, "test")
                curve = log_curve(os.path.join(rd, "out_0.log"))
                out[f"{s}|{seed}"] = {"run_dir": os.path.relpath(rd, ROOT), "test": rec, "val_curve": curve,
                                      **({"missing": "no predictions"} if rec is None else {})}
            except Exception as ex:   # a run whose directory or files are gone is listed, never dropped
                out[f"{s}|{seed}"] = {"run_dir": os.path.relpath(rd, ROOT), "missing": f"{type(ex).__name__}: {ex}"}
    print("FGFT " + json.dumps(out))


def log_curve(log):
    """[[step, validation loss], ...] of the fine-tune's first training block in its log (mu and sigma trained; the
    sigma stage is the second block), parsed as analysis/catalog_v4/mixture_ab.val; None without a log"""
    import re
    if not os.path.exists(log):
        return None
    blocks = []
    for line in open(log, errors="replace"):
        if "Starting to train for" in line:
            it = int(re.search(r"Starting to train for (\d+) iterations", line).group(1))
            ev = int(re.search(r"validating every (\d+) steps", line).group(1))
            blocks.append({"it": it, "ev": ev, "v": []})
        elif "Val loss (combined)" in line and blocks:   # a multi-process run's line
            b = blocks[-1]
            x = float(re.search(r"val_loss_no_reg: ([0-9.eE+-]+|nan|inf|-inf)", line).group(1))
            b["v"].append([min(b["ev"] * (len(b["v"]) + 1), b["it"]), x])
        elif blocks and (m := re.search(r"Val loss: ([0-9.eE+-]+|nan|inf|-inf) \| step (\d+)", line)):
            # a single-process run's line (the loss with its 1e-8 L2 term: val_loss_no_reg to that term)
            if int(m.group(2)) > 0:   # step 0 is the parent before any fine-tune step
                blocks[-1]["v"].append([int(m.group(2)), float(m.group(1))])
    return blocks[0]["v"] if blocks and blocks[0]["v"] else None


def fetch(site_name, searches):
    cmd = ["site", "run", "--job", "--timeout", "3600", "--item", "fg_preproc", "--allow-stale", site_name, "FA", "--",
           "python", "analysis/fg_preproc/ft_read.py", "site", *searches]
    sys.exit(subprocess.run(cmd).returncode)


def collect(path):
    line = next((l for l in open(path) if l.startswith("FGFT ")), None)
    if line is None:
        sys.exit(f"no FGFT line in {path}")
    d = json.loads(line[5:])
    arr, meta = {}, {}
    for t, v in d.items():
        rec = v.get("test")
        meta[t] = {"run_dir": v["run_dir"], "missing": v.get("missing"), "val_curve": v.get("val_curve"),
                   **({k: rec[k] for k in ("n", "full", "matched", "preds")} if rec else {})}
        if rec:
            z = np.load(io.BytesIO(base64.b64decode(rec["arrays"])))
            arr.update({f"{t}/{k}": z[k] for k in z.files})
    tag = "_".join(sorted(d))   # the run keys (search|seed): a best-trial read and a rerun read never share a file
    f = os.path.join(DATA, f"ft_read_{hashlib.md5(tag.encode()).hexdigest()[:8]}.npz")
    np.savez_compressed(f, _meta=np.array(json.dumps(meta)), **arr)
    print(f"{f}: {sum(1 for m in meta.values() if not m['missing'])} of {len(meta)} runs with predictions")


CURVES_SITE = r"""
import glob, json, os, sys
out = {}
for tok in sys.argv[1:]:   # <search>@<hp_idx>: the trial's sweep result JSON (base_experiment: val_curve, val_mse_curve)
    s, hp = tok.split("@")
    fs = sorted(glob.glob(f"sweeps/{s}/results/hp{int(hp):04d}_t8500_*.json"), key=os.path.getmtime)
    d = json.load(open(fs[-1])) if fs else {}
    out[tok] = {"file": fs[-1] if fs else None, **{k: d.get(k) for k in
                ("val_steps", "val_curve", "val_mse_curve", "best_step", "val_loss_step0")}}
print("FGCV " + json.dumps(out))
"""


def curves(site_name, reruns=False):
    """reruns: the seed reruns' (trial_9042-9044) result JSONs -> data/ft_curves_reruns.json, else the best trials'"""
    from analysis.common.readers import site_python
    meta, _ = load()
    toks = sorted(f"{t.split('|')[0]}@{int(m['run_dir'].rsplit('_', 1)[1])}" for t, m in meta.items()
                  if t.endswith("|best") != reruns)
    os.environ.setdefault("SITE_PYTHON_ITEM", "fg_preproc")
    d = site_python(CURVES_SITE, toks, "FGCV", site=site_name)
    out = os.path.join(DATA, f"ft_curves_{'reruns' if reruns else 'best'}.json")
    # a site that does not hold a run reads it as None: keep the curves an earlier read got from the site that does
    old = json.load(open(out)) if os.path.exists(out) else {}
    d = {k: (old[k] if not v.get("val_steps") and old.get(k, {}).get("val_steps") else v) for k, v in d.items()}
    json.dump(d, open(out, "w"), indent=1)
    print(f"{sum(1 for v in d.values() if v.get('val_mse_curve'))} of {len(d)} trials with both curves")


LEGEND_VAL = {}   # the legend's corner in the first mu-MSE panel, per figure, where its curves leave room


def curve_figure(name, c, cases, cv):
    """per case (columns, the design's order) the validation NLL (top row) and mu-MSE (bottom row) against step of
    each arm's best search trial; each panel its own y range"""
    have = [x for x in cases if all(any(k.startswith(search(c[a], x) + "@") and v.get("val_steps") for k, v in cv.items())
                                    for a in ("A", "B"))]   # both arms' curves read (a trial without result JSON: none)
    if not have:
        return
    arms = {c[a]: {"label": ARMS[c[a]][0], "color": ARMS[c[a]][1], "marker": None, **({"line": "--"} if a == "A" else {})}
            for a in ("B", "A")}
    recs = []
    for j, case in enumerate(have):
        for a in ("A", "B"):
            v = next(v for k, v in cv.items() if k.startswith(search(c[a], case) + "@") and v.get("val_steps"))
            for row, key in ((0, "val_curve"), (1, "val_mse_curve")):
                recs += [{"panel": row * len(have) + j, "arm": c[a], "x": int(x), "y": float(y)}
                         for x, y in zip(v["val_steps"], v[key] or []) if np.isfinite(y)]
    def nll_scale(j):   # symlog where the NLL changes sign or spans a decade of |NLL|, else linear (its ticks labelled)
        y = np.abs([d["y"] for d in recs if d["panel"] == j])
        signs = {np.sign(d["y"]) for d in recs if d["panel"] == j}
        return {"yscale": "symlog", "ylinthresh": 1.0} if len(signs) > 1 or y.max() > 10 * y.min() else {"yscale": "linear"}
    pan = [{"label": CASES[x], **({"ylabel": YNLL} if j == 0 else {}), **nll_scale(j)} for j, x in enumerate(have)] + \
          [{"label": CASES[x], **({"ylabel": YMSE} if j == 0 else {}), "yscale": "log"} for j, x in enumerate(have)]
    spec = {"kind": "panels", "out": os.path.join(FIGS, f"fgft_{name}_val"), "arms": arms, "panels": pan,
            "ncols": len(have), "sharey": False, "xlabel": "training step", "legend": LEGEND_VAL.get(name, "lower left"),
            "legend_panel": len(have), "panel_loc": "upper right", "records": recs}
    p = spec["out"] + ".spec.json"
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


# ---------------------------------------------------------------- home half
def load():  # dup-ok: one split per run and its own file family (readout.load keys <tag>/<split>/...)
    runs, meta = {}, {}
    nmatch = lambda d: int(np.isfinite(d["sqrts"]).sum()) if "sqrts" in d else -1
    for f in sorted(glob.glob(os.path.join(DATA, "ft_read_*.npz"))):
        z = np.load(f)
        for t, m in json.loads(str(z["_meta"])).items():
            if f"{t}/r" not in z.files:
                meta.setdefault(t, m)
                continue
            new = {k: z[f"{t}/{k}"] for k in ("r", "lnt", "sqrts") if f"{t}/{k}" in z.files}
            # two reads of one run: the one with more events matched to their sqrt(s_hat) wins, by content, never file
            # order or time (the u d~ -> d~ H u re-read of 2026-12-21 recovered 1998 events an older read missed)
            if t not in runs or nmatch(new) > nmatch(runs[t]):
                runs[t], meta[t] = new, m
    return meta, runs


def measures(r, sq, cuts):
    a = np.abs(r)
    # an event whose sqrt(s_hat) was not found in the pools (reread.one: NaN) is in no quintile (it had landed in the top one)
    reg = np.where(np.isfinite(sq), np.clip(np.searchsorted(cuts, sq, side="right") - 1, 0, NQ - 1), -1)
    return {"m": float(np.median(a)), "b": float(np.median(r)), "mse": float(np.mean(r ** 2)), "n": int(r.size),
            "q": [{"x": float(np.median(sq[reg == i])), "m": float(np.median(a[reg == i])), "n": int((reg == i).sum())}
                  for i in range(NQ)]}


def blew_up(r, curve, het=True):
    """non-finite predictions, or the repo's blow-up rule on a validation curve [[step, value], ...]
    (analysis/catalog_v4/mixture_ab.blowup_block; het, the NLL: above its step-500 value + 0.5 ln 10; not het, the
    mu-MSE the checkpoint is chosen on: above 10x its step-500 value; or non-finite, with the best checkpoint before
    it; a recovered spike is not a blow-up)."""
    if not np.all(np.isfinite(r)):
        return "non-finite predictions"
    if curve:
        from analysis.catalog_v4.mixture_ab import blowup_block
        b = blowup_block([[s, float(x)] for s, x in curve], het=het)
        if b["blew_up_at"] is not None:
            return f"validation blew up at step {b['blew_up_at']:.0f} (best at step {b['best_step']:.0f})"
    return None


def mse_curve(cv, t, meta):
    """[[step, val mu-MSE], ...] of run key t (search|seed) from its result JSON (ft_curves_*.json), None unread"""
    v = cv.get(f"{t.split('|')[0]}@{int(meta[t]['run_dir'].rsplit('_', 1)[1])}") or {}
    return [[s, x] for s, x in zip(v["val_steps"], v["val_mse_curve"])] if v.get("val_mse_curve") else None


def cell(meta, runs, arm, case, seeds=SEEDS, cv=None):
    """per seed the measures; blowup on the selection curve (mu-MSE, training.heterosc_select mu_mse), the NLL's
    rise beside it (nll_rise); without a read mu-MSE curve the blow-up is 'mu-MSE curve not read', never clean"""
    out, cuts = {}, None
    for seed in seeds:
        t = f"{search(arm, case)}|{seed}"
        if t not in runs:
            out[seed] = {"missing": (meta.get(t) or {}).get("missing", "not read")}
            continue
        r, sq = runs[t]["r"].astype(float), runs[t]["sqrts"].astype(float)
        if cuts is None:
            cuts = np.quantile(sq[np.isfinite(sq)], np.linspace(0, 1, NQ + 1))
        mc = mse_curve(cv or {}, t, meta)
        out[seed] = {**measures(r, sq, cuts), "blowup": blew_up(r, mc, het=False) if mc else "mu-MSE curve not read",
                     "nll_rise": blew_up(r, meta[t].get("val_curve"))}
    return out


def gm(c, key="m"):
    v = [x[key] for x in c.values() if key in x]
    return (float(np.exp(np.mean(np.log(v)))), float(max(v) / min(v))) if v and len(v) == len(c) else (None, None)


def verdict(G, B, G0=1.0):
    return "B better" if G > B * G0 else "A better" if G < G0 / B else "level"


def analyse(best=False, draw=True):
    """best: each search's best trial alone (one seed, before the reruns; key \"best\")"""
    seeds, sfx = (("best",), "_best") if best else (SEEDS, "")
    meta, runs = load()
    cvf = os.path.join(DATA, f"ft_curves_{'best' if best else 'reruns'}.json")
    cv = json.load(open(cvf)) if os.path.exists(cvf) else {}
    res = {}
    for name, c in COMP.items():
        cases = c["cases"] + [x for x in (c.get("floor"), c.get("beside")) if x]
        R = {case: {a: cell(meta, runs, c[a], case, seeds, cv) for a in ("A", "B")} for case in cases}
        rows = {}
        for case in cases:
            (mA, sA), (mB, sB) = gm(R[case]["A"]), gm(R[case]["B"])
            bad = [f"{c[a]} seed {s}: {v['blowup']}" for a in ("A", "B") for s, v in R[case][a].items() if v.get("blowup")]
            nll = [f"{c[a]} seed {s}: {v['nll_rise']}" for a in ("A", "B") for s, v in R[case][a].items() if v.get("nll_rise")]
            (eA, _), (eB, _) = gm(R[case]["A"], "mse"), gm(R[case]["B"], "mse")   # MSE(ln|M|^2), as G on m
            rows[case] = {"gmean_m_A": mA, "gmean_m_B": mB, "G": mA / mB if mA and mB else None,
                          "gmean_mse_A": eA, "gmean_mse_B": eB, "G_mse": eA / eB if eA and eB else None,
                          "band": max(BAND, sA, sB) if sA and sB else None, "blowups": bad, "nll_rise": nll}
        G0 = rows[c["floor"]]["G"] if c.get("floor") else 1.0
        for case in c["cases"]:
            w = rows[case]
            w["verdict"] = ("unresolved: " + "; ".join(w["blowups"]) if w["blowups"] else
                            verdict(w["G"], w["band"], G0 or 1.0) if w["G"] else "not read")
        for role in ("floor", "beside"):   # both trained by both catalogues: read against the band alone
            if c.get(role) and rows[c[role]]["G"]:
                f = rows[c[role]]
                f["verdict"] = role + ": " + ("gap survives" if not (1 / f["band"] <= f["G"] <= f["band"]) else "level")
        res[name] = {"A": c["A"], "B": c["B"], "G0": G0, "cases": rows, "runs": R}
        if not draw:   # claims: numbers only; figures and ft_read.json are made by analyse alone
            continue
        figure(name + sfx, c, R, cases)
        if not best:   # the beside-the-median figures (CLAUDE.md "Results and reporting") of the seed reruns
            figure(name, c, R, cases, key="mse")
            region_figure(name, c, R, cases)
            for case in cases:
                event_figures(name, c, runs, case)
        if best and cv:
            curve_figure(name + sfx, c, cases, cv)
    if draw:
        json.dump(res, open(os.path.join(DATA, f"ft_read{sfx}.json"), "w"), indent=1)
    for name, v in res.items():
        print(name, f"A={v['A']} B={v['B']} G0={v['G0']}")
        for case, w in v["cases"].items():
            print(f"  {case:18s} m_A {w['gmean_m_A']} m_B {w['gmean_m_B']} G {w['G']} band {w['band']} {w.get('verdict', '')}"
                  f"  G_mse {w['G_mse']}"
                  f"  [NLL rise in {len(w['nll_rise'])} runs]")
    return res


def claims():
    """one JSON line: analyse()'s cases without the per-run lists (counts in their place), the per-seed m, and the
    zero-shot m_g, m_R of comparison (i)'s cases from the F_g/F_R pair read (pair_read.py, data/pair_fgpre_v4_summary.json)"""
    res, out = analyse(draw=False), {}
    for name, v in res.items():
        o = out[name] = {"G0": v["G0"], "cases": {}}
        for case, w in v["cases"].items():
            ms = {a: [x["m"] for x in v["runs"][case][a].values() if "m" in x] for a in ("A", "B")}
            o["cases"][case] = {**{k: w[k] for k in ("gmean_m_A", "gmean_m_B", "G", "band", "gmean_mse_A", "gmean_mse_B", "G_mse")},
                                "verdict": w.get("verdict"), "bar": w["band"] * v["G0"],
                                "spread_A": max(ms["A"]) / min(ms["A"]), "spread_B": max(ms["B"]) / min(ms["B"]),
                                "n_runs": len(ms["A"]) + len(ms["B"]), "nll_rise": len(w["nll_rise"]),
                                "blowups": len(w["blowups"]),
                                **{f"mse_{a}": float(np.mean([x["mse"] for x in v["runs"][case][a].values() if "mse" in x]))
                                   for a in ("A", "B")}}   # MSE(ln|M|^2) = mean r^2, its mean over seeds
            # per sqrt(s_hat) quintile, gmean over seeds of m_A over that of m_B (the region figure); gm: every seed or None
            qm = [[gm({s: {"m": x["q"][i]["m"]} if "q" in x else {} for s, x in v["runs"][case][a].items()})[0]
                   for a in ("A", "B")] for i in range(NQ)]
            qg = None if any(None in p for p in qm) else [a / b for a, b in qm]
            o["cases"][case].update({"G_q": qg, "G_q_min": qg and min(qg), "G_q_max": qg and max(qg)})
        o["n_runs"] = sum(x["n_runs"] for x in o["cases"].values())
        o["nll_rise"] = sum(x["nll_rise"] for x in o["cases"].values())
        o["blowups"] = sum(x["blowups"] for x in o["cases"].values())
    rows = {r["name"]: r for r in json.load(open(os.path.join(DATA, "pair_fgpre_v4_summary.json")))["rows"]}
    out["zero_shot"] = {c: {"m_g": rows[c]["m_g"], "m_R": rows[c]["m_R"], "G": rows[c]["m_R"] / rows[c]["m_g"]}
                        for c in COMP["target"]["cases"] if c in rows}
    # comparison (ii)'s zero-shot m of the same two pretrainings, from their catalogue-case read (sec:catcase)
    pp = json.load(open(os.path.join(ROOT, "analysis", "catalog_case", "data", "interp_read.json")))["per_probe"]
    zs = {p: {a: g[a][p] for a in ("dan_qn", "v4_qn")} for g in pp.values() for p in g.get("v4_qn", {})
          if p in g.get("dan_qn", {})}
    for name in ("catalogue_our_pools", "catalogue_daniel_pools"):
        c = COMP[name]
        assert all(x in zs for x in c["cases"] + [c["floor"]] + [c.get("beside")] if x), name
        out["zero_shot_" + name] = {x: {"m_A": zs[x]["dan_qn"], "m_B": zs[x]["v4_qn"], "G": zs[x]["dan_qn"] / zs[x]["v4_qn"]}
                                    for x in c["cases"] + [c["floor"], c.get("beside")] if x}
    print(json.dumps(out))


def figure(name, c, R, cases, key="m"):
    """per case (rows, the design's order) each arm's m (key "mse": MSE(ln|M|^2)): one point, the geometric mean over
    seeds, its bar the seeds' smallest to largest (Joaquin 2026-12-21, as D254); an arm missing a seed is not drawn;
    the rows grouped under headings by which pretrainings trained the process; log x"""
    arms = {c[a]: {"label": ARMS[c[a]][0], "color": ARMS[c[a]][1], "marker": ARMS[c[a]][2], **({"open": True} if a == "A" else {})}
            for a in ("B", "A")}
    lab = lambda x: CASES[x] + (" (relabel)" if x == "dc_sxsx_sxsxh" else "")   # a relabel of a process Daniel's catalogue trained
    recs = []
    for case in cases:
        for a in ("B", "A"):
            g, _ = gm(R[case][a], key)
            if g is not None:
                v = [x[key] for x in R[case][a].values()]
                recs.append({"arm": c[a], "row": lab(case), "x": g, "xerr": [g - min(v), max(v) - g]})
    if not recs:
        return
    who = "pretraining" if name.startswith("target") else "catalogue"
    trained = {c.get("floor"), c.get("beside")}   # trained by both; every other case by neither
    drawn = list(dict.fromkeys(d["row"] for d in recs))
    heads = [[r, h] for h, grp in ((f"trained by neither {who}", [x for x in cases if x not in trained]),
                                   ("trained by both catalogues", [x for x in cases if x in trained]))
             for r in [next((lab(x) for x in grp if lab(x) in drawn), None)] if r]   # on the group's first drawn row
    _plot({"kind": "ranked", "out": os.path.join(FIGS, f"fgft_{name}_{key}"), "arms": arms, "legend": "upper left",
           "order": "given", "xscale": "log", "xlabel": {"m": YM, "mse": YMSELN}[key], "records": recs,
           "headings": heads})


def _arm_styles(c, mark=True):
    return {c[a]: {"label": ARMS[c[a]][0], "color": ARMS[c[a]][1], "line": "--" if a == "A" else "-",
                   **({"marker": ARMS[c[a]][2], **({"open": True} if a == "A" else {})} if mark else {})}
            for a in ("B", "A")}


def _plot(spec):
    p = spec["out"] + ".spec.json"
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


def region_figure(name, c, R, cases):
    """per case (panels, the design's order) each arm's m per sqrt(s_hat) quintile against the quintile's median
    sqrt(s_hat): the geometric mean over seeds, the bar the seeds' smallest to largest"""
    recs = []
    for i, case in enumerate(cases):
        for a in ("A", "B"):
            qs = [v["q"] for v in R[case][a].values() if "q" in v]
            if len(qs) != len(R[case][a]):
                continue   # a missing seed: its arm is not drawn in this panel (listed by analyse)
            for k in range(NQ):
                ms = np.array([q[k]["m"] for q in qs])
                g = float(np.exp(np.mean(np.log(ms))))
                recs.append({"panel": i, "arm": c[a], "x": float(np.median([q[k]["x"] for q in qs])), "y": g,
                             "yerr": [g - float(ms.min()), float(ms.max()) - g]})
    def yticks(j):   # under a decade the log axis labels every minor tick (they crowd): round values, labelled
        v = [x for d in recs if d["panel"] == j for x in (d["y"] - d["yerr"][0], d["y"] + d["yerr"][1])]
        lo, hi = min(v), max(v)
        if hi > 10 * lo:
            return {}
        at = lambda ms: [m * 10.0 ** e for e in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
                         for m in ms if lo <= m * 10.0 ** e <= hi]
        sig2 = [float(f"{x:.2g}") for x in np.geomspace(lo * 1.02, hi / 1.02, 3)]   # a range inside one step of 1..9
        return {"yticks": next((t for t in (at((1, 2, 5)), at((1, 2, 3, 5, 7)), at(range(1, 10))) if len(t) >= 2), sig2)}
    pan = [{"label": CASES[x], "ylabel": YM if j % 2 == 0 else None, **yticks(j)} for j, x in enumerate(cases)]
    _plot({"kind": "panels", "out": os.path.join(FIGS, f"fgft_{name}_region"), "arms": _arm_styles(c), "panels": pan,
           "ncols": 2, "sharey": False, "yscale": "log", "xlabel": r"$\sqrt{\hat s}$ [GeV]",
           "legend_spare": len(cases) % 2 == 1, "legend": "upper left", "panel_loc": "upper right", "records": recs})


def event_figures(name, c, runs, case, nb=60):
    """one case, the seeds pooled: (delta) the histogram of r = ln(|M|^2_pred/|M|^2_true) of each arm on common edges;
    (truepred) ln|M|^2_true against ln|M|^2_pred = ln|M|^2_true + r, with the pred/true ratio panel"""
    pool = {}
    for a in ("A", "B"):
        ts = [f"{search(c[a], case)}|{s}" for s in SEEDS]
        if not all(t in runs for t in ts):
            return   # a missing seed: no pooled figure for this case (listed by analyse)
        r = np.concatenate([runs[t]["r"] for t in ts]).astype(float)
        lnt = np.concatenate([runs[t]["lnt"] for t in ts]).astype(float)
        assert np.all(np.isfinite(r)) and np.all(np.isfinite(lnt)), f"{case} {c[a]}: non-finite r or ln|M|^2"
        pool[a] = (r, lnt)
    # |r| on log-spaced edges (plot.py delta "abs", D42): the cases' m span 1e-4 to 1e-1, a linear r axis puts the bulk in one bin
    rr = np.abs(np.concatenate([pool[a][0] for a in pool]))
    lo = rr[rr > 0].min()   # an event with r exactly 0 (none at float32 precision so far) would fall left of the first edge
    assert (rr > 0).all(), f"{case}: an event with r = 0 is outside the log-spaced edges"
    # the edges from the decade below the smallest |r| to the decade above the largest: decade ticks inside the frame
    e = np.logspace(np.floor(np.log10(lo)), np.ceil(np.log10(rr.max())), nb + 1)
    recs = [{"arm": c[a], "edges": e.tolist(), "counts": np.histogram(np.abs(pool[a][0]), e)[0].tolist()} for a in pool]
    arms = _arm_styles(c, mark=False)
    _plot({"kind": "delta", "abs": True, "out": os.path.join(FIGS, f"fgft_{name}_delta_{case}"), "arms": arms,
           "records": recs, "process": CASES[case], "legend": "upper left", "room": True})
    v = np.concatenate([x for a in pool for x in (pool[a][1], pool[a][1] + pool[a][0])])
    e = np.linspace(v.min(), v.max(), nb + 1)
    recs = [{"arm": c[a], "edges": e.tolist(), "pred": np.histogram(pool[a][1] + pool[a][0], e)[0].tolist(),
             "truth": np.histogram(pool[a][1], e)[0].tolist()} for a in pool]
    _plot({"kind": "truepred", "out": os.path.join(FIGS, f"fgft_{name}_truepred_{case}"), "arms": arms, "records": recs,
           "process": CASES[case], "legend": "upper left", "xlabel": r"$\ln|\mathcal{M}|^2$", "room": True})


def selftest():
    rng = np.random.default_rng(0)
    sq = rng.uniform(100, 1000, 5000)
    m = measures(rng.normal(0, 0.1, 5000), sq, np.quantile(sq, np.linspace(0, 1, NQ + 1)))
    assert abs(m["m"] - 0.0674) < 0.005 and sum(q["n"] for q in m["q"]) == 5000, m
    sq[:500] = np.nan   # unmatched events: in no quintile, still in m
    m = measures(rng.normal(0, 0.1, 5000), sq, np.nanquantile(sq, np.linspace(0, 1, NQ + 1)))
    assert sum(q["n"] for q in m["q"]) == 4500 and m["n"] == 5000 and all(np.isfinite(q["x"]) for q in m["q"]), m
    c3 = {42: {"m": 1.0, "mse": 2.0}, 43: {"m": 4.0, "mse": 8.0}}
    assert gm(c3) == (2.0, 4.0) and gm(c3, "mse") == (4.0, 4.0)
    assert verdict(3.0, 2.38) == "B better" and verdict(0.3, 2.38) == "A better" and verdict(1.5, 2.38) == "level"
    assert verdict(5.0, 2.38, G0=3.0) == "level" and verdict(8.0, 2.38, G0=3.0) == "B better"
    assert blew_up(np.array([0.1, np.nan]), None)
    c = [[170 * (k + 1), x] for k, x in enumerate(np.linspace(1.0, -4.0, 50))]
    assert not blew_up(np.zeros(3), c)                                   # falling NLL: clean
    assert blew_up(np.zeros(3), c[:30] + [[170 * (k + 31), 5.0] for k in range(20)])                     # rises 9 above its step-500 value, stays: blew up
    assert not blew_up(np.zeros(3), c[:30] + [[5150, 5.0]] + c[30:])             # a spike it recovers from: not a blow-up
    mc = [[170 * (k + 1), x] for k, x in enumerate(np.geomspace(1.0, 1e-3, 50))]
    assert not blew_up(np.zeros(3), mc + [[8670, 2e-3]], het=False)         # mu-MSE flattening, small rise: clean
    assert blew_up(np.zeros(3), mc + [[8670, 50.0]], het=False)             # above 10x its step-500 value: blew up
    print("selftest ok")


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "site":
        site(rest)
    elif cmd == "fetch":
        i = rest.index("--site"); s = rest[i + 1]; fetch(s, rest[:i] + rest[i + 2:])
    elif cmd == "collect":
        collect(rest[0])
    elif cmd == "curves":
        curves(rest[rest.index("--site") + 1] if "--site" in rest else "ccin2p3", reruns="--reruns" in rest)
    elif cmd == "analyse":
        analyse(best="--best" in rest)
    elif cmd == "claims":
        claims()
    else:
        selftest()
