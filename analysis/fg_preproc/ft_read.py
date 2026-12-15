"""fg_preproc fine-tune comparison (design passed 2026-12-14T20:14; Joaquin 2026-12-14 'compare how they fine tune on a
few representative cases, F_g vs F_R and daniel's catalog vs our catalog with quantum numbers'; D944 two separate
comparisons): the reruns of each fgft_full_ search's pick at seeds 42-44 (ft_rerun.py), scored on the case's test split.

    python analysis/fg_preproc/ft_read.py site <search> ...          on the site: per rerun its per-event test errors
                                                                      (analysis/ft_edge/reread.one), FGFT <json>
    python analysis/fg_preproc/ft_read.py fetch --site S <search> ... the site half as a CPU job there (site run --job;
                                                                      call again to read it: exit 75 = not ended)
    python analysis/fg_preproc/ft_read.py collect <job output file>  -> data/ft_read_<tag>.npz (tag from the searches)
    python analysis/fg_preproc/ft_read.py analyse                     -> data/ft_read.json, figs/fgft_*
    python analysis/fg_preproc/ft_read.py selftest

Per run, r = ln(|M|^2_pred/|M|^2_true) per test event: m = med|r|, b = med r, MSE(ln|M|^2) = mean r^2, m per
sqrt(s_hat) quintile (the five equal-count quintiles of the case's test events). Per comparison and case:
G = gmean_seeds(m_A) / gmean_seeds(m_B) (A = F_R or Daniel's, B = F_g or ours), band B = max(2.38, s), s the larger
3-seed max/min of m of the two arms; (ii) per pool set against its floor G_0 (the design's outcome).
"""
import base64, hashlib, io, json, os, subprocess, sys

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
ARMS = {"Fg": (r"target $\ln|\mathcal{M}|^2-\ln F_g$", "blue", "o"), "R": (r"target $\ln|\mathcal{M}|^2-\ln F_R$", "vermillion", "s"),
        "v4qn": ("pretrained on our catalogue", "blue", "o"), "danqn": ("pretrained on Daniel's catalogue", "vermillion", "s")}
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
                mf = os.path.join(rd, "plots_0", "per_process_metrics.json")
                curve = json.load(open(mf)).get("val_loss_no_reg") if os.path.exists(mf) else None
                curve = curve if isinstance(curve, list) and all(isinstance(x, (int, float)) for x in curve) else None
                out[f"{s}|{seed}"] = {"run_dir": os.path.relpath(rd, ROOT), "test": rec, "val_curve": curve,
                                      **({"missing": "no predictions"} if rec is None else {})}
            except Exception as ex:   # a run whose directory or files are gone is listed, never dropped
                out[f"{s}|{seed}"] = {"run_dir": os.path.relpath(rd, ROOT), "missing": f"{type(ex).__name__}: {ex}"}
    print("FGFT " + json.dumps(out))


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


# ---------------------------------------------------------------- home half
def load():  # dup-ok: one split per run and its own file family (readout.load keys <tag>/<split>/...)
    import glob
    runs, meta = {}, {}
    for f in sorted(glob.glob(os.path.join(DATA, "ft_read_*.npz"))):
        z = np.load(f)
        for t, m in json.loads(str(z["_meta"])).items():
            meta[t] = m
            if f"{t}/r" in z.files:
                runs[t] = {k: z[f"{t}/{k}"] for k in ("r", "lnt", "sqrts") if f"{t}/{k}" in z.files}
    return meta, runs


def measures(r, sq, cuts):
    a = np.abs(r)
    reg = np.clip(np.searchsorted(cuts, sq, side="right") - 1, 0, NQ - 1)
    return {"m": float(np.median(a)), "b": float(np.median(r)), "mse": float(np.mean(r ** 2)), "n": int(r.size),
            "q": [{"x": float(np.median(sq[reg == i])), "m": float(np.median(a[reg == i])), "n": int((reg == i).sum())}
                  for i in range(NQ)]}


def blew_up(r, curve):
    """non-finite predictions, or a validation curve rising at its end beyond 2x its best (or non-finite)"""
    if not np.all(np.isfinite(r)):
        return "non-finite predictions"
    if curve:
        c = np.asarray(curve, float)
        if not np.all(np.isfinite(c)):
            return f"non-finite validation at validation {int(np.argmin(np.isfinite(c)))}"
        if c.min() > 0 and c[-1] > 2 * c.min():   # source: the CLAUDE.md margin of 2x
            return f"validation ends at {c[-1] / c.min():.2f}x its best (validation {int(np.argmin(c))})"
    return None


def cell(meta, runs, arm, case, seeds=SEEDS):
    out, cuts = {}, None
    for seed in seeds:
        t = f"{search(arm, case)}|{seed}"
        if t not in runs:
            out[seed] = {"missing": (meta.get(t) or {}).get("missing", "not read")}
            continue
        r, sq = runs[t]["r"].astype(float), runs[t]["sqrts"].astype(float)
        if cuts is None:
            cuts = np.quantile(sq[np.isfinite(sq)], np.linspace(0, 1, NQ + 1))
        out[seed] = {**measures(r, sq, cuts), "blowup": blew_up(r, meta[t].get("val_curve"))}
    return out


def gm(c):
    v = [x["m"] for x in c.values() if "m" in x]
    return (float(np.exp(np.mean(np.log(v)))), float(max(v) / min(v))) if v and len(v) == len(c) else (None, None)


def verdict(G, B, G0=1.0):
    return "B better" if G > B * G0 else "A better" if G < G0 / B else "level"


def analyse(best=False):
    """best: each search's best trial alone (one seed, before the reruns; key \"best\")"""
    seeds, sfx = (("best",), "_best") if best else (SEEDS, "")
    meta, runs = load()
    res = {}
    for name, c in COMP.items():
        cases = c["cases"] + [x for x in (c.get("floor"), c.get("beside")) if x]
        R = {case: {a: cell(meta, runs, c[a], case, seeds) for a in ("A", "B")} for case in cases}
        rows = {}
        for case in cases:
            (mA, sA), (mB, sB) = gm(R[case]["A"]), gm(R[case]["B"])
            bad = [f"{c[a]} seed {s}: {v['blowup']}" for a in ("A", "B") for s, v in R[case][a].items() if v.get("blowup")]
            rows[case] = {"gmean_m_A": mA, "gmean_m_B": mB, "G": mA / mB if mA and mB else None,
                          "band": max(BAND, sA, sB) if sA and sB else None, "blowups": bad}
        G0 = rows[c["floor"]]["G"] if c.get("floor") else 1.0
        for case in c["cases"]:
            w = rows[case]
            w["verdict"] = ("unresolved: " + "; ".join(w["blowups"]) if w["blowups"] else
                            verdict(w["G"], w["band"], G0 or 1.0) if w["G"] else "not read")
        if c.get("floor") and rows[c["floor"]]["G"]:
            f = rows[c["floor"]]
            f["verdict"] = "floor: " + ("gap survives" if not (1 / f["band"] <= f["G"] <= f["band"]) else "level")
        res[name] = {"A": c["A"], "B": c["B"], "G0": G0, "cases": rows, "runs": R}
        figure(name + sfx, c, R, cases)
    json.dump(res, open(os.path.join(DATA, f"ft_read{sfx}.json"), "w"), indent=1)
    for name, v in res.items():
        print(name, f"A={v['A']} B={v['B']} G0={v['G0']}")
        for case, w in v["cases"].items():
            print(f"  {case:18s} m_A {w['gmean_m_A']} m_B {w['gmean_m_B']} G {w['G']} band {w['band']} {w.get('verdict', '')}")


def figure(name, c, R, cases):
    """per arm the three seeds' m on each case (x: the cases in the design's order), log y; per case the quintiles"""
    arms = {c[a]: {"label": ARMS[c[a]][0], "color": ARMS[c[a]][1], "marker": ARMS[c[a]][2], "line": "",
                   **({"open": True} if a == "A" else {})} for a in ("B", "A")}
    recs = [{"arm": c[a], "x": i + (0.1 if a == "A" else -0.1), "y": v["m"]}
            for i, case in enumerate(cases) for a in ("A", "B") for v in R[case][a].values() if "m" in v]
    if not recs:
        return
    spec = {"kind": "metric", "out": os.path.join(FIGS, f"fgft_{name}_m"), "arms": arms, "legend": "upper left",
            "yscale": "log", "ylabel": YM, "xlabel": "fine-tuned process", "room": True,
            "xticks": list(range(len(cases))), "xticklabels": [CASES[x] for x in cases], "records": recs}
    specs = [spec]
    for case in cases:
        rq = [{"arm": c[a], "x": q["x"], "y": q["m"]} for a in ("A", "B") for v in R[case][a].values() if "q" in v
              for q in v["q"]]
        if rq:
            specs.append({"kind": "metric", "out": os.path.join(FIGS, f"fgft_{name}_{case}_quintiles"),
                          "arms": {k: dict(v, line="") for k, v in arms.items()}, "legend": "upper left", "room": True,
                          "process": CASES[case], "process_loc": "lower right", "xscale": "log", "yscale": "log",
                          "xlabel": r"$\sqrt{\hat s}$ [GeV]", "ylabel": YM, "records": rq})
    for sp in specs:
        p = sp["out"] + ".spec.json"
        json.dump(sp, open(p, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


def selftest():
    rng = np.random.default_rng(0)
    sq = rng.uniform(100, 1000, 5000)
    m = measures(rng.normal(0, 0.1, 5000), sq, np.quantile(sq, np.linspace(0, 1, NQ + 1)))
    assert abs(m["m"] - 0.0674) < 0.005 and sum(q["n"] for q in m["q"]) == 5000, m
    assert verdict(3.0, 2.38) == "B better" and verdict(0.3, 2.38) == "A better" and verdict(1.5, 2.38) == "level"
    assert verdict(5.0, 2.38, G0=3.0) == "level" and verdict(8.0, 2.38, G0=3.0) == "B better"
    assert blew_up(np.array([0.1, np.nan]), None) and blew_up(np.zeros(3), [1.0, 0.5, 1.2]) and not blew_up(np.zeros(3), [1.0, 0.5, 0.6])
    print("selftest ok")


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "site":
        site(rest)
    elif cmd == "fetch":
        i = rest.index("--site"); s = rest[i + 1]; fetch(s, rest[:i] + rest[i + 2:])
    elif cmd == "collect":
        collect(rest[0])
    elif cmd == "analyse":
        analyse(best="--best" in rest)
    else:
        selftest()
