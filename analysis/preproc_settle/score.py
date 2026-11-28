"""Readout of the preprocessing test (plan entry preproc_settle, step 7) for the settings tools/kit_zoom.py and
analysis/zng_uq/benchmark.py do not cover: the catalog cell's zero-shot held-out axes, per class, and the fine-tunes
scored on their own test split (catalog H5 one-loop, any run writing preds_test.npz). The KIT strata, the KIT one-loop
t t~ fine-tunes (kit_benchmark/predictions.h5) and Z+ng per n stay in those two tools.

Per event r = ln(|M|^2_pred / |M|^2_true) (one loop: the magnitude). Per probe or process: median |r| (D636, the test's
measure), median |Delta| with Delta = exp(r) - 1 beside it, MSE(r), the events scored; events whose truth sits at an
abslog floor (sign-changing one-loop pools, tools/zero_shot_parent.py at_floor) are left out of every measure and
counted (floor_share). Per class: the median over the class's probes (analysis/catalog_v4/census_classes.json through
mixture_ab.class_of); per axis: the median over its classes; an arm with several seeds: the median over seeds of each.

    python analysis/preproc_settle/score.py zs <tag> <arm>=<pred dir>[,<pred dir>...] ...
        (a CPU job on CC; the same call again once it has ended reads it) -> data/score_zs_<tag>.json
        <pred dir>: a zero_shot_parent --save-dir root holding <axis>/<probe>.npz (scripts/job_catalog_v3_short.sh PRED)
    python analysis/preproc_settle/score.py ft <tag> <arm>=<run dir>[,<run dir>...] ...   -> data/score_ft_<tag>.json
        <run dir>: a run with evaluation.save_predictions; sigma_stage/preds_test.npz (a HETEROSC run's final model,
        D276) before preds_test.npz
    python analysis/preproc_settle/score.py fig19 <tag> <x arm> <y arm> [--measure lnmed|mse]
        -> figs/fig19_<tag>_<x>_<y>.{png,pdf}: per held-out class, y arm's zero-shot measure against x arm's, coloured
        held out within the pretrained multiplicities and energies (H1, H2, H3, H6, H7c), 2 -> 5 (H2p5), above the
        pretrained energies (H7E), dashed y = x (D643's layout)
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
DATA, FIGS = os.path.join(HERE, "data"), os.path.join(HERE, "figs")
AXES = ("H1", "H2", "H2p5", "H3", "H5", "H6", "H7E", "H7c")
GROUPS = (("within", ("H1", "H2", "H3", "H6", "H7c")), ("2to5", ("H2p5",)), ("energy", ("H7E",)))

MEASURES = '''
import numpy as np
def measures(r):
    a = np.abs(r)
    return {"n": int(r.size), "lnmed": float(np.median(a)), "relmed": float(np.median(np.abs(np.expm1(r)))),
            "mse": float(np.mean(r ** 2))}
'''

REMOTE_ZS = MEASURES + '''
import glob, json, os, sys
axes = json.loads(sys.argv[1])
out = {}
for d in json.loads(sys.argv[2]):
    o = out[d] = {}
    for ax in axes:
        for f in sorted(glob.glob(os.path.join(d, ax, "*.npz"))):
            z = np.load(f)
            if z["q"].size == 0:           # a parent without a prediction for a new process (zero_shot_parent)
                continue
            keep = ~z["at_floor"].astype(bool) if z["at_floor"].size else np.ones(z["t"].size, bool)
            m = measures(z["q"][keep].astype(np.float64) - z["t"][keep].astype(np.float64))
            m["floor_share"] = float(1 - keep.mean())
            o.setdefault(ax, {})[os.path.basename(f)[:-4]] = m
print("PSZS " + json.dumps(out))
'''

REMOTE_FT = MEASURES + '''
import json, os, sys
out = {}
for d in json.loads(sys.argv[1]):
    f = next((x for x in (os.path.join(d, "sigma_stage", "preds_test.npz"), os.path.join(d, "preds_test.npz"))
              if os.path.exists(x)), None)
    if f is None:
        out[d] = {"missing": True}
        continue
    z = np.load(f)
    t, p = np.abs(z["raw_truth"].reshape(-1).astype(np.float64)), np.abs(z["raw_pred"].reshape(-1).astype(np.float64))
    pid, names = z["process_id"].reshape(-1), [str(x) for x in z["names"]]
    ok = (t > 0) & (p > 0)
    out[d] = {"file": f, "procs": {names[i]: dict(measures(np.log(p[(pid == i) & ok]) - np.log(t[(pid == i) & ok])),
                                                  nonpositive=int(((pid == i) & ~ok).sum()))
                                   for i in sorted(set(pid.tolist()))}}
print("PSFT " + json.dumps(out))
'''


def _arms(specs):
    a = {}
    for s in specs:
        k, v = s.split("=", 1)
        a[k] = v.split(",")
    return a


def _med(xs):
    return float(np.median(xs)) if len(xs) else None


def aggregate_zs(per_dir, arms, cls):
    """{arm: {axis: {"classes": {class: {measure: seed median of the class median}}, "axis": {measure: median over
    classes}, "n_classes": N}}} from the per-directory per-probe measures."""
    out = {}
    for arm, dirs in arms.items():
        o = out[arm] = {}
        for ax in AXES:
            per_seed = []
            for d in dirs:
                by = {}
                for probe, m in per_dir.get(d, {}).get(ax, {}).items():
                    by.setdefault(cls(probe), []).append(m)
                per_seed.append({c: {k: _med([m[k] for m in ms]) for k in ("lnmed", "relmed", "mse")} for c, ms in by.items()})
            common = set.intersection(*(set(s) for s in per_seed)) if per_seed and all(per_seed) else set()
            if not common:
                continue
            classes = {c: {k: _med([s[c][k] for s in per_seed]) for k in ("lnmed", "relmed", "mse")} for c in sorted(common)}
            o[ax] = {"n_classes": len(classes), "classes": classes,
                     "axis": {k: _med([v[k] for v in classes.values()]) for k in ("lnmed", "relmed", "mse")}}
    return out


def zs(tag, specs):
    from analysis.common.readers import site_python
    sys.path.insert(0, os.path.join(ROOT, "analysis", "catalog_v4"))
    import mixture_ab
    arms = _arms(specs)
    dirs = sorted({d for v in arms.values() for d in v})
    raw = site_python(REMOTE_ZS, ["'" + json.dumps(AXES) + "'", "'" + json.dumps(dirs) + "'"], "PSZS", timeout=3000)
    res = {"arms": arms, "per_dir": raw, "agg": aggregate_zs(raw, arms, mixture_ab.class_of())}
    f = os.path.join(DATA, f"score_zs_{tag}.json")
    json.dump(res, open(f, "w"), indent=0)
    for arm, axs in res["agg"].items():
        print(arm, {ax: (v["n_classes"], round(v["axis"]["lnmed"], 4)) for ax, v in axs.items()})
    print("->", f)


def ft(tag, specs):
    from analysis.common.readers import site_python
    arms = _arms(specs)
    dirs = sorted({d for v in arms.values() for d in v})
    raw = site_python(REMOTE_FT, ["'" + json.dumps(dirs) + "'"], "PSFT", timeout=3000)
    agg = {}
    for arm, ds in arms.items():
        procs = set.intersection(*(set(raw[d].get("procs", {})) for d in ds))
        agg[arm] = {p: {k: _med([raw[d]["procs"][p][k] for d in ds]) for k in ("lnmed", "relmed", "mse")} for p in sorted(procs)}
    res = {"arms": arms, "per_dir": raw, "agg": agg}
    f = os.path.join(DATA, f"score_ft_{tag}.json")
    json.dump(res, open(f, "w"), indent=0)
    print(json.dumps(agg)[:2000])
    print("->", f)


def fig19(tag, xa, ya, measure="lnmed"):
    import plot_style as ps
    r = json.load(open(os.path.join(DATA, f"score_zs_{tag}.json")))["agg"]
    lab = {"lnmed": r"median $|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$",
           "mse": r"MSE$(\ln|\mathcal{M}|^2)$"}[measure]
    style = {"within": (ps.C.blue, "o", "within"), "2to5": (ps.C.orange, "^", r"$2\to5$"),
             "energy": (ps.C.green, "s", r"$\sqrt{\hat s}>6$ TeV")}
    fig, ax = ps.figure()
    lo, hi = np.inf, 0.0
    for g, axes in GROUPS:
        xs, ys = [], []
        for a in axes:
            cx, cy = r[xa].get(a, {}).get("classes", {}), r[ya].get(a, {}).get("classes", {})
            for c in sorted(set(cx) & set(cy)):
                xs.append(cx[c][measure]); ys.append(cy[c][measure])
        if not xs:
            continue
        col, mk, gl = style[g]
        ax.plot(xs, ys, mk, mfc="none", color=col, label=gl)
        lo, hi = min(lo, min(xs), min(ys)), max(hi, max(xs), max(ys))
    ax.plot([lo, hi], [lo, hi], ls="--", color=ps.C.grey, label="$y=x$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(f"{lab}, {xa}"); ax.set_ylabel(f"{lab}, {ya}")
    ps.legend(ax, "upper left")
    ps.make_room(ax, max_growth=4)
    return ps.save(fig, os.path.join(FIGS, f"fig19_{tag}_{xa}_{ya}" + ("" if measure == "lnmed" else f"_{measure}")))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "zs":
        zs(sys.argv[2], sys.argv[3:])
    elif cmd == "ft":
        ft(sys.argv[2], sys.argv[3:])
    elif cmd == "fig19":
        m = sys.argv[sys.argv.index("--measure") + 1] if "--measure" in sys.argv else "lnmed"
        fig19(sys.argv[2], sys.argv[3], sys.argv[4], m)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
