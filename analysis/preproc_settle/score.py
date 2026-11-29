"""Readout of the preprocessing test (plan entry preproc_settle, step 7) for the settings tools/kit_zoom.py and
analysis/zng_uq/benchmark.py do not cover: the catalog cell's zero-shot held-out axes, per class, and the fine-tunes
scored on their own test split (catalog H5 one-loop, any run writing preds_test.npz). The KIT strata, the KIT one-loop
t t~ fine-tunes (kit_benchmark/predictions.h5) and Z+ng per n stay in those two tools.

Per event r = ln(|M|^2_pred / |M|^2_true) (one loop: the magnitude). Per probe or process: median |r| (D636, the test's
measure), median |Delta| with Delta = exp(r) - 1 beside it, MSE(r), the events scored; events whose truth sits at an
abslog floor (sign-changing one-loop pools, tools/zero_shot_parent.py at_floor) are left out of every measure and
counted (floor_share); lnmed_all keeps them, each at the worst |r| (no event cut), and a sign-head parent's
wrong-sign share goes beside. Per class: the median over the class's probes (analysis/catalog_v4/census_classes.json through
mixture_ab.class_of); per axis: the median over its classes; an arm with several seeds: the median over seeds of each.

    python analysis/preproc_settle/score.py zs <tag> <arm>=<pred dir>[,<pred dir>...] ...
        (a CPU job on CC; the same call again once it has ended reads it) -> data/score_zs_<tag>.json
        <pred dir>: a zero_shot_parent --save-dir root holding <axis>/<probe>.npz (scripts/job_catalog_v3_short.sh PRED)
    python analysis/preproc_settle/score.py ft <tag> <arm>=<run dir>[,<run dir>...] ...   -> data/score_ft_<tag>.json
        <run dir>: a run with evaluation.save_predictions; sigma_stage/preds_test.npz (a HETEROSC run's final model,
        D276) before preds_test.npz
    python analysis/preproc_settle/score.py fig19 <tag> <x arm> <y arm> [--measure lnmed|mse]
        -> figs/fig19_<tag>_<x>_<y>.{png,pdf}: per held-out probe (median over seeds), y arm's zero-shot measure against
        x arm's, coloured held out within the pretrained multiplicities and energies (every axis but H2p5, H7E), 2 -> 5
        (H2p5), above the pretrained energies (H7E), dashed y = x: D643's layout through paper_sec3_figs.scatter_ax
        Seeds or classes missing are listed (zs) or fail the read (a seed without an axis; ft: a seed without
        preds_test.npz); fine-tunes carry the wrong-sign share beside |ln ratio|, which reads the magnitude.
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
DATA, FIGS = os.path.join(HERE, "data"), os.path.join(HERE, "figs")
AXES = ("H1", "H2", "H2p5", "H3", "H5", "H6", "H7E", "H7c")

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
    o = out[d] = {"_skipped": {}, "_missing_axes": []}
    for ax in axes:
        fs = sorted(glob.glob(os.path.join(d, ax, "*.npz")))
        if not fs:
            o["_missing_axes"].append(ax)
        for f in fs:
            z = np.load(f)
            if z["q"].size == 0:           # a parent without a prediction for a new process (zero_shot_parent): counted
                o["_skipped"].setdefault(ax, []).append(os.path.basename(f)[:-4])
                continue
            keep = ~z["at_floor"].astype(bool) if z["at_floor"].size else np.ones(z["t"].size, bool)
            m = measures(z["q"][keep].astype(np.float64) - z["t"][keep].astype(np.float64))
            m["floor_share"] = float(1 - keep.mean())
            # every event kept: a floor event (its truth magnitude unknown below s) counted as the worst |r|
            ra = np.abs(z["q"].astype(np.float64) - z["t"].astype(np.float64)); ra[~keep] = np.inf
            m["lnmed_all"] = float(np.median(ra))
            if "sign_pred" in z.files and z["sign_pred"].size:   # a sign-head parent on a signed probe
                m["wrong_sign"] = float(np.mean(z["sign_pred"] != z["sign_true"]))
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
    ts, ps_ = z["raw_truth"].reshape(-1).astype(np.float64), z["raw_pred"].reshape(-1).astype(np.float64)
    t, p = np.abs(ts), np.abs(ps_)
    pid, names = z["process_id"].reshape(-1), [str(x) for x in z["names"]]
    # the sign: a sign-head run's own [pred, true] > 0 (experiment.py preds_<split>.npz "sign"), else the signs of the
    # raw values; |ln ratio| reads the magnitude, so the wrong-sign share goes beside it on every process
    sg = z["sign"].astype(bool) if "sign" in z.files else np.stack([ps_ > 0, ts > 0], 1)
    ok = (t > 0) & (p > 0)
    procs = {}
    for i in sorted(set(pid.tolist())):
        m = pid == i
        procs[names[i]] = dict(measures(np.log(p[m & ok]) - np.log(t[m & ok])), nonpositive=int((m & ~ok).sum()),
                               neg_truth_share=float(np.mean(~sg[m, 1])), wrong_sign=float(np.mean(sg[m, 0] != sg[m, 1])))
    out[d] = {"file": f, "procs": procs}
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


ZS_KEYS = ("lnmed", "relmed", "mse", "lnmed_all", "wrong_sign")   # the last two where every probe has them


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
                per_seed.append({c: {k: _med([m[k] for m in ms]) for k in ZS_KEYS if all(k in m for m in ms)}
                                 for c, ms in by.items()})
            if not any(per_seed):
                continue
            # a seed without this axis or a class fails the read: listed, never dropped in silence
            miss = [d for d, s in zip(dirs, per_seed) if not s]
            if miss:
                raise SystemExit(f"score zs: arm {arm} has no {ax} reads in {miss}")
            common = set.intersection(*(set(s) for s in per_seed))
            lost = sorted(set.union(*(set(s) for s in per_seed)) - common)
            classes = {c: {k: _med([s[c][k] for s in per_seed]) for k in per_seed[0][c] if all(k in s[c] for s in per_seed)}
                       for c in sorted(common)}
            o[ax] = {"n_classes": len(classes), "classes": classes, "classes_not_in_every_seed": lost,
                     "skipped_probes": {d: per_dir.get(d, {}).get("_skipped", {}).get(ax, []) for d in dirs},
                     "axis": {k: _med([v[k] for v in classes.values()]) for k in ZS_KEYS
                              if classes and all(k in v for v in classes.values())}}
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
        miss = [d for d in ds if raw[d].get("missing")]
        if miss:   # a seed without predictions fails the read: never an arm with fewer seeds in silence
            raise SystemExit(f"score ft: arm {arm}: no preds_test.npz in {miss}")
        procs = set.intersection(*(set(raw[d]["procs"]) for d in ds))
        lost = sorted(set.union(*(set(raw[d]["procs"]) for d in ds)) - procs)
        agg[arm] = {p: {k: _med([raw[d]["procs"][p][k] for d in ds]) for k in ("lnmed", "relmed", "mse", "wrong_sign")}
                    for p in sorted(procs)}
        if lost:
            agg[arm]["_procs_not_in_every_seed"] = lost
    res = {"arms": arms, "per_dir": raw, "agg": agg}
    f = os.path.join(DATA, f"score_ft_{tag}.json")
    json.dump(res, open(f, "w"), indent=0)
    print(json.dumps(agg)[:2000])
    print("->", f)


def fig19(tag, xa, ya, measure="lnmed"):
    """D643's layout as analysis/catalog_v4/paper_sec3_figs.target() draws it: one point per held-out probe (the
    median over seeds), every axis but 2 -> 5 and the energy probes in one group, through its scatter_ax."""
    import plot_style as ps
    sys.path.insert(0, os.path.join(ROOT, "analysis", "catalog_v4"))
    from paper_sec3_figs import scatter_ax
    r = json.load(open(os.path.join(DATA, f"score_zs_{tag}.json")))
    pd, arms = r["per_dir"], r["arms"]

    def probes(arm, ax):
        per = [pd[d].get(ax, {}) for d in arms[arm]]
        common = set.intersection(*(set(x) for x in per)) if per else set()
        return {p: float(np.median([x[p][measure] for x in per])) for p in common}
    lab = {"lnmed": r"median $|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$",
           "mse": r"MSE$(\ln|\mathcal{M}|^2)$"}[measure]
    groups = []
    for grp, gl in ((None, "held out, multiplicity\nand energy as pretrained"),
                    ("H2p5", "held out, $2\\to5$\n(pretrained $\\leq2\\to4$)"),
                    ("H7E", "held out, $6\\!-\\!20$ TeV\n(pretrained $\\leq6$ TeV)")):
        xs, ys = [], []
        for a in AXES:
            if (a if a in ("H2p5", "H7E") else None) != grp:
                continue
            px, py = probes(xa, a), probes(ya, a)
            for p in sorted(set(px) & set(py)):
                xs.append(px[p]); ys.append(py[p])
        groups.append((gl, np.array(xs), np.array(ys)))
    fig, ax = ps.figure()
    scatter_ax(ax, [g for g in groups if len(g[1])], f"zero-shot {lab},\n{xa}", f"zero-shot {lab},\n{ya}",
               f"fig19_{tag}", legend="upper left")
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
