#!/usr/bin/env python3
"""Score a finished single-process run on the KIT hard phase-space benchmark: predictions in its layout, its scores.

    python tools/kit_predict.py <run_dir> [--splits hard_test bulk_test] [--out <dir>]

The run's recipe names one KIT dataset (kit_<file>__<target>[__hard], tools/kit_hardps.py). Every stratum of the
splits asked is written as one test pool, the run is rebuilt on it with its best weights (tools/rebuild_run.rebuild:
its own statistics, dtype and preprocessing), and each event's prediction is put back in the file's order as
log10 |M|^2 of the benchmark's target (the alpha_s stripping undone):
    log10 pred = log10 truth + (pred_z - truth_z) * prepd_std / ln 10,
the residual in the network's standardized ln target, exact for any per-event factor divided out of both.
A run on a subtracted target (data.target_loop_subtract, T = V/B - O) is not ln-exact: its T is undone and O added
back per event first, the residual then ln|V/B_pred| - ln V/B_true (vb_ln_residual).
Writes <out>/predictions.h5 (<split>/<stratum>/log10_<...>, the truth's dataset name) and runs the benchmark's own
src/evaluate.py on it into <out>/kit_result.json (its stdout table into kit_result.txt). <out> defaults to
<run_dir>/kit_benchmark.
--h5 <file>: the strata of another file in the benchmark's layout (new events of the run's process); a group without
the target is predicted from a unit placeholder truth (log10 pred = the residual / ln 10, the same identity), and then
nothing is scored.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tools import kit_hardps as kh  # noqa: E402


def run_target(run_dir):
    import yaml
    from omegaconf import OmegaConf
    from tools.rebuild_run import load_cfg
    cfg = load_cfg(run_dir)
    rec = yaml.safe_load(open(os.path.expandvars(str(cfg.data.processes_file))))
    (spec,) = rec["processes"]
    return spec["name"]


def vb_ln_residual(pred, truth, mean, std, trafos, offset, exact=None):
    """(ln|V/B_pred| - ln V/B_true, V/B_pred, V/B_true rebuilt) of a run on T = V/B - O (data.target_loop_subtract):
    the network's standardized predictions and truths undone to T, then O added back per event. `exact`: the rows'
    own V/B, scored in place of the rebuilt truth, which carries the float32 storage of the standardized T (~1e-7 |T|
    of error, most of V/B where V/B << O); the rebuilt one is still returned for the alignment check"""
    from preprocessing import undo_preprocess_amplitude
    p = undo_preprocess_amplitude(np.asarray(pred, np.float64).reshape(-1), mean, std, trafos) + offset
    t = undo_preprocess_amplitude(np.asarray(truth, np.float64).reshape(-1), mean, std, trafos) + offset
    ref = t if exact is None else np.asarray(exact, np.float64).reshape(-1)
    assert (ref > 0).all(), "a non-positive V/B truth (the signed case is not wired here)"
    return np.log(np.abs(p)) - np.log(ref), p, t


def predict(run_dir, splits, out, h5=None, audit=False):
    """`h5`: score the strata of another file in the benchmark's layout and the run's file's metadata (default the
    run's own file), e.g. tools/kit_threshold_scan.py's scan points. `audit` (a subtraction run scored before the
    exact-truth fix): no forward pass; the rebuilt truth is compared with the rows' V/B event by event and the kept
    predictions.h5 is rescored on the exact truth into predictions_exact.h5 and truth_audit.json"""
    import h5py
    import torch
    from tools.rebuild_run import rebuild
    # CPU predictions move with the thread count: tt virtual softpair by 3.8e-4 in log10 at 32 threads (package v2,
    # FA-ccin2p3-2d0c78fe), the asymptotic-factor models by up to 5.5e-3 at 4 threads and not at all at 1 (package v5,
    # FA-ccin2p3-d56c5264 vs FA-ccin2p3-83880457): pinned to 1 (README)
    torch.set_num_threads(int(os.environ.get("KIT_THREADS", 1)))
    name = run_target(run_dir)
    stem, target, _ = kh.parse(name)
    src = h5 or kh.h5_path(stem)
    lname = kh.log10_name(stem, target, src)
    blocks, rows = [], []
    for split in splits:
        for st in kh.strata(stem, split, src):
            r = kh.stratum_rows(stem, target, split, st, src)
            assert (r[:, -1] > 0).all(), f"{split}/{st}: a non-positive target (the signed case is not wired here)"
            blocks.append((split, st, len(r)))
            rows.append(r)
    assert rows, f"none of the splits {splits} in {src}"
    rows = np.concatenate(rows, axis=0)
    os.makedirs(out, exist_ok=True)
    pool = os.path.join(out, "kit_strata_pool.npy")
    np.save(pool, rows)
    # the per-event alpha_s sidecar data.target_physics_orders reads beside every pool (the file's fixed alpha_s)
    with h5py.File(src, "r") as f:    # the scored file's alpha_s, as stratum_rows' strip factor
        a_s = float(json.loads(f.attrs["metadata"])["alpha_s"])
    np.save(pool[:-len(".npy")] + ".alphas.npy", np.full(len(rows), a_s))
    import yaml
    if yaml.safe_load(open(os.path.join(run_dir, "config.yaml")))["data"].get("target_over_born"):
        # a V/B run: the scored events' exact Born beside the pool, from the same file's born target
        with h5py.File(src, "r") as f:   # a missing born would be read as 1 (group_rows' placeholder): refuse
            assert all("born" in f[f"{sp}/{st}"] for sp, st, _ in blocks), "a V/B run needs the exact born in every group"
        meta = kh.metadata(stem)
        born = (np.concatenate([kh.stratum_rows(stem, "born", sp, st, src)[:, -1] for sp, st, _ in blocks])
                * kh.strip_factor(meta, "born"))
        kh.write_born(born, pool)
    exp, loader = rebuild(run_dir, "test", pool, len(rows), event_frame=True)
    trafos = [list(t) for t in (getattr(exp, "_amp_trafos_pp", None) or [exp.cfg.data.amp_trafos])]
    sub = exp.cfg.data.get("target_loop_subtract", None)
    if audit:
        assert sub, "--audit-truth is for subtraction runs (data.target_loop_subtract)"
        # the truth the scoring saw: the stored standardized target, in the loaders' (split index) order
        truth = np.asarray(exp.all_amplitudes, np.float64)[exp._split_indices["test"]].reshape(-1)
        pred, sig = truth, None
    else:
        with torch.no_grad():
            pred, truth, sig = exp._collect_predictions(loader)
    perm = np.asarray(exp._role_perm["test"])[:len(np.asarray(pred).reshape(-1))]
    if sub:
        # data.target_loop_subtract: the network fits T = V/B - O (signed); V/B = T + O is rebuilt per event before
        # the ln residual, the exact Born cancelling (kit_benchmark step 29)
        assert len(trafos) == 1 and trafos[0][1:] == ["standardization"], trafos
        O = np.asarray(exp.all_amp_offset, np.float64)[exp._split_indices["test"]].reshape(-1)
        vb_rows = rows[perm, -1] / born[perm]    # the rows' own V/B (target over the exact Born), scored as the truth
        res_ln, vb_pred, vb_true = vb_ln_residual(pred, truth, float(exp.prepd_mean[0]), float(exp.prepd_std[0]),
                                                  trafos[0], O, exact=vb_rows)
        if audit:
            return audit_truth(out, src, lname, blocks, perm, np.log(np.abs(vb_true)) - np.log(vb_rows), pool)
        # alignment check: the rebuilt V/B equals the scored rows' own V/B, file order
        # (to 1e-6 of max(V/B, |O|): the rebuilt one carries ~1e-7 |T|, a misalignment is off by order one)
        assert (np.abs(vb_true - vb_rows) <= 1e-6 * np.maximum(vb_rows, np.abs(O))).all(), \
            f"T + offset != V/B of the rows: max rel {np.max(np.abs(vb_true / vb_rows - 1)):.3g}"
        print(f"target_loop_subtract={sub}: offset added back on {len(O)} events; V/B_pred <= 0 on "
              f"{int((vb_pred <= 0).sum())}")
    else:
        assert all(t == ["log", "standardization"] for t in trafos), (
            f"the residual is ln-exact only under [log, standardization]; the run resolved {trafos}")
        res_ln = (np.asarray(pred, np.float64).reshape(-1) - np.asarray(truth, np.float64).reshape(-1)) \
            * float(exp.prepd_std[0])
    res = np.full(len(rows), np.nan)
    res[perm] = res_ln
    assert np.isfinite(res).all(), "an event without a prediction"
    # shortcut: sigma_ln is written for ln-space targets only (a subtraction run's sigma is in T units), no KIT tt reader needs it
    if sig is not None and not sub:
        # HETEROSC: each event's sigma in ln|M|^2 units (the network's standardized sigma times prepd_std), file order
        sg = np.full(len(rows), np.nan)
        sg[perm] = np.asarray(sig, np.float64).reshape(-1)[:len(res_ln)] * float(exp.prepd_std[0])
        np.save(os.path.join(out, "sigma_ln.npy"), sg)
    path = os.path.join(out, "predictions.h5")
    i = 0
    with h5py.File(src, "r") as t, h5py.File(path, "w") as f:
        for split, st, n in blocks:
            g = t[f"{split}/{st}"]
            tr = g[lname][:] if lname in g else np.zeros(n)    # no truth: log10 of the unit placeholder
            f[f"{split}/{st}/{lname}"] = tr + res[i:i + n] / np.log(10.0)
            i += n
        f.attrs["run_dir"] = os.path.abspath(run_dir)
        f.attrs["dataset"] = name
    os.remove(pool)
    os.remove(pool[:-len(".npy")] + ".alphas.npy")
    return stem, path


def audit_truth(out, src, lname, blocks, perm, e_ln, pool):
    """truth_audit.json: per stratum, the events whose rebuilt truth is off the exact V/B (|e| = |ln(V/B_rebuilt /
    V/B_exact)|) by more than 1e-4 / 1e-6 / 1e-7 and the largest |e|; the median |ln ratio| of the kept predictions
    as scored (rebuilt truth) and rescored on the exact truth (residual + e, the same predictions)"""
    import h5py
    e = np.full(len(perm), np.nan)
    e[perm] = e_ln
    assert np.isfinite(e).all(), "an event without a rebuilt truth"
    kept, new = os.path.join(out, "predictions.h5"), os.path.join(out, "predictions_exact.h5")
    rep, i = {}, 0
    with h5py.File(src, "r") as t, h5py.File(kept, "r") as k, h5py.File(new, "w") as f:
        for split, st, n in blocks:
            tr = t[f"{split}/{st}/{lname}"][:]
            old = (k[f"{split}/{st}/{lname}"][:] - tr) * np.log(10.0)    # the scored ln residual
            ee = e[i:i + n]
            f[f"{split}/{st}/{lname}"] = tr + (old + ee) / np.log(10.0)
            a = np.abs(ee)
            rep[f"{split}/{st}"] = {"n": int(n), "n_gt_1e-4": int((a > 1e-4).sum()), "n_gt_1e-6": int((a > 1e-6).sum()),
                                    "n_gt_1e-7": int((a > 1e-7).sum()), "max_abs_e": float(a.max()),
                                    "lnmed_scored": float(np.median(np.abs(old))),
                                    "lnmed_exact": float(np.median(np.abs(old + ee)))}
            i += n
        f.attrs.update(dict(k.attrs))
    os.remove(pool)
    os.remove(pool[:-len(".npy")] + ".alphas.npy")
    json.dump(rep, open(os.path.join(out, "truth_audit.json"), "w"), indent=1)
    tot = {q: sum(r[q] for r in rep.values()) for q in ("n", "n_gt_1e-4", "n_gt_1e-6", "n_gt_1e-7")}
    print("TRUTH_AUDIT " + json.dumps({"out": out, **tot, "max_abs_e": max(r["max_abs_e"] for r in rep.values())}))
    return None, new


def evaluate(stem, pred_path, out, h5=None):
    ev = os.path.join(os.path.dirname(os.path.dirname(kh.kit_dir())), "src", "evaluate.py")
    if not os.path.exists(ev) or stem.startswith(("uq_", "uq2_")):    # the KIT scorer reads KIT files only
        print(f"no benchmark scorer at {ev}: predictions only")
        return None
    res = os.path.join(out, "kit_result.json")
    # the benchmark's own scorer, run isolated (-I) from its directory's files
    p = subprocess.run([sys.executable, "-I", ev, h5 or kh.h5_path(stem), pred_path, res], capture_output=True, text=True)
    assert p.returncode == 0, f"the benchmark's evaluate.py failed:\n{p.stdout[-2000:]}\n{p.stderr[-4000:]}"
    open(os.path.join(out, "kit_result.txt"), "w").write(p.stdout)
    print(p.stdout)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--splits", nargs="+", default=["hard_test", "bulk_test"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--h5", default=None, help="score the strata of this file (the benchmark's layout and targets) "
                    "instead of the run's own benchmark file, e.g. new events of the same process")
    ap.add_argument("--check-rebuild", type=int, default=0, metavar="N",
                    help="only rebuild the run on the first N bulk_test events (its stats asserted), then exit: a CPU check")
    ap.add_argument("--audit-truth", action="store_true", help="a subtraction run scored on the rebuilt truth: compare "
                    "it with the rows' exact V/B and rescore the kept predictions on it (no forward pass, CPU)")
    a = ap.parse_args()
    if a.check_rebuild:
        import tempfile
        from tools.rebuild_run import rebuild
        stem, target, _ = kh.parse(run_target(a.run_dir))
        r = kh.stratum_rows(stem, target, "bulk_test", kh.strata(stem, "bulk_test")[0])[:a.check_rebuild]
        d = tempfile.mkdtemp(prefix="kitcheck_", dir=os.environ.get("SCRATCH"))
        pool = os.path.join(d, "pool.npy")
        np.save(pool, r)
        np.save(pool[:-len(".npy")] + ".alphas.npy", np.full(len(r), float(kh.metadata(stem)["alpha_s"])))
        exp, _ = rebuild(a.run_dir, "test", pool, len(r))
        print(f"REBUILD_OK {a.run_dir} mom_div {exp.mom_div}")
        return
    out = a.out or os.path.join(a.run_dir, "kit_benchmark")
    if a.audit_truth:
        predict(a.run_dir, a.splits, out, a.h5, audit=True)
        return
    stem, path = predict(a.run_dir, a.splits, out, a.h5)
    import h5py
    _, target, _ = kh.parse(run_target(a.run_dir))
    with h5py.File(a.h5 or kh.h5_path(stem), "r") as f:
        truth = all(target in f[f"{sp}/{st}"] for sp in a.splits if sp in f for st in f[sp])
    r = evaluate(stem, path, out, a.h5) if truth else None
    print(json.dumps({"predictions": path, "result": r}))


if __name__ == "__main__":
    main()
