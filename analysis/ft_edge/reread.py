"""Plan ft_edge step 1, the site half: per run of data/cells.json, its per-event predictions at the best checkpoint,
joined to the pool events they score, packed small for the home half (readout.py).

Predictions: <run>/sigma_stage/preds_{val,test}.npz (HETEROSC runs: the sigma stage scores the mu head frozen at its
best checkpoint, the run's reported model, D276), else $SCRATCH/zz_delta/<sweep>__<trial>/preds_*.npz
(tools/eval_delta.py). A run with neither is listed as missing. The pool: of the recipe's processes
(config.yaml data.processes_file), the frozen pool of that role whose |M|^2 at pool_row equals the saved truth on every
event (rtol TOL); its momenta give the regions. Per event: ln|M|^2_true, r = ln(pred/true), sqrt(s_hat) (the two
incoming), y_min = min over every pair of legs of |s_ij| / s_hat (features()), and the final-state particles' count;
per split, the whole split's standardised MSE, MSE(ln) and median |Delta| (`full`, the check against the recorded values).

    site run --job ccin2p3 FA -- python analysis/ft_edge/reread.py <set> [<set> ...]   (CC's runs of the sets)
    site run lxplus FA -- python analysis/ft_edge/reread.py --site lxplus <set> ...       (lxplus's, a short read)
        prints FTEDGE <json>: {tag: {run_dir, split: {pool, n, arrays(b64 npz)}} | {missing}}
"""
import base64, glob, io, json, os, sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from analysis.common.readers import split_pool  # noqa: E402


# source: a median over 2e5 events has a relative standard error ~1.25/sqrt(2e5) ~ 0.3%, far below the 1.01-1.40x
# seed spread of one cell (Z+4g, readout.json zng4g_seed_spread), so subsampling the 1e6 Z+4g split changes no read
N_MAX = 200000
TOL = 1e-6        # source: the saved truth is float32 (relative resolution 2^-24 ~ 6e-8); 1e-6 is 16x that, still far
                  # below the spacing of distinct |M|^2 values in a 1e4-row pool (chance nearest-value matches are ~1e-3 per event in a 1e4-row pool: negligible for the regions)
CONST_TOL = 1e-5  # a derived target is a linear function of the pool column (largest relative misfit): float32 truth over float64 column varies
                  # by < 2 x 6e-8 (seen: e+e- -> t t~ one loop col/born ratio constant to 5e-8); 1e-5 leaves room
MIN_SHARE = 0.5   # source: a real match covers every event (seen 0.999-1.0); a derived target gives chance hits only
                  # (seen: 1 of 5000), so any share between separates them; 0.5 is the midpoint
MOM_MAX = 20000   # source: the largest tree/one-loop test split here is 1e4 events; Z+4g's 1e6 (2e5 kept) is left out


def preds(rd, split):
    for f in (os.path.join(rd, "sigma_stage", f"preds_{split}.npz"),
              os.path.join(os.environ["SCRATCH"], "zz_delta", "__".join(os.path.normpath(rd).split(os.sep)[-2:]),
                           f"preds_{split}.npz")):
        if os.path.exists(f):
            return f
    return None


def candidates(rd, split):
    cfg = yaml.safe_load(open(os.path.join(rd, "config.yaml")))
    pf = str(cfg["data"].get("processes_file") or "").replace("${PROJECT_DIR}", ROOT)
    pf = pf if os.path.isabs(pf) else os.path.join(ROOT, pf)
    if pf and not os.path.exists(pf) and "/recipes/" in pf:   # a run trained on another site (copied here, site copy)
        pf = os.path.join(ROOT, "recipes", pf.split("/recipes/", 1)[1])
    procs = yaml.safe_load(open(pf))["processes"] if os.path.exists(pf) else []
    # the entry's pools and, for a load-time default-share mixture (mix_compose.py), its default_source's
    names = [p["name"] for p in procs] + [p.get("sampling", {}).get("default_source") for p in procs]
    # and the pool a default source reuses (mg.default_share_pools reads it first: dsh_udx_dxhu's first 1998 test
    # rows are pp13_udx_dxhu's, unmatched without it)
    import mg5_pipeline_final as mg
    names += [mg.PROCESSES.get(n, {}).get("reuse") for n in names[len(procs):] if n]
    dd = os.environ["DATA_DIR"]
    return sorted({f for n in names if n for f in glob.glob(os.path.join(dd, "**", f"*{n}_*{split}*.npy"),
                                                               recursive=True)})


def features(rows):
    """sqrt(s_hat) and y_min = min over every pair of legs of |s_ij| / s_hat, s_ij = (p_i + p_j)^2 for two finals or two
    incoming, (p_i - p_j)^2 for an incoming and a final (a 2->2's t and u: the forward region; 2->n: also the
    soft and collinear ones)."""
    n = (rows.shape[1] - 1) // 5
    p, ids, m2 = split_pool(rows, n)
    mink = lambda a: a[..., 0] ** 2 - (a[..., 1:] ** 2).sum(-1)
    s = mink(p[:, 0] + p[:, 1])
    sij = np.stack([np.abs(mink(p[:, i] + (1 if (i < 2) == (j < 2) else -1) * p[:, j]))
                    for i in range(n) for j in range(i + 1, n) if not (i == 0 and j == 1)], 1)
    return np.sqrt(np.maximum(s, 0)), (sij / s[:, None]).min(1), n - 2


def one(rd, split):
    f = preds(rd, split)
    if f is None:
        return None
    z = np.load(f)
    t, q, row = z["raw_truth"].ravel().astype(np.float64), z["raw_pred"].ravel().astype(np.float64), z["pool_row"]
    # the whole split, before any subsample, for the check against the run's recorded numbers: the standardised MSE
    # (what val_loss_no_reg is on one process), MSE(ln) and median |Delta|
    full = {"mse_std": float(np.mean((z["pred"].ravel().astype(np.float64) - z["truth"].ravel()) ** 2)),
            "mse_ln": float(np.mean(np.log(q / t) ** 2)), "med_delta": float(np.median(np.abs(q / t - 1)))}
    if len(t) > N_MAX:   # shortcut: a fixed random 2e5 of a larger split (Z+4g: 1e6); medians to ~0.3%, all if needed
        keep = np.sort(np.random.default_rng(0).choice(len(t), N_MAX, replace=False))
        t, q, row = t[keep], q[keep], row[keep]
    rec = {"preds": f, "n": int(len(t)), "full": full}
    arr = {"lnt": np.log(t).astype(np.float32), "r": np.log(q / t).astype(np.float32), "row": row.astype(np.int64)}
    # each event found by its |M|^2 in the candidate pools (a composed mixture's rows index a pool built at load time,
    # mix_compose.py, so pool_row does not reach a stored file); s_hat and s_ij are invariants, so the frame of a
    # default-share row (the lhe pool's) does not matter
    sq, ym = np.full(len(t), np.nan), np.full(len(t), np.nan)
    hit = np.zeros(len(t), bool)
    mom = {}
    for c in candidates(rd, split):
        a = np.load(c, mmap_mode="r")
        rec.setdefault("candidates", []).append([c, list(a.shape)])
        if a.ndim != 2 or (a.shape[1] - 1) % 5:
            continue
        v = np.asarray(a[:, -1])
        o = np.argsort(v)
        vs = v[o]
        k = np.clip(np.searchsorted(vs, t), 1, len(v) - 1)
        k = np.where(np.abs(vs[k - 1] - t) < np.abs(vs[k] - t), k - 1, k)   # the nearest value
        ok = ~hit & (np.abs(vs[k] / t - 1) < TOL)
        if ok.any():
            rows = np.asarray(a[o[k[ok]]])
            x, y, nf = features(rows)
            sq[ok], ym[ok], hit[ok] = x, y, True
            if len(t) <= MOM_MAX:   # the momenta too, for other regions at home (n legs x 4, float32)
                mom.setdefault(rows.shape[1], np.full((len(t), rows.shape[1] - 1), np.nan, np.float32))[ok] = rows[:, :-1]
            rec.setdefault("pools", []).append([c, int(ok.sum())])
            rec["n_final"] = int(nf)
    if hit.mean() < MIN_SHARE:   # chance coincidences only (one event on b b~ > Z Z one loop): the target is derived
        sq[:], ym[:], hit[:] = np.nan, np.nan, False
        mom.clear(); rec.pop("pools", None)
        # a target derived from the pool's column (one-loop pools are stored, never composed: pool_row indexes the
        # file): the candidate whose |M|^2 at pool_row, or that over its Born sidecar, is a constant multiple of the
        # saved truth on every event
        for c in candidates(rd, split):
            a = np.load(c, mmap_mode="r")
            if a.ndim != 2 or (a.shape[1] - 1) % 5 or a.shape[0] <= row.max():
                continue
            rows = np.asarray(a[row])
            col = rows[:, -1].astype(np.float64)
            born = c[:-len(".npy")] + ".born.npy"
            B = np.load(born)[row].astype(np.float64) if os.path.exists(born) else None
            one_ = np.ones_like(col)
            p_in = rows[:, :8].astype(np.float64).reshape(-1, 2, 4).sum(1)
            ls = np.log(p_in[:, 0] ** 2 - (p_in[:, 1:] ** 2).sum(1))   # ln s of the incoming pair, as unshift_pools
            # alpha_s(sqrt s) as unshift_pools._factor takes it (a pool with the alpha_s/2pi prefactor)
            rj = c + ".recipe.json"
            # source: 0.118 is the generators' alpha_s(M_Z) default (compute_alphas, write_own_alphas), recorded in a
            # recipe only when it differs
            amz = float(json.load(open(rj)).get("alphas_mz", 0.118)) if os.path.exists(rj) else 0.118
            from mg5_pipeline_final import compute_alphas
            f = compute_alphas(np.exp(ls / 2), alphas_mz=amz)
            # the saved truth as a linear function of the stored column: a constant multiple of |M|^2 or of |M|^2/Born,
            # plus the shift the pool's finite part lost after the run trained (tools/unshift_pools.py, plan entry
            # ladder_data_check: stored - C_F(3 ln(s/m^2) + 5) x Born [x alpha_s/2pi], so Born x (1, ln s) [x alpha_s])
            fits = [("col", [col])] + ([("col, born", [col, B]), ("col/born", [col / B]), ("col/born, 1", [col / B, one_]),
                                        ("col, born, born ln s", [col, B, B * ls]),
                                        ("col/born, 1, ln s", [col / B, one_, ls]),
                                        ("col, born as, born as ln s", [col, B * f, B * f * ls]),
                                        ("col/born, as, as ln s", [col / B, f, f * ls])]
                                       if B is not None else [])
            for how, cols in fits:
                X = np.stack(cols, 1)
                if not np.all(np.isfinite(X)):
                    continue
                coef = np.linalg.lstsq(X, t, rcond=None)[0]
                dev = np.abs(X @ coef / t - 1)
                if dev.max() < CONST_TOL:
                    x, y, nf = features(rows)
                    sq[:], ym[:], hit[:] = x, y, True
                    rec["pools"] = [[c, int(len(t)), how, [float(k) for k in coef], float(dev.max())]]
                    rec["n_final"] = int(nf)
                    if len(t) <= MOM_MAX:
                        mom[rows.shape[1]] = rows[:, :-1].astype(np.float32)
                    break
            if hit.all():
                break
    rec["matched"] = int(hit.sum())
    arr["sqrts"], arr["ymin"] = sq.astype(np.float32), ym.astype(np.float32)
    if len(mom) == 1:
        arr["mom_ids"] = next(iter(mom.values()))
    b = io.BytesIO()
    np.savez_compressed(b, **arr)
    rec["arrays"] = base64.b64encode(b.getvalue()).decode()
    return rec


def tag(c):
    return f"{c['set']}|{c['target']}|{c['D']:g}|{c['arm']}|s{c['seed']}"


def last_attempt(rd):
    """The trial's attempt its search observed: a requeued trial (drive.py --retry-failed) runs in the first free
    <run_dir>_r<k> of its site (sweep/run_trial.py), so the finished attempt (its sigma_stage written) with the highest
    k; a failed attempt copied from another site holds none (step 7 t t~: trial_1877_r2 from Jean Zay finished,
    trial_1864_r1 from Jean Zay failed beside CC's finished trial_1864)"""
    import glob, re
    ks = [0] + [int(m.group(1)) for d in glob.glob(rd + "_r*") if (m := re.fullmatch(re.escape(rd) + r"_r(\d+)", d))]
    done = [k for k in ks if os.path.isdir(os.path.join(f"{rd}_r{k}" if k else rd, "sigma_stage"))]
    return (f"{rd}_r{max(done)}" if max(done) else rd) if done else rd


if __name__ == "__main__":
    args = sys.argv[1:]
    site = args[args.index("--site") + 1] if "--site" in args else "ccin2p3"
    cells = [c for c in json.load(open(os.path.join(ROOT, "analysis", "ft_edge", "data", "cells.json")))
             if c["set"] in args and c["site"] == site]
    out = {}
    for c in cells:
        rd = last_attempt(os.path.join(ROOT, c["run_dir"]))
        try:
            r = {s: one(rd, s) for s in ("val", "test")}
            out[tag(c)] = {"run_dir": os.path.relpath(rd, ROOT), **({"missing": "no predictions"} if not any(r.values()) else r)}
        except Exception as ex:  # a run whose directory or config is gone is listed, never dropped
            out[tag(c)] = {"run_dir": c["run_dir"], "missing": f"{type(ex).__name__}: {ex}"}
        print(tag(c), "missing" in out[tag(c)] and out[tag(c)]["missing"] or "ok", file=sys.stderr, flush=True)
    print("FTEDGE " + json.dumps(out))
