"""extrap_explain step 11 (design analysis/extrap_explain/step11_copy_design.txt, reviewed 2026-12-18): the copy question
on the fine-tunes (ours under D632) and the write-up's per-cell reads.

  build    on CC (a CPU job): per s4bft_ cell (data/s4bft_cells.json), its best trial's sigma_stage/preds_test.npz (CC's
           in place, Jean Zay's copied to <project>/zz_s4bft_copy_src/ by site copy) set on the rows of its parent's
           step 2 zero-shot read of the target ($SCRATCH/zz_catcase_read_runs_<run>/**/<target>.npz; scratch cells: the
           all-QN parent's read, the same test rows): q = t_zs + ln(raw_pred/raw_truth) in the read's row order, t,
           logF, pool, pool_row unchanged -> $SCRATCH/zz_s4bft_copy/<arm>_<D>/s4b/<target>.npz, and the zero-shot
           reads linked as <arm>_zs/s4b/<target>.npz, the reads mimic_measure.compute --group s4b takes. Per cell also
           the part C numbers: m, MSE of ln ratio, its quantiles and histogram, m and MSE per third of sqrt(s_hat)
           (step 2's third_edges). Prints one S4B_BUILD line; a cell that fails is listed with its error.
  curves --site S   on S: each of its cells' best trial's sweep result json (sweeps/<sweep>/results/) validation curve and
           its run dir's train_steps.npz training loss (median per validation interval; as trained: live weights, L2
           in) through tools/kit_curves.blowup, with best_step, lr and max grad norm per interval;
           prints one S4B_CURVES line.
"""
import argparse, glob, json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import storyline4b as S  # noqa: E402

K2D = {"2": "d10", "4": "d100", "6": "d1000"}
CELL = re.compile(r"s4bft_(.+?)_((?:v4|dc)_.+)_d(\d)_t\d+$")
OUT = "zz_s4bft_copy"
SRC = "zz_s4bft_copy_src"            # Jean Zay's preds_test.npz, under the CC project checkout, runs/-relative paths
JZ_RUNS = "/lustre/fswork/projects/rech/itg/ulm49ia/Foundational_Amplitudes/runs/"
HEDGES = np.linspace(-3, 3, 121)     # ln ratio histogram; the quantiles carry the tails
QS = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)


def parse(k):
    arm, t, d = CELL.match(k).groups()
    return arm, t, K2D[d]


def parent(arm):
    return S.A.RUNS["qn" if arm.startswith("scr_") else arm]


def zs_read(scratch, run, t):
    f = [x for x in glob.glob(os.path.join(scratch, "zz_catcase_read_runs_" + run, "**", t + ".npz"), recursive=True)
         if ".prev_" not in x]
    if len(f) != 1:
        raise FileNotFoundError(f"{len(f)} zero-shot reads of {t} by {run}")
    return f[0]


def on_rows(z0, p):
    """the fine-tune's prediction on the zero-shot read's rows, in its order: q = t + ln(raw_pred/raw_truth)"""
    pa, pb = np.asarray(z0["pool_row"]), np.asarray(p["pool_row"]).ravel()
    if len(pa) != len(pb) or not np.array_equal(np.sort(pa), np.sort(pb)):
        raise ValueError("other test rows than the zero-shot read")
    ib = np.argsort(pb)[np.argsort(np.argsort(pa))]   # pb[ib] == pa
    assert np.array_equal(pb[ib], pa)
    r = np.log(np.asarray(p["raw_pred"], float).ravel()[ib]) - np.log(np.asarray(p["raw_truth"], float).ravel()[ib])
    return np.asarray(z0["t"], float) + r, r


def cell_stats(r, sh, edges):
    i = np.digitize(sh, edges)
    third = [{"n": int((i == j).sum()), "m": float(np.median(np.abs(r[i == j]))), "mse": float(np.mean(r[i == j] ** 2))}
             if (i == j).any() else {"n": 0} for j in range(3)]
    return {"m": float(np.median(np.abs(r))), "mse": float(np.mean(r ** 2)), "n": int(len(r)),
            "q": np.quantile(r, QS).tolist(), "hist": np.histogram(np.clip(r, HEDGES[0], HEDGES[-1]), HEDGES)[0].tolist(),
            "thirds": third}


def build():
    import siteconf
    o = json.load(open(os.path.join(HERE, "data", "storyline4b.json")))
    cells = json.load(open(S.FT_CELLS))
    out, done_zs = {}, set()
    for k in sorted(cells):
        c = cells[k]
        try:
            arm, t, d = parse(k)
            run = parent(arm)
            zf = zs_read(siteconf.SCRATCH, run, t)
            z0 = dict(np.load(zf))
            pf = (os.path.join(c["run_dir"], "sigma_stage", "preds_test.npz") if c["site"] == "ccin2p3" else
                  os.path.join(siteconf.PROJECT_DIR, SRC, c["run_dir"][len(JZ_RUNS):], "sigma_stage", "preds_test.npz"))
            q, r = on_rows(z0, np.load(pf))
            dst = os.path.join(siteconf.SCRATCH, OUT, f"{arm}_{d}", "s4b")
            os.makedirs(dst, exist_ok=True)
            np.savez(os.path.join(dst, t + ".npz"), t=z0["t"], q=q.astype(np.float32), logF=z0["logF"], pool=z0["pool"],
                     pool_row=z0["pool_row"], split=z0.get("split", "test"))
            if not arm.startswith("scr_") and (arm, t) not in done_zs:
                zd = os.path.join(siteconf.SCRATCH, OUT, f"{arm}_zs", "s4b")
                os.makedirs(zd, exist_ok=True)
                ln = os.path.join(zd, t + ".npz")
                if not os.path.lexists(ln):
                    os.symlink(zf, ln)
                done_zs.add((arm, t))
            sh = S.read_momenta(z0)[2]
            out[k] = dict(cell_stats(r, sh, np.asarray(o["third_edges"][t])), zs_read=zf, preds=pf)
        except (OSError, KeyError, ValueError, AttributeError) as e:   # listed by name, never dropped
            out[k] = {"error": f"{type(e).__name__}: {e}"}
    print("S4B_BUILD " + json.dumps(out))


def sig(x):
    return None if x is None else [None if v is None or not np.isfinite(v) else float(f"{v:.4g}") for v in x]


def interval_median(step, y, ends):
    """per validation step s, the median of y over the steps (previous s, s] (kit_curves.train_pair's reading)"""
    out, prev = [], 0
    for s in ends:
        sel = y[(step > prev) & (step <= s) & np.isfinite(y)]
        out.append(float(np.median(sel)) if len(sel) else None)
        prev = s
    return out


def train_curve(run_dir, r):
    """the run dir's train_steps.npz (base_experiment._write_step_log: per-step loss as trained: live weights, the L2
    term in, not EMA) reduced to one value per validation of r's val_curve; with the interval's median lr and max grad
    norm; (None, None, None) when the run dir has none"""
    f = os.path.join(run_dir, "train_steps.npz")
    if not os.path.exists(f) or not r.get("val_steps"):
        return None, None, None
    z = np.load(f)
    st, ends = np.asarray(z["step"]), r["val_steps"]
    tr = interval_median(st, np.asarray(z["loss"], float), ends)
    lr = interval_median(st, np.asarray(z["lr"], float), ends) if "lr" in z.files else None
    gn = None
    if "grad_norm" in z.files:
        g, gn, prev = np.asarray(z["grad_norm"], float), [], 0
        for s in ends:
            sel = g[(st > prev) & (st <= s) & np.isfinite(g)]
            gn.append(float(sel.max()) if len(sel) else None)
            prev = s
    return tr, lr, gn


def curves(site):
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from kit_curves import blowup
    out = {}
    for k, c in sorted(json.load(open(S.FT_CELLS)).items()):
        if c["site"] != site:
            continue
        import siteconf
        # the sweep's result json of the best trial (ft_remote reads best_step there); the run dir's files listed
        fs = sorted(glob.glob(os.path.join(siteconf.PROJECT_DIR, "sweeps", k, "results", f"hp{c['hp_idx']:04d}_t*.json")))
        try:
            if not fs:
                raise FileNotFoundError(f"no sweep result json; run dir holds {sorted(os.listdir(c['run_dir']))[:20]}")
            r = json.load(open(fs[-1]))
            keys = {x: len(v) for x, v in r.items() if isinstance(v, list)}
            val = next((r[x] for x in ("val", "val_losses", "val_curve") if isinstance(r.get(x), list)), None)
            tr, lr, gn = train_curve(c["run_dir"], r)
            if not val:
                out[k] = {"verdict": "no val curve", "list_keys": keys, "run_dir_files": sorted(os.listdir(c["run_dir"]))[:30]}
                continue
            out[k] = dict(blowup(val, tr), list_keys=keys, best_step=r.get("best_step"), val=sig(val),
                          val_steps=r.get("val_steps"), val_mse=sig(r.get("val_mse_curve")), train=sig(tr),
                          lr=sig(lr), grad_norm=sig(gn), train_src="train_steps.npz loss, median per validation interval"
                          if tr else sorted(os.listdir(c["run_dir"]))[:30])
        except (OSError, ValueError) as e:
            out[k] = {"error": f"{type(e).__name__}: {e}"}
    print("S4B_CURVES " + json.dumps(out))


def selftest():
    assert parse("s4bft_no_BL_spin_v4_ddx_httx_d4_t7680") == ("no_BL_spin", "v4_ddx_httx", "d100")
    assert parse("s4bft_scr_pid_dc_ssx_zhh_d2_t800") == ("scr_pid", "dc_ssx_zhh", "d10") and parent("scr_pid") == S.A.RUNS["qn"]
    pa = np.array([7, 3, 9, 1])
    z0 = {"pool_row": pa, "t": np.array([1., 2, 3, 4])}
    pb = pa[[2, 0, 3, 1]]
    rr = np.array([0.1, 0.2, 0.3, 0.4])   # ln ratio per row of pa
    p = {"pool_row": pb, "raw_truth": np.ones(4), "raw_pred": np.exp(rr[[2, 0, 3, 1]])}
    q, r = on_rows(z0, p)
    assert np.allclose(r, rr) and np.allclose(q, z0["t"] + rr)
    try:
        on_rows(z0, dict(p, pool_row=pb + 1))
        raise AssertionError("other rows accepted")
    except ValueError:
        pass
    s = cell_stats(np.array([-0.1, 0.1, 0.2, -0.4]), np.array([1., 2, 3, 4]), np.array([1.5, 3.5]))
    assert [x["n"] for x in s["thirds"]] == [1, 2, 1] and np.isclose(s["m"], 0.15)
    t = interval_median(np.arange(1, 11), np.arange(1., 11), [4, 8, 10])
    assert t == [2.5, 6.5, 9.5], t
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "curves", "selftest"])
    ap.add_argument("--site")
    a = ap.parse_args()
    {"build": build, "selftest": selftest}.get(a.cmd, lambda: curves(a.site))()
