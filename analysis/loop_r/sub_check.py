"""Launch-path check of data.target_loop_subtract (plan loop_r step 16), run on the site after a CPU smoke and its
eval_delta: the evaluation gives back V/B (raw_truth = the pool's V/B), the preds carry the offset, and eval_delta's
offset (frozen stats, train stood in by val) equals the training run's own, and the run's offset equals U recomputed by
this checkout's loop_factor from the pool rows with the run's own flags (single logs included, plan loop_r step 16).
    python analysis/loop_r/sub_check.py <probe> <run_dir> <eval_dir>
"""
import glob, os, sys
import numpy as np

probe, run_dir, eval_dir = sys.argv[1:4]
# eval_delta writes into <out-dir>/<exp>__<run>/
ev = os.path.join(eval_dir, "preds_test.npz")
ev = ev if os.path.exists(ev) else glob.glob(os.path.join(eval_dir, "*", "preds_test.npz"))[0]
z_run, z_ev = np.load(os.path.join(run_dir, "preds_test.npz")), np.load(ev)
for tag, z in (("run", z_run), ("eval_delta", z_ev)):
    assert "offset" in z.files, f"{tag}: preds_test.npz has no offset"
    tr, row = z["raw_truth"].ravel().astype(np.float64), z["pool_row"]
    for p in sorted(glob.glob(os.path.join(os.environ["DATA_DIR"], "**", probe + "_*test*amplitudes.npy"), recursive=True)):
        a, bp = np.load(p, mmap_mode="r"), p[:-4] + ".born.npy"
        if a.shape[0] > row.max() and os.path.exists(bp):
            vb = np.asarray(a[row, -1], np.float64) / np.load(bp)[row].astype(np.float64)
            rel = np.abs(tr / vb - 1)
            ok = float((rel < 1e-5).mean())
            print(f"SUBCHECK {tag} {p}: raw_truth = V/B to 1e-5 on {ok:.4f} of {len(rel)} rows, median rel {np.median(rel):.2e}; "
                  f"offset median {np.median(z['offset']):.4g}, T_true = V/B - offset < 0 on {float((vb - z['offset'] < 0).mean()):.3f}")
            assert ok > 0.95, f"{tag}: raw_truth is not V/B"
            import yaml
            cf = os.path.join(run_dir, "config.yaml")
            cf = cf if os.path.exists(cf) else sorted(glob.glob(os.path.join(run_dir, "**", "config.yaml"), recursive=True), key=len)[0]
            c = yaml.safe_load(open(cf))["data"]
            if tag == "run" and c.get("target_loop_subtract") == "U":   # a line arm's offset is c + sum a_k U_k, fitted
                sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
                from loop_factor import loop_factor
                n = (a.shape[1] - 1) // 5
                parts = {}
                loop_factor(np.asarray(a[row, :4 * n], np.float64), np.asarray(a[row, 4 * n:5 * n]),
                            soft_x0=c.get("target_loop_factor_soft_x0"), forward=bool(c.get("target_loop_factor_forward")),
                            single_logs=bool(c.get("target_loop_factor_single_logs")), parts=parts)
                U = sum(np.broadcast_to(np.asarray(v, np.float64), row.shape) for v in parts.values())
                du = np.max(np.abs(U - z["offset"].ravel()))
                print(f"SUBCHECK offset = U recomputed ({sorted(parts)}): max |diff| {du:.3g}")
                assert du < 1e-6 * max(1.0, np.max(np.abs(U))), "the run's offset is not loop_factor's U with its flags"
            break
    else:
        raise SystemExit(f"{tag}: no test pool of {probe} with a Born sidecar under DATA_DIR")
same = np.array_equal(z_run["pool_row"], z_ev["pool_row"])
d = np.max(np.abs(z_run["offset"] - z_ev["offset"])) if same else None
print(f"SUBCHECK offset run vs eval_delta: same rows {same}, max |diff| {d}")
assert same and d < 1e-9 * max(1.0, np.max(np.abs(z_run["offset"]))), "eval_delta's offset differs from the run's"
print("SUBCHECK_OK")
