"""Pack the test-split Delta = (A_theta - A)/A of every tools/eval_delta.py output on this site into one npz,
keyed <sweep>__<trial>, and print it base64 after a __B64__ line (site run brings it home; delta_plots.py reads
analysis/transfer/delta_data/<site>.npz). Login node, CPU only.
    python analysis/transfer/collect_delta.py [$SCRATCH/zz_delta] [glob of the output dirs, default *]
"""
import base64, glob, io, json, os, sys

import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ["SCRATCH"], "zz_delta")
out, meta = {}, {}
def stale(d):
    """An output written before the EMA fix (no "ema_applied" in eval_delta.json) of a run trained with EMA: it scored
    the checkpoint's live weights, not the ones the run validated (docs/results.tex sec:ema-ckpt), so it is skipped."""
    try:
        ev = json.load(open(os.path.join(d, "eval_delta.json")))
    except (OSError, ValueError):
        return False
    if "ema_applied" in ev:
        return False
    try:
        cfg = open(os.path.join(ev["run_dir"], "config.yaml")).read()
    except (OSError, KeyError):
        return True
    return any(line.strip() == "ema: true" for line in cfg.splitlines() if not line.startswith(" "))


for f in sorted(glob.glob(os.path.join(root, sys.argv[2] if len(sys.argv) > 2 else "*", "preds_test.npz"))):
    if stale(os.path.dirname(f)):
        print(f"{os.path.basename(os.path.dirname(f))} skipped: live weights of an EMA run (before the fix)", file=sys.stderr)
        continue
    with np.load(f) as z:
        t, p = z["raw_truth"].reshape(-1).astype(np.float64), z["raw_pred"].reshape(-1).astype(np.float64)
    out[os.path.basename(os.path.dirname(f))] = ((p - t) / t).astype(np.float32)
    print(f"{os.path.basename(os.path.dirname(f))} {len(t)} median|Delta|={np.median(np.abs(out[os.path.basename(os.path.dirname(f))])):.3g}", file=sys.stderr)
    # the rebuilt validation loss in MSE(log|M|^2), checked in delta_plots.py against the recorded value
    d = os.path.dirname(f)
    try:
        ev, st = json.load(open(os.path.join(d, "eval_delta.json"))), json.load(open(os.path.join(d, "data_stats.json")))
        meta[os.path.basename(d)] = ev["val_loss_rebuilt"] * float(st["prepd_std"][0]) ** 2
        if "_rerun" in os.path.basename(d):   # a retrained trial: its own training record, the reference of its precision check
            meta[os.path.basename(d) + "@rec"] = json.load(open(os.path.join(ev["run_dir"], "result.json")))["val_loss"] * float(st["prepd_std"][0]) ** 2
    except (OSError, KeyError, ValueError):
        pass
out["_meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
buf = io.BytesIO()
np.savez_compressed(buf, **out)
print("__B64__")
print(base64.b64encode(buf.getvalue()).decode())
