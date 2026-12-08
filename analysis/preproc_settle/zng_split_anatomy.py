"""preproc_settle (Joaquin 2026-12-08 on the Z+1g slim lr scan: "I'm not really sure what the Z+1g runs are supposed to
show, can't we understand what's going on without running new trainings?"): where and how the Z+1g L-GATr slim search
trials at nearly equal lr part into a ~1e-9 and a ~1e-7 validation mu-MSE, from existing runs only.

    python analysis/preproc_settle/zng_split_anatomy.py steps   # Jean Zay login read: train_steps.npz per 1000 steps
    python analysis/preproc_settle/zng_split_anatomy.py events  # local: per-event mu, sigma of the best checkpoints
                                                                 # (tools/eval_delta.py out dirs fetched to data/zng_split_preds)
    python analysis/preproc_settle/zng_split_anatomy.py fig

steps: per run, per 1000-step block of train_steps.npz (every step's training HETEROSC loss, pre-clip grad norm, lr):
median and max loss, median and max grad norm, lr; plus the validation NLL of each validation from the run log
(site logs, "Val loss: ... | step N") and its val / train mu-MSE curves (data/kit_curves_zng123_search.json).
Writes data/zng_split_anatomy.json."""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
OUT = os.path.join(HERE, "data", "zng_split_anatomy.json")
# (rid, run dir, group) of the in-band V100 pairs: 9.03e-3 high against 9.14e-3 / 9.37e-3 low, 7.25e-3 high against
# 7.42e-3 / 7.43e-3 low (zng_lr_scatter.json)
RUNS = [("FA-jeanzay-600e42c4", "trial_2268", "high"), ("FA-jeanzay-bbff8628", "trial_2403", "low"),
        ("FA-jeanzay-0b4f5e66", "trial_2300", "low"), ("FA-jeanzay-6ffd4f3b", "trial_2256", "high"),
        ("FA-jeanzay-c0deb46a", "trial_2319", "low"), ("FA-jeanzay-358a7f55", "trial_2192", "low")]

SITE_STEPS = r'''
import json, numpy as np, sys
out = {}
for t in sys.argv[1:]:
    z = np.load("runs/zng1_slim_lr_search/%s/train_steps.npz" % t)
    s, g, l, lr = z["step"], z["grad_norm"], z["loss"], z["lr"]
    nb = len(s) // 1000
    blk = lambda a, f: [float(f(a[i * 1000:(i + 1) * 1000])) for i in range(nb)]
    out[t] = {"step": [int(s[(i + 1) * 1000 - 1]) for i in range(nb)], "loss_med": blk(l, np.nanmedian),
              "loss_max": blk(l, np.nanmax), "gn_med": blk(g, np.nanmedian), "gn_max": blk(g, np.nanmax),
              "lr": blk(lr, np.mean), "n_nonfinite": int((~np.isfinite(l)).sum())}
print("STEPS " + json.dumps(out))
'''


def steps():
    from analysis.common.readers import site_python
    d = site_python(SITE_STEPS, [t for _, t, _ in RUNS], "STEPS", site="jeanzay")
    curves = json.load(open(os.path.join(HERE, "data", "kit_curves_zng123_search.json")))["zng1_slim_lr_search"]
    by_dir = {t["run_dir"].rsplit("/", 1)[1]: t for t in curves["trials"]}
    res = {}
    for rid, t, grp in RUNS:
        log = subprocess.run(["site", "logs", rid, "-n", "100000"], capture_output=True, text=True).stdout
        nll = [(int(m.group(2)), float(m.group(1))) for m in re.finditer(r"Val loss: (\S+) \| step (\d+)", log)]
        c = by_dir[t]
        res[rid] = dict(d[t], trial=t, group=grp, lr_peak=c["hp"]["training.lr"], val_loss=c["val_loss"],
                        val_nll=nll, val_mse=c["val"], train_mse=c["train"], curve_steps=c["steps"])
    json.dump(res, open(OUT, "w"))
    for rid, r in res.items():
        print(rid, r["group"], r["lr_peak"], "nonfinite", r["n_nonfinite"], "val_nll last", r["val_nll"][-1])


if __name__ == "__main__":
    {"steps": steps}[sys.argv[1]]()
