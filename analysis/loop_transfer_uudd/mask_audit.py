"""Which u u~ -> d d~ g runs and test reads had their propagator masks (plan loop_transfer_uudd 2026-12-07: CC lacked
data/diagrams/uubar_ddbarg_qcdborn_nlo.diagrams.json, so a run or eval there logged 'built propagator masks for 0/1').

    python analysis/loop_transfer_uudd/mask_audit.py <tag> ...     # on a site (a CPU job): one MASK_AUDIT line per tag

A tag is <sweep>__<trial>[_reruns<s>] as uuddg_read.tag gives it. Per tag: the training log (runs/<sweep>/<trial>/
out_0.log, else the run dir's newest *.log) and the eval-only read ($SCRATCH/zz_delta/<tag>, its preds_test.npz time
and any log there), each with its 'built propagator masks' line ('absent' when the file is not on this site).
"""
import glob
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import siteconf  # noqa: E402

PAT = re.compile(r"built propagator masks for (\d+/\d+)")


def masks(paths):
    for p in paths:
        try:
            m = PAT.findall(open(p, errors="replace").read())
        except OSError:
            continue
        if m:
            return {"file": p, "masks": m}
    return None


def one(tag):
    sw, tr = tag.split("__")
    rd = os.path.join(siteconf.PROJECT_DIR, "runs", sw, tr)
    logs = [os.path.join(rd, "out_0.log")] + sorted(glob.glob(os.path.join(rd, "*.log")), key=os.path.getmtime)[::-1]
    ev = os.path.join(os.environ.get("SCRATCH", ""), "zz_delta", tag)
    pt = os.path.join(ev, "preds_test.npz")
    return {"tag": tag, "run_dir": os.path.isdir(rd), "train": masks(logs),
            "eval_dir": os.path.isdir(ev),
            "eval_preds": time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(pt))) if os.path.exists(pt) else None,
            "eval": masks(sorted(glob.glob(os.path.join(ev, "**", "*.log"), recursive=True)))}


if __name__ == "__main__":
    for t in sys.argv[1:]:
        print("MASK_AUDIT " + json.dumps(one(t)), flush=True)
