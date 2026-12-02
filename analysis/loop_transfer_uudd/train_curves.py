"""Training curves of the loop-transfer study (plan entry loop_transfer_uudd), for Joaquin's 2026-12-02 ask: "can you
send me the training curves of the loop results? And tell me if they were trained in the setup we agreed on".

    python analysis/loop_transfer_uudd/train_curves.py collect   # CC CPU job (call again to read): data/train_curves.json
    python analysis/loop_transfer_uudd/train_curves.py           # figs/ltr_trainpre, figs/ltr_train_<target>; prints
                                                                 # per-run curve checks and the config differences

Runs: the 5 pretrainings and, per target, arm and D_train, the search's best trial among its first 8 (seed 42,
transfer_read.best). Each run's validation curve from runs/<run>/plots_0/per_process_metrics.json (per-process
val_loss_no_reg at every validation) and its config.yaml.
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from transfer_read import PROBES, LAB, KS, FAM, ARMS, NAME, best   # noqa: E402

OUT = os.path.join(HERE, "data", "train_curves.json")
PRE = {"T s42": "ltu_pre_slim_T/trial_0000", "T s43": "ltu_pre_slim_T/trial_0001", "TL1": "ltu_pre_slim_TL1/trial_0000",
       "TL2": "ltu_pre_slim_TL2/trial_0000", "TL3": "ltu_pre_slim_TL3/trial_0000"}

REMOTE = r'''
import json, os, sys
out = {}
for d in sys.argv[1:]:
    f = f"runs/{d}/plots_0/per_process_metrics.json"
    if not os.path.exists(f):
        out[d] = None
        continue
    m = json.load(open(f))
    rec = {"keys": sorted(m)}
    for k, v in m.items():
        if isinstance(v, list) and v and isinstance(v[0], (int, float)):
            rec[k] = v
        elif isinstance(v, dict):
            rec[k] = {p: x for p, x in v.items() if isinstance(x, list)}
    c = f"runs/{d}/config.yaml"
    rec["config"] = open(c).read() if os.path.exists(c) else None
    out[d] = rec
print("LTCURVES " + json.dumps(out, default=float))
'''


def runs():
    r = dict(PRE)
    for p in PROBES:
        for a in ARMS:
            for k in KS:
                s = f"{FAM}{a}_{p}_d{k}"
                b = best(s)
                if b:
                    r[f"{p}/{a}/d{k}"] = f"{s}/{b[0]}"
    return r


def collect():
    from analysis.common.readers import site_python
    want = runs()
    got = site_python(REMOTE, sorted(set(want.values())), "LTCURVES", timeout=1800)
    json.dump({"runs": want, "data": got}, open(OUT, "w"))
    print(f"{sum(v is not None for v in got.values())} of {len(got)} runs with curves")


if __name__ == "__main__":
    if sys.argv[1:] == ["collect"]:
        collect(); sys.exit()
    D = json.load(open(OUT))
    for key, run in D["runs"].items():
        r = D["data"].get(run)
        print(key, run, None if r is None else r["keys"])
