"""ft_edge step 16 design, zero-cost prior (design-reviewer FIX (v), 2026-12-21): from data/step15r_traj.json, per arm
(S, SP, FatS) and checkpoint, the geometric mean over seeds of the val median of the network's output, of a ridge head
refit on its frozen features, their ratio (output-to-feature gap), the update between checkpoints (step_rel: per group
||theta_k - theta_prev|| / ||theta_prev||, so already relative to the group's own norm; quadrature sum over groups) and
the Muon momentum norm. Prints FatS's ratio to SP and to S at every read as refit ratio x gap ratio.
    python3 analysis/ft_edge/s16_prior.py   -> data/s16_prior.json
"""
import json, os

import numpy as np

from s15_traj import ARMS, HERE

STEPS = (92, 885, 1882, 5830, 8500)
g = lambda x: float(np.exp(np.mean(np.log(x))))


def rows(d, arm):
    pre, idx = ARMS[arm][:2]
    runs = [next(v for k, v in d.items() if k.endswith(pre + i)) for i in idx]
    out = {}
    for k in STEPS:
        ss = [s for r in runs for s in r["steps"] if s["step"] == k]
        f = {"val": [s["val"]["med_r"] for s in ss], "refit": [s["refit_val"]["med_r"] for s in ss],
             "step_rel": [float(np.sqrt(sum(v ** 2 for v in s["step_rel"].values() if v))) for s in ss],
             "momentum": [s["optimizer_norm"]["momentum_buffer"] for s in ss if "momentum_buffer" in s.get("optimizer_norm", {})]}
        out[k] = {q: (g(v) if v else None) for q, v in f.items()} | {"n": len(ss)}
        out[k]["gap"] = out[k]["val"] / out[k]["refit"]
    return out


def main():
    d = json.load(open(os.path.join(HERE, "data", "step15r_traj.json")))
    res = {a: rows(d, a) for a in ("S", "SP", "FatS")}
    # FatS/B in val median = (FatS/B in refit) x (FatS/B in gap), at every read, against SP and S
    dec = {f"{k}_{B}": {q: res["FatS"][k][q] / res[B][k][q] for q in ("val", "refit", "gap")}
           for k in STEPS for B in ("SP", "S")}
    for v in dec.values():
        assert abs(v["val"] / (v["refit"] * v["gap"]) - 1) < 1e-9
    for a, r in res.items():
        for s, v in r.items():
            print(f"{a:5s} k={s:5d} n={v['n']} val {v['val']:.3g} refit {v['refit']:.3g} gap {v['gap']:.3g} "
                  f"step_rel {v['step_rel']:.3g} momentum {v['momentum'] if v['momentum'] is None else round(v['momentum'], 3)}")
    for kk, v in dec.items():
        print(f"FatS/{kk.split('_')[1]} k={kk.split('_')[0]}: val {v['val']:.3g} = refit {v['refit']:.3g} x gap {v['gap']:.3g}")
    json.dump({"arms": res, "decomposition": dec}, open(os.path.join(HERE, "data", "s16_prior.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
