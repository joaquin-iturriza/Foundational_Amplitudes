"""ft_edge step 16 design, zero-cost prior (design-reviewer FIX (v), 2026-12-21): from data/step15r_traj.json, per arm
(S, SP, FatS) and checkpoint, the geometric mean over seeds of the val median of the network's output, of a ridge head
refit on its frozen features, their ratio (output-to-feature gap), the update between checkpoints (step_rel: per group
||theta_k - theta_prev|| / ||theta_prev||, so already relative to the group's own norm; quadrature sum over groups) and
the Muon momentum norm. Prints the decomposition of FatS's lead over SP at step 885: lead = feature lead x gap ratio.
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
    k = 885
    dec = {"lead_SP_over_FatS": res["SP"][k]["val"] / res["FatS"][k]["val"],
           "feature_lead": res["SP"][k]["refit"] / res["FatS"][k]["refit"],
           "gap_ratio": res["SP"][k]["gap"] / res["FatS"][k]["gap"],
           "FatS_over_S_val": res["FatS"][k]["val"] / res["S"][k]["val"]}
    assert abs(dec["lead_SP_over_FatS"] / (dec["feature_lead"] * dec["gap_ratio"]) - 1) < 1e-9
    for a, r in res.items():
        for s, v in r.items():
            print(f"{a:5s} k={s:5d} n={v['n']} val {v['val']:.3g} refit {v['refit']:.3g} gap {v['gap']:.3g} "
                  f"step_rel {v['step_rel']:.3g} momentum {v['momentum'] if v['momentum'] is None else round(v['momentum'], 3)}")
    print("k=885 decomposition", {q: round(v, 3) for q, v in dec.items()})
    json.dump({"arms": res, "decomposition_885": dec}, open(os.path.join(HERE, "data", "s16_prior.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
