"""ft_edge step 21 prior (zero cost): the end gap of steps 17-18 split into the standardization and the rest.
Per arm of step17r/step18r (geometric mean over seeds): val median at steps 885, 5830, 8500, val/train median at
those steps (overfitting read), the fall over the last 2670 steps (5830 -> 8500), and at 8500 each fine-tune against
from scratch at the parent's standardization (FT/SP) and that against the target's own (SP/S).
    python3 analysis/ft_edge/s21_prior.py   -> data/s21_prior.json
"""
import json, os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = (885, 5830, 8500)
g = lambda v: float(np.exp(np.mean(np.log(v))))
r3 = lambda x: float("%.3g" % x)


def arms(st):
    t = json.load(open(os.path.join(HERE, "data", f"step{st}_traj.json")))
    by = {}
    for r in json.load(open(os.path.join(HERE, "data", f"step{st}_runs.json"))):
        if r.get("rid") and r["run_dir"] in t:
            by.setdefault(r["arm"], []).append({s["step"]: s for s in t[r["run_dir"]]["steps"]})
    assert all(len(v) == 3 for v in by.values()), {a: len(v) for a, v in by.items()}
    return by


def main():
    out = {}
    for st, sp, s in (("17r", "SP", "S"), ("18r", "SPmu", "Smu")):
        by = arms(st)
        val = {a: {k: g([r[k]["val"]["med_r"] for r in rs]) for k in STEPS} for a, rs in by.items()}
        vt = {a: max(r[k]["val"]["med_r"] / r[k]["train"]["med_r"] for r in rs for k in STEPS) for a, rs in by.items()}
        out[st] = {"val": {a: {k: r3(v) for k, v in d.items()} for a, d in val.items()},
                   "val_over_train_max": {a: r3(v) for a, v in vt.items()},
                   "tail_fall": {a: r3(d[5830] / d[8500]) for a, d in val.items()},
                   "ft_over_sp": {a: r3(val[a][8500] / val[sp][8500]) for a in val if a not in (s, sp, "S", "SP") and a.endswith("mu") == (st == "18r")},
                   "sp_over_s": r3(val[sp][8500] / val[s][8500])}
    json.dump(out, open(os.path.join(HERE, "data", "s21_prior.json"), "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
