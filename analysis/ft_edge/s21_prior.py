"""ft_edge step 21 prior (zero cost): the end gap of steps 17-18 split into the standardization and the rest.
  end    the test median at theta_sel (lowest val_loss_no_reg; data/s17_read.json, s18_read.json "test", geometric mean
         over seeds, s the seed max/min): each fine-tune over from scratch at the parent's standardization (FT/SP) and
         SP over the target's own (SP/S), classed by readout.pair_class (max(s, 2.38))
  traj   fixed-step trajectory reads (step17r/18r_traj.json, not theta_sel): val median at steps 885, 5830, 8500,
         the largest val/train median over seeds and those steps, and the fall 5830 -> 8500
  Step 18's file repeats step 17's S, SP, C, LP; its block keeps only the squared-error arms.
    python3 analysis/ft_edge/s21_prior.py   -> data/s21_prior.json
"""
import json, os

import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import readout as R  # noqa: E402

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
    for st, sp, s, f in (("17r", "SP", "S", "s17_read.json"), ("18r", "SPmu", "Smu", "s18_read.json")):
        keep = lambda a: a.endswith("mu") == (st == "18r")
        by = {a: rs for a, rs in arms(st).items() if keep(a)}
        val = {a: {k: g([r[k]["val"]["med_r"] for r in rs]) for k in STEPS} for a, rs in by.items()}
        vt = {a: max(r[k]["val"]["med_r"] / r[k]["train"]["med_r"] for r in rs for k in STEPS) for a, rs in by.items()}
        te = {a: v["all"] for a, v in json.load(open(os.path.join(HERE, "data", f)))["test"].items() if keep(a)}
        pair = lambda a, b: {"ratio": r3(te[a]["g"] / te[b]["g"]), "s": r3(max(te[a]["s"], te[b]["s"])),
                             "class": R.pair_class(te[a]["g"] / te[b]["g"], max(te[a]["s"], te[b]["s"]))}
        out[st] = {"end": {"test": {a: r3(v["g"]) for a, v in te.items()}, "sp_over_s": pair(sp, s),
                           "ft_over_sp": {a: pair(a, sp) for a in te if a not in (s, sp)},
                           "ft_over_s": {a: pair(a, s) for a in te if a not in (s, sp)}},
                   "traj": {"val": {a: {k: r3(v) for k, v in d.items()} for a, d in val.items()},
                            "val_over_train_max": {a: r3(v) for a, v in vt.items()},
                            "tail_fall": {a: r3(d[5830] / d[8500]) for a, d in val.items()}}}
    json.dump(out, open(os.path.join(HERE, "data", "s21_prior.json"), "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
