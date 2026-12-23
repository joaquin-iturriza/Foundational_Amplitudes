"""ft_edge: the ratios of fine-tuned over scratch with and without seed 42, the parent's own seed (seed_start.py).
Per set of data/cells.json with scratch and fine-tuned runs at three or more seeds: geometric means of the val median |ln r| at the last step (the trajectory files) and of the test
median at the selected checkpoint (the rereads), all the seeds each arm has, against scratch alone without 42 (the run that shares the parent's first
weights) and both arms without it; band exp(2 se), s24_read.ratio's.
    python3 analysis/ft_edge/seed42_out.py        data/seed42_out.json, and the ratios whose side of the band changes
"""
import glob, json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import readout as RO  # noqa: E402
from s24_read import DATA, r3, ratio  # noqa: E402

SCRATCH = re.compile(r"^(S|SP|SPatS|SPs|SPc|SPh|SPm|Sf|sd)")   # C is the fine-tune of FatS's settings, unchanged (submit_step2.py)
side = lambda q, b: 1 if q > b else -1 if q < 1 / b else 0


def last_val():
    out = {}
    for f in glob.glob(os.path.join(DATA, "step*_traj.json")) + glob.glob(os.path.join(DATA, "step2[47]_reads.json")):
        for rd, x in json.load(open(f)).items():
            x = x.get("TRJ") or x.get("traj") or x
            v = [(s["step"], s["val"]["med_r"]) for s in x.get("steps", []) if s.get("val", {}).get("med_r")]
            if v:
                out[rd] = max(v)[1]
    return out


def main():
    val, arms = last_val(), {}
    cells = json.load(open(os.path.join(DATA, "cells.json")))
    test = {}
    for s in {c["set"] for c in cells}:
        if glob.glob(os.path.join(DATA, f"reread_{s}_*.npz")):
            test.update({(s, t): RO.measures(r["r"].astype(float))["med_r"] for t, r in RO.load(s)[1].items()})
    for c in cells:
        a, t = re.sub(r"_t\d+$", "", c["arm"]), f"{c['set']}|{c['target']}|{c['D']:.0f}|{c['arm']}|s{c['seed']}"
        for m, v in (("val at the last step", val.get(c["run_dir"])), ("test at the selected checkpoint", test.get((c["set"], t)))):
            if v and np.isfinite(v):
                arms.setdefault((c["set"], c["target"], m), {}).setdefault(a, {})[c["seed"]] = v
    # steps 23 to 27 pair with step 21's runs, which their sets do not list again
    for (s, t, m), v in list(arms.items()):
        if s in ("s22b", "s23", "s24", "s26", "s27"):
            for a, x in arms.get(("s21", t, m), {}).items():
                v[a] = {**x, **v.get(a, {})}
    out, n = {}, 0
    for (s, t, m), v in sorted(arms.items()):
        for f in (a for a in v if not SCRATCH.match(a)):
            for c in (a for a in v if SCRATCH.match(a)):
                no = {a: [y for k, y in v[a].items() if k != 42] for a in (f, c)}
                if 42 not in v[c] or min(map(len, no.values())) < 2:
                    continue
                q, o, w = (ratio(x, y) for x, y in ((list(v[f].values()), list(v[c].values())), (list(v[f].values()), no[c]), (no[f], no[c])))
                out[f"{s}|{t}|{m}|{f}/{c}"] = {"all": [r3(q[0]), r3(q[1])], "scratch_without_42": [r3(o[0]), r3(o[1])], "both_without_42": [r3(w[0]), r3(w[1])], "seeds": [sorted(v[f]), sorted(v[c])],
                                               "side": [side(*q), side(*o), side(*w)], "scratch_42_over_others": r3(v[c][42] / float(np.exp(np.mean(np.log(no[c])))))}
    json.dump(out, open(os.path.join(DATA, "seed42_out.json"), "w"), indent=1)
    z = [np.log(x["scratch_42_over_others"]) for x in {(k.rsplit("|", 1)[0], k.rsplit("/", 1)[1]): x for k, x in out.items()}.values()]   # each scratch arm once
    print(f"{len(out)} ratios; scratch at 42 over its other seeds: {np.exp(np.mean(z)):.3g}, geometric mean of {len(z)} arms")
    for i, w in ((1, "scratch_without_42"), (2, "both_without_42")):
        ch = {k: x for k, x in out.items() if x["side"][0] != x["side"][i]}
        print(f"{w}: {len(ch)} change side of the band, {sum(x['side'][0] * x['side'][i] < 0 for x in ch.values())} from one side to the other")
        for k, x in ch.items():
            print("  ", k, x["all"], x[w])


if __name__ == "__main__":
    main()
