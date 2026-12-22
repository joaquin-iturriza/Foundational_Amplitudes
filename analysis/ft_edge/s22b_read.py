"""ft_edge step 22 Part B's outcome (step22_design.txt, Part B; its bands and cuts as revision 4: two standard errors of the log
ratio from the per-seed values, no floor): SP* (scratch at the parent's standardization, at its own DyHPO pick at
34000 steps, seeds 42-47) and LP* (the linear-probe fine-tune at SP*'s HPs, 42-44) and the
control SPc (step 21's SP pick with its lr x 0.393, 42-47), beside step 21's S (42-47), SPatS
(42-47), SP, LP, C (42-44) at 34000. Two reads per arm: the test median |ln| at theta_sel (reread s22b and step 21's
per_run "all") and the val median at k = T = 34000 (the run's trajectory.json, data/step22_traj.json, step21_traj.json).
Labels (Part B): (B-a) SP*/S within the band of 1; (B-b) above b and below 3.57/b (test), 4.00/b (val);
(B-c) at or above it; a test read with b >= sqrt(3.57) is unresolved and the val read decides. LP*/SP*, LP*/S and the control's ratios beside it, and MSE(ln) on both reads (no label from it).
    python3 analysis/ft_edge/s22b_read.py [--claims]   -> data/s22b_read.json
"""
import json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import readout as RO  # noqa: E402

DATA = os.path.join(HERE, "data")
REF = {"test": 3.57, "val": 4.00}   # source: Part B's outcomes (step 21's SP/S on the two reads)
SEEDS = {a: list(range(42, 48)) for a in ("S", "SPatS", "SP*", "SPc")}   # the other arms: 42-44
gm = lambda v: float(np.exp(np.mean(np.log(v))))
se2 = lambda v: float(np.var(np.log(v), ddof=1)) / len(v)
band = lambda x, s: float(np.exp(2 * np.sqrt(se2(x) + se2(s))))
r3 = lambda x: float("%.3g" % x)


def seeds():
    """{arm: {"test": [...], "val": [...]}} per seed"""
    out = {}
    pr = json.load(open(os.path.join(DATA, "step21_read.json")))["ee_ttbar_nlo"]["arms"]["per_run"]
    t21 = json.load(open(os.path.join(DATA, "step21_traj.json")))
    for r in json.load(open(os.path.join(DATA, "step21_runs.json"))):
        k = [k for k in pr if k.split("|")[3] == f"{r['arm']}_t{r['run_dir'].split('_')[-1]}"]
        assert len(k) == 1, (r["run_dir"], k)
        v = out.setdefault(r["arm"], {"test": [], "val": [], "val_mse": [], "test_mse": [], "seed": []})
        v["test"].append(pr[k[0]]["all"]), v["test_mse"].append(pr[k[0]]["mse"])
        add(v, t21[r["run_dir"]], r["seed"])
    meta, runs = RO.load("s22b")
    t22 = json.load(open(os.path.join(DATA, "step22_traj.json")))
    for t, m in sorted(meta.items()):
        arm = {"SPs": "SP*", "LPs": "LP*", "SPc": "SPc"}[re.search(r"\|(SPs|LPs|SPc)_t", t).group(1)]
        assert not m.get("missing"), (t, m)
        v = out.setdefault(arm, {"test": [], "val": [], "val_mse": [], "test_mse": [], "seed": []})
        x = RO.measures(runs[t]["r"])
        v["test"].append(x["med_r"]), v["test_mse"].append(x["mse"])
        add(v, t22[m["run_dir"]], int(t.rsplit("|s", 1)[1]))
    for a, v in out.items():
        assert v.pop("seed") == SEEDS.get(a, [42, 43, 44]), a
    return out


def final_val(tr):
    s = [x for x in tr["steps"] if "val" in x]
    assert s and s[-1]["step"] == 34000, s[-1]["step"] if s else None
    return s[-1]["val"]


def add(v, tr, seed):
    x = final_val(tr)
    v["val"].append(x["med_r"]), v["val_mse"].append(x["mse"]), v["seed"].append(seed)


def label(q, b, ref):
    if b >= ref ** 0.5:
        return "unresolved"
    if 1 / b <= q <= b:
        return "B-a"
    if q < 1 / b:
        return "below S beyond the band (a case Part B does not name)"
    if q >= ref / b:
        return "B-c"
    return "B-b"


def main():
    d = seeds()
    out = {"n_seeds": {a: len(v["test"]) for a, v in d.items()},
           "gm": {a: {m: r3(gm(v[m])) for m in v} for a, v in d.items()}, "ratios": {}}
    for x, s in (("SP*", "S"), ("LP*", "SP*"), ("LP*", "S"), ("SP", "S"), ("LP*", "LP"), ("SP*", "SP"), ("LP", "SPatS"), ("SPatS", "S"),
                 ("SPc", "S"), ("SP*", "SPc"), ("SPc", "SP"), ("LP*", "SPc")):
        out["ratios"][f"{x}/{s}"] = {m: {"ratio": r3(gm(d[x][m]) / gm(d[s][m])), "band": r3(band(d[x][m], d[s][m]))}
                                     for m in ("test", "val", "test_mse", "val_mse")}
    out["outcome"] = {m: label(out["ratios"]["SP*/S"][m]["ratio"], out["ratios"]["SP*/S"][m]["band"], REF[m]) for m in REF}
    json.dump(out, open(os.path.join(DATA, "s22b_read.json"), "w"), indent=1)
    print(json.dumps(out, indent=None if "--claims" in sys.argv else 1))   # --claims: one line, read by tools/verify_claims.py


if __name__ == "__main__":
    main()
