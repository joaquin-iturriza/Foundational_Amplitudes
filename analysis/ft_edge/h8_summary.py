"""ft_edge: the claims of the H8 read (data/h8_read.json, h8_read.py), per arm the median over its seeds.
    python3 analysis/ft_edge/h8_summary.py      -> JSON: steps.<arm>.<k>.<measure>, grad.<arm>.<k>.<group>.<key>,
                                                   update.<arm>.<k>.<group>.<key>
"""
import json, os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARM = {"0": "LP", "1": "LPH0", "2": "LPH01", "3": "C", "4": "S", "5": "SP"}   # step 17's trial 113<a><seed>
ARM18 = {"1": "LPmu", "2": "Cmu", "3": "Smu", "4": "SPmu"}                    # step 18's trial 115<a><seed>
r3 = lambda x: float("%.3g" % x)


def main():
    runs = json.load(open(os.path.join(HERE, "data", "h8_read.json")))["runs"]
    f18 = os.path.join(HERE, "data", "h8_read_s18.json")
    runs += json.load(open(f18))["runs"] if os.path.exists(f18) else []
    by = {}
    for r in runs:
        assert "error" not in r, r
        assert "ftedge_s17_" in r["run_dir"] or "ftedge_s18_" in r["run_dir"], f"{r['run_dir']}: arms by step 17/18's trial numbering"
        by.setdefault((ARM if "ftedge_s17_" in r["run_dir"] else ARM18)[r["run_dir"][-2]], []).append(r)
    out = {"steps": {}, "grad": {}, "update": {}}
    for a, rs in by.items():
        med = lambda xs: r3(np.median(xs))
        for k in sorted({s["step"] for s in rs[0]["steps"]}):
            rows = [next(s for s in r["steps"] if s["step"] == k) for r in rs]
            out["steps"].setdefault(a, {})[str(k)] = {m: med([x[m] for x in rows]) for m in rows[0] if m != "step"}
        for kb in rs[0]["grad"]:
            out["grad"].setdefault(a, {})[kb] = {g: {key: med([r["grad"][kb][g][key] for r in rs]) for key in rs[0]["grad"][kb][g]}
                                                 for g in rs[0]["grad"][kb]}
            u = rs[0]["update"][kb]
            out["update"].setdefault(a, {})[kb] = {"to_step": u["to_step"]} | {
                g: {key: med([r["update"][kb][g][key] for r in rs]) for key in u[g] if key != "line"}
                for g in u if g != "to_step"}
    out["ratio_sigma_mu"] = {a: {kb: {g: r3(v["norm_sigma"] / v["norm_mu"]) for g, v in d.items() if v["norm_mu"] > 0}
                                 for kb, d in out["grad"][a].items()} for a in out["grad"]}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
