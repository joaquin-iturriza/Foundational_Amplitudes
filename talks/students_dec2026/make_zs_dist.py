# Zero-shot truth against predicted log|M|^2 for three held-out processes, quantum-number pretraining only
# (data: analysis/catalog_case/data/catcase_dist.json, the same records as the catcase_lm2_* figures)
import json, sys, os
R = "/home/joaquin/work/FA"
sys.path.insert(0, R); sys.path.insert(0, R + "/analysis/catalog_case")
from catcase_dist import tex
from interp_read import ARMS
from tools.plot import draw
d = json.load(open(R + "/analysis/catalog_case/data/catcase_dist.json"))
arm = dict(ARMS["v4_qn"]); arm["label"] = "zero-shot"
for k in ("newcomb", "legs", "dan_new"):
    r = d[k]
    draw({"kind": "truepred", "out": f"{R}/talks/students_dec2026/figs/zs_lm2_{k}",
          "records": [x for x in r["lm2"] if x["arm"] == "v4_qn"],
          "arms": {"v4_qn": arm}, "xlabel": r"$\log_{10}|\mathcal{M}|^2$", "process": tex(r["pdg"])})
