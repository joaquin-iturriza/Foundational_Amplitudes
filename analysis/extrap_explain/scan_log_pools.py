"""Which pools of a parent's training list carry |M|^2 <= 0 or a non-finite value in a role's first N events while the
parent's frozen per-dataset transform for them is `log` (the build then refuses them: experiment.py's non-finite check).
    python analysis/extrap_explain/scan_log_pools.py <parent run dir> [--role val] [--n 200]
Reads data_stats.json (amp_trafos_pp) and the parent's config.yaml (data.processes_file) for the dataset order."""
import argparse, json, os, sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from analysis.common.readers import find_pool

ap = argparse.ArgumentParser()
ap.add_argument("parent"); ap.add_argument("--role", default="val"); ap.add_argument("--n", type=int, default=200)
a = ap.parse_args()
st = json.load(open(os.path.join(a.parent, "data_stats.json")))
print("stats keys:", sorted(st))
names = st.get("datasets") or st.get("dataset_names") or st.get("names")
tr = st.get("amp_trafos_pp")
assert names and tr and len(names) == len(tr), (bool(names), bool(tr))
bad = 0
for name, t in zip(names, tr):
    p = find_pool(name, role=a.role)
    if p is None:
        print("NOPOOL", name); continue
    x = np.load(p, mmap_mode="r")[:, -1]
    for lab, y in (("first", np.asarray(x[:a.n], dtype=np.float64)), ("all", np.asarray(x, dtype=np.float64))):
        nf, npos = int((~np.isfinite(y)).sum()), int((y <= 0).sum())
        if nf or (str(t[0]) == "log" and npos):
            bad += lab == "first"
            print(f"BAD {name} {lab}{y.size}: {nf} non-finite, {npos} <= 0 under {t[0]}  {p}")
print(f"{bad} pools bad in the first {a.n} {a.role} events, of {len(names)}")
