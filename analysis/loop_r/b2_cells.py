"""Plan loop_r step [20] (D904, D906 "all of them"), part A1: per loop_r search cell (OURS), its kept trial rerun at the fixed
batch B2 (choices[1]) against the batch B* the search kept, seeds 42-44 (kit_twoloop_data step 29's F and K arms, read in
analysis/loop_transfer_uudd/data/transfer_read_batch.json), by analysis/kit_twoloop/fixed_batch_read.py's rule (3-seed
[min, max] ranges disjoint: worse or better). Prints SUMMARY and CELL lines; figure figs/b2_cells_<key> (y = x).

    .venv-cpu/bin/python analysis/loop_r/b2_cells.py
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "analysis", "kit_twoloop"))
import fixed_batch_read as f   # noqa: E402 (one-loop values only: no KIT number is read here)
import re  # noqa: E402

# loop_r's searches: every lr_kfac one, and the ltumk_shstd V/B and target searches its matched steps read (2->2 pools)
OURS = re.compile(r"^(lr_kfac_.*|ltumk_shstd_scrvb(16k|k|kl|thr|su|sl)?_(uubar_ddbar_qcdborn_nlo|uubar_ZZ_nlo|gg_ttbar_nlo)_d\d)$")

for key in ("med_abs_ln", "mse_ln"):
    C = {arm: {c: v for c, v in d.items() if OURS.match(c)} for arm, d in f.one_loop(key).items()}
    rows, short = f.compare(C, "F")
    assert not short, short
    print("SUMMARY " + json.dumps({"key": key, **f.summary(rows, "F")}))
    recs = []
    for c, k, a, v in rows:
        print("CELL " + json.dumps({"key": key, "cell": c, "verdict": v, "Bstar": sorted(k), "B2": sorted(a)}))
        mk, ma = float(np.median(k)), float(np.median(a))
        recs.append({"panel": 0, "arm": v, "x": mk, "y": ma, "xerr": [mk - min(k), max(k) - mk],
                     "yerr": [ma - min(a), max(a) - ma]})
    out = os.path.join(HERE, "figs", f"b2_cells_{key}")
    spec = {"kind": "diag", "out": out, "records": recs, "panels": [{"label": None}], "arms": f.style("F"),
            "diag_label": None, "legend": "upper left", "legend_pt": "min", "xscale": "log", "yscale": "log",
            "xlabel": f.YLAB1[key] + ", " + f.AXIS["F"][0], "ylabel": f.YLAB1[key] + ", " + f.AXIS["F"][1]}
    json.dump(spec, open(out + ".spec.json", "w"), indent=0)
    sys.stdout.flush()
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), out + ".spec.json"], check=True)
    print("FIG", out + ".png")
