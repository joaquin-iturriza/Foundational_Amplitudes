"""Per probe of a zero_shot_parent.py --save-dir folder: median |q - t| (natural log of |M|^2: median |log(pred/true)|),
the measure of existing_cross.py; printed as one JSON line after RESULT_JSON (CPU job on the site holding the folder).
    python analysis/catalog_case/dan_both_read.py $SCRATCH/zz_catcase_dan_both_v4test
"""
import glob, json, os, sys

import numpy as np

out = {}
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.npz"))):
    with np.load(f) as z:
        out[os.path.basename(f)[:-4]] = {"med_abs_log": float(np.median(np.abs(z["q"].astype(float) - z["t"].astype(float)))),
                                         "n": int(len(z["t"]))}
print("RESULT_JSON " + json.dumps(out))
