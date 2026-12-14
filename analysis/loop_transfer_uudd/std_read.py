"""The target standardization a run trained with: prepd_mean, prepd_std (pooled or per process) and the per-process
transforms from each run dir's data_stats.json (the parent's, a scratch run's own, a fine-tune's).
    python analysis/loop_transfer_uudd/std_read.py <run_dir> [<run_dir> ...]   # one STD line per run"""
import json
import os
import sys

for d in sys.argv[1:]:
    s = json.load(open(os.path.join(d, "data_stats.json")))
    print("STD", d, json.dumps({k: s.get(k) for k in ("prepd_mean", "prepd_std", "preprocess_per_dataset", "amp_trafos", "shared_standardization")}))
