"""ft_edge step 22, step [19] (words-check 2026-12-23): the single-event errors at the last step k = T = 34000 on the 5000 validation
events, for step 21's runs, from the outputs job_outputs.sh kept on CC (runs/ftedge_s22_outputs/*.npz, FA-ccin2p3-952646ac):
which events carry the squared error where the median and the MSE disagree. Descriptive, after the data.
    on CC:   python3 analysis/ft_edge/laststep.py dump       prints one base64 line (r and ln(V/B) per run)
    locally: site run ccin2p3 FA --item ft_edge -- '...dump' | python3 analysis/ft_edge/laststep.py save   -> data/s21_laststep.npz
             python3 analysis/ft_edge/laststep.py [--claims]  -> figs/ft_edge_s22b_{last,lastkin}.{png,pdf}, data/s22b_last.json
"""
import base64, glob, io, json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
NPZ = os.path.join(HERE, "data", "s21_laststep.npz")
T, TAG = 34000, "LASTSTEP "


def dump():
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "runs/ftedge_s22_outputs/ftedge_s21_*.json.npz"))):
        z, std = np.load(f), json.load(open(f[:-4]))["prepd_std"]
        n = "trial_" + f.rsplit("_trial_", 1)[1].split(".")[0]
        out[n + "/r"] = ((z[f"z_{T}"].astype(float) - z["y"]) * std).ravel().astype(np.float32)
        out[n + "/y"] = (z["y"].astype(float) * std).ravel().astype(np.float32)   # ln(V/B) up to the run's mean
    b = io.BytesIO()
    np.savez_compressed(b, **out)
    print(TAG + base64.b64encode(b.getvalue()).decode())


def save():
    line = next(x for x in sys.stdin if x.startswith(TAG))
    open(NPZ, "wb").write(base64.b64decode(line[len(TAG):]))


if __name__ == "__main__":
    {"dump": dump, "save": save}[sys.argv[1]]()
