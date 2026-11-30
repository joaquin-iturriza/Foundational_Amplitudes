"""The centre of log F (asym_logF0) that every emission-target (A4, A6) fine-tune of this test trained with, against its
own data's, read from checkpoints: a fine-tune run before the re-centring fix (35959f46d) kept its parent's centre in its
checkpoint, and its from-scratch control at the same data stores that data's own (experiment.init_model's fill), so
shift = F0_finetune - F0_control is how far its singular terms were lifted, against the coefficients' cap
_ASYM_BOUND x asym_sd (wrappers.py). Run on the site holding the runs:
    python analysis/preproc_settle/logf0_shift.py > out.json
"""
import glob, gzip, io, json, os, re, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from wrappers import _ASYM_BOUND  # noqa: E402


def buffers(run):
    for f in ("model_run0_best.pt.gz", "model_run0_best.pt", "model_run0.pt.gz", "model_run0.pt"):
        p = os.path.join(run, "models", f)
        if os.path.exists(p):
            raw = gzip.open(p).read() if p.endswith(".gz") else open(p, "rb").read()
            sd = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
            sd = sd.get("model", sd)
            g = {k.split(".")[-1]: v for k, v in sd.items() if k.endswith(("asym_logF0", "asym_sd"))}
            return {k: float(v) for k, v in g.items()} if "asym_logF0" in g else None
    return None


# (fine-tune glob, regex turning a fine-tune's name into its from-scratch control's)
PAIRS = [("runs/kit/*pre_zngft*_A[46]_*", r"pre_zngft", "pre_zngscr"),
         ("runs/kit/*pre_ttloop_ft_A[46]_*", r"pre_ttloop_ft", "pre_ttloop_scr"),
         ("runs/catalog_v4_long/pre_h5_*h5ft_a[46]_*", r"h5ft", "h5scr"),
         ("runs/kit/*pre_catft_A[46]*", r"pre_catft_", "pre_")]
out = []
for pat, a, b in PAIRS:
    for ft in sorted(glob.glob(pat)):
        f = buffers(ft)
        if f is None:
            continue
        ctl = re.sub(a, b, ft).replace("kit_A_ft_", "kit_A_")   # a fine-tune's run dir carries mode A_ft
        if not os.path.isdir(ctl) and "pre_catft_" in ft:   # KIT: the 1e5 from-scratch cell of the same arm
            ctl = next(iter(sorted(glob.glob(re.sub(r"_r\d+_seed", "_seed", ctl)))), ctl)
        c = buffers(ctl) if os.path.isdir(ctl) else None
        row = {"finetune": ft, "control": ctl if c else None, "F0_finetune": f["asym_logF0"],
               "asym_sd": f.get("asym_sd"), "cap": _ASYM_BOUND * f["asym_sd"] if "asym_sd" in f else None}
        if c:
            row.update(F0_control=c["asym_logF0"], shift=f["asym_logF0"] - c["asym_logF0"])
        out.append(row)
json.dump(out, sys.stdout, indent=1)
