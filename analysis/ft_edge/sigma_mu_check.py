"""ft_edge: does the HETEROSC sigma stage move anything but the sigma row in models/<best>?

For each run dir whose val_loss_no_reg-best step is its last step checkpoint, models/model_run*_best.pt (the sigma
stage's model, promote_final_model) is diffed tensor by tensor against models/model_run*_step<last>.pt (the training's
weights at that step): the max |difference| per tensor, the readout's rows split into mu (all but the last) and sigma.
    python analysis/ft_edge/sigma_mu_check.py <run_dir>:<best_step> ...   (on the site, a CPU job)   -> SIGMU <json> per run
<best_step> is the run's val_loss_no_reg-best step (its result JSON); a run whose best step is not its last step
checkpoint is refused (the two files are then different training steps, not the sigma stage's doing).
"""
import glob, json, os, re, sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from base_experiment import _torch_load  # noqa: E402


def diff(a, b):
    out = {}
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            out[k] = "only in " + ("best" if k in a else "step")
            continue
        x, y = a[k], b[k]
        if not (torch.is_tensor(x) and torch.is_floating_point(x)):
            if torch.is_tensor(x) and not torch.equal(x, y):
                out[k] = "non-float differs"
            continue
        d = (x.double() - y.double()).abs()
        if k.endswith(("linear_out.weight", "linear_out.bias")) and x.shape[0] > 1:
            out[k + "[mu rows]"] = float(d[:-1].max())
            out[k + "[sigma row]"] = float(d[-1:].max())
        elif float(d.max()) > 0:
            out[k] = float(d.max())
    return out


for arg in sys.argv[1:]:
    rd, best_step = arg.rsplit(":", 1)
    rd = os.path.join(ROOT, rd)
    best = glob.glob(os.path.join(rd, "models", "model_run*_best.pt*"))
    steps = sorted(glob.glob(os.path.join(rd, "models", "model_run*_step*.pt*")),
                   key=lambda p: int(re.search(r"_step(\d+)\.pt", p).group(1)))
    if not best or not steps:
        print("SIGMU " + json.dumps({"run_dir": rd, "missing": {"best": bool(best), "steps": bool(steps)}}), flush=True)
        continue
    last = int(re.search(r"_step(\d+)\.pt", steps[-1]).group(1))
    if last != int(best_step):
        print("SIGMU " + json.dumps({"run_dir": rd, "missing": f"best step {best_step} is not the last step checkpoint {last}"}), flush=True)
        continue
    b, s = _torch_load(best[0], map_location="cpu"), _torch_load(steps[-1], map_location="cpu")
    rec = {"run_dir": os.path.relpath(rd, ROOT), "best": os.path.basename(best[0]), "step": os.path.basename(steps[-1]),
           "best_keys": sorted(k for k in b if not k.startswith("_")), "step_keys": sorted(s)}
    for kind in ("model", "model_live"):
        if kind in b and kind in s:
            rec[kind] = {k: v for k, v in diff(b[kind], s[kind]).items() if v}
    if "model_live" in s:   # which of the step file's two states the best file's "model" equals
        rec["best_model_vs_step_live"] = {k: v for k, v in diff(b["model"], s["model_live"]).items() if v}
    print("SIGMU " + json.dumps(rec), flush=True)
