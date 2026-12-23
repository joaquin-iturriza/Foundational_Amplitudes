"""ft_edge step 29: how far the fine-tune's output layer (linear_out) moves from its fit. The fit is made in the job and not kept, so the first
kept checkpoint, step 4, stands for it. Per run and kept step: ||w_k - w_4||, ||w_4||, over the layer and over the row of the mean alone. CPU, weights only.
    python analysis/ft_edge/s29_head.py <run dir>...     (on the site; one JSON line)
    python3 analysis/ft_edge/s29_head.py --self-test
"""
import glob, json, os, re, sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
STEP = re.compile(r"_step(\d+)\.pt")


def head(sd):
    """the output layer's weight and bias as one matrix, a row per output (row 0 the mean, base_experiment._init_mu_row_scale)"""
    w, b = ([v for k, v in sd.items() if "linear_out" in k and k.endswith(e)] for e in ("weight", "bias"))
    assert len(w) == 1 and len(b) <= 1, [k for k in sd if "linear_out" in k]
    w = w[0].double()
    return torch.cat([w, b[0].double().reshape(len(w), 1)], 1) if b else w


def moved(h, h4):
    n = lambda x: float(x.norm())
    return {"d": n(h - h4), "n4": n(h4), "d_mean": n(h[0] - h4[0]), "n4_mean": n(h4[0])}


def read(rd):
    from base_experiment import _torch_load   # the kept checkpoints are gzipped
    f = {int(STEP.search(p).group(1)): p for p in glob.glob(os.path.join(rd, "models", "model_run*_step*.pt*")) if STEP.search(p)}
    out, h4 = {}, None
    for k in sorted(f):
        c = _torch_load(f[k], map_location="cpu")
        h = head(c.get("model_live", c["model"]))   # the live weights, as trajectory.py's distances
        h4 = h if h4 is None else h4
        out[k] = moved(h, h4)
    assert min(out) == 4, (rd, sorted(out))
    return out


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        a = {"x.linear_out.weight": torch.tensor([[3., 0.], [0., 0.]]), "x.linear_out.bias": torch.tensor([4., 0.])}
        b = {**a, "x.linear_out.bias": torch.tensor([4., 2.])}
        assert moved(head(b), head(a)) == {"d": 2.0, "n4": 5.0, "d_mean": 0.0, "n4_mean": 5.0}
        print("ok")
    else:
        print("S29_HEAD " + json.dumps({rd: read(rd) for rd in sys.argv[1:]}), flush=True)
