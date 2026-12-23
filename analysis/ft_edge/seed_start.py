"""ft_edge: does a scratch run at the parent's seed start from the parent's own first weights? (the overlap 0.361 of seed 42's scratch start, s26_start.py)
Per seed: the model built directly after seeding, from the parent's stored config and from a scratch run's. Read on the matrices Muon trains in the blocks: whether the two builds
agree, the projection of the build on the parent's trained weights, and the projection expected if the parent had kept its start scaled by its weight decay alone.
    python analysis/ft_edge/seed_start.py <parent dir> <scratch run dir> <seed>...     (CPU; one line, SEED_START <json>)
    python3 analysis/ft_edge/seed_start.py --self-test
"""
import json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def overlap(w0, wp, d):
    """projection of the start w0 on the trained wp, and what it is if wp = d w0 + (a part orthogonal to w0)"""
    return {"p": float(w0 @ wp / (wp @ wp)), "p_decay_only": float(d * (w0 @ w0) / (wp @ wp)), "kept": float(w0 @ wp / (w0 @ w0))}


def main(parent, scratch, *seeds):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from base_experiment import _torch_load
    cp, cs = (OmegaConf.load(os.path.join(d, "config.yaml")) for d in (parent, scratch))
    c = _torch_load(os.path.join(parent, "models", "model_run0_best.pt"), map_location="cpu", weights_only=False)
    sd = c.get("model_live", c["model"])

    def built(cfg, seed):
        n = sd["net.net.linear_in.weight"].shape[1] - 4   # the run sets these sizes from its data (experiment.py), after its config is stored
        cfg.model.token_size, cfg.model.net.num_scalars, cfg.model.net.in_channels = n, n, n + 4
        torch.random.manual_seed(seed); np.random.seed(seed)
        return instantiate(cfg.model).state_dict()

    same = OmegaConf.to_container(cp.model) == OmegaConf.to_container(cs.model)
    names = [k for k, v in built(cp, 0).items() if v.ndim == 2 and ".blocks." in k and k in sd]
    assert names, "no block matrix found"
    flat = lambda x: torch.cat([x[n].double().reshape(-1) for n in names])
    z = np.load(os.path.join(parent, "train_steps.npz"))
    m = np.isfinite(z["grad_norm"]) & (z["step"] <= int(c.get("step", z["step"].max())))
    d = float(np.exp(np.log1p(-z["lr"][m].astype(float) * float(cp.training.muon_weight_decay)).sum()))
    out = {"parent": parent, "parent_seed": int(cp.seed), "n_matrices": len(names), "parent_steps": int(m.sum()), "decay_factor": d, "same_model_config": same, "seeds": {}}
    for s in map(int, seeds):
        a, b = built(cp, s), built(cs, s)
        out["seeds"][s] = {"parent_and_scratch_builds_equal": all(torch.equal(a[k], b[k]) for k in a), **overlap(flat(a), flat(sd), d)}
    print("SEED_START " + json.dumps(out), flush=True)


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        a, b = torch.tensor([1., 0.]).double(), torch.tensor([.5, 1.]).double()
        r = overlap(a, b, 0.5)
        assert abs(r["p"] - 0.4) < 1e-12 and abs(r["p"] - r["p_decay_only"]) < 1e-12 and r["kept"] == 0.5
        print("ok")
    else:
        main(*sys.argv[1:])
