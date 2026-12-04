"""sampling.virt_mixture (plan loop_transfer_uudd step 29): a one-loop pool built through the catalog's mixture keeps
each stored V row-aligned with its own Born, with a fake MadLoop (V = -B/2, B = 1/min s_ij) on CPU."""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, "tools"); sys.path.insert(0, ".")


def test_virt_mixture_rows_aligned():
    import nlo_virtual_pipeline as N, mg5_pipeline_final as mg

    def fake(process, *a, **k):
        last = {}

        def ev(mom, sq):
            f = mom[2:]
            s = min((f[i] + f[j])[0] ** 2 - ((f[i] + f[j])[1:] ** 2).sum()
                    for i in range(len(f)) for j in range(i + 1, len(f)))
            last["born"] = 1.0 / s
            return -0.5 * last["born"], True
        return ev, (lambda m: m), last, {"v3": False, "heavy_m": 0, "m_shift": 0, "ew": False, "loopind": False}

    real, N.virt_evaluator = N.virt_evaluator, fake
    try:
        pol = mg.sampling_policy({"kind": "virt", "sampling": {"mode": "mixture", "virt_mixture": True}})
        with tempfile.TemporaryDirectory() as d:
            N.generate_virt_dataset("uubar_ddbarg_qcdborn", 25, 1000, 200, f"{d}/m.npy", seed=1, sampling=pol)
            a, b = np.load(f"{d}/m.npy"), np.load(f"{d}/m.born.npy")
            assert len(a) == 200 and np.allclose(a[:, -1], -0.5 * b)
    finally:
        N.virt_evaluator = real


if __name__ == "__main__":
    test_virt_mixture_rows_aligned()
