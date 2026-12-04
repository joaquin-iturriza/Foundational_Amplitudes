"""sampling.virt_mixture (plan loop_transfer_uudd step 29): a one-loop pool built through the catalog's mixture, its
candidates steered on the Born's tree standalone and MadLoop called only on kept events, keeps each stored V
row-aligned with its own Born; an unusable MadLoop point is replaced by the next event of the same mixture draw, and
more than 2% unusable is refused. Fake MadLoop (V = -B/2, B = 1/min s_ij) and fake tree label on CPU."""
import contextlib, os, sys, tempfile
import numpy as np
import pytest
sys.path.insert(0, "tools"); sys.path.insert(0, ".")


def _min_s(mom):
    f = mom[2:]
    return min((f[i] + f[j])[0] ** 2 - ((f[i] + f[j])[1:] ** 2).sum()
               for i in range(len(f)) for j in range(i + 1, len(f)))


def _build(n, bad_every=0, seed=1):
    """Build a pool of n events; every bad_every-th MadLoop call is unusable (0: none). Returns (pool, born, calls,
    mixture momenta drawn)."""
    import nlo_virtual_pipeline as N, mg5_pipeline_final as mg
    calls, drawn = [], []

    def fake(process, *a, **k):
        last = {}

        def ev(mom, sq):
            calls.append(1)
            last["born"] = 1.0 / _min_s(mom)
            if bad_every and len(calls) % bad_every == 0:
                return 0.0, False
            return -0.5 * last["born"], True
        return ev, (lambda m: m), last, {"v3": False, "heavy_m": 0, "m_shift": 0, "ew": False, "loopind": False}

    @contextlib.contextmanager
    def fake_tree(tree):
        assert tree == "v3_uux_ddxg"
        yield lambda evs, sqs: np.array([1.0 / _min_s(P) for P, _ in evs])

    real_mix = mg.build_mixture_dataset

    def spy_mix(*a, **k):
        out = real_mix(*a, **k)
        drawn.extend(P.tobytes() for P, _ in out[0])
        return out

    saved = N.virt_evaluator, N.tree_label, mg.build_mixture_dataset
    N.virt_evaluator, N.tree_label, mg.build_mixture_dataset = fake, fake_tree, spy_mix
    try:
        pol = mg.sampling_policy({"kind": "virt", "sampling": {"mode": "mixture", "virt_mixture": True}})
        with tempfile.TemporaryDirectory() as d:
            N.generate_virt_dataset("uubar_ddbarg_qcdborn", 25, 1000, n, f"{d}/m.npy", seed=seed, sampling=pol,
                                    steer_tree="v3_uux_ddxg")
            return np.load(f"{d}/m.npy"), np.load(f"{d}/m.born.npy"), len(calls), drawn
    finally:
        N.virt_evaluator, N.tree_label, mg.build_mixture_dataset = saved


def test_virt_mixture_rows_aligned():
    a, b, calls, _ = _build(200)
    assert len(a) == 200 and np.allclose(a[:, -1], -0.5 * b)
    assert calls == 200   # MadLoop on kept events only


def test_virt_mixture_unusable_redrawn_from_mixture():
    # every 100th call unusable: 1% of the pool, replaced by the mixture's surplus events
    a, b, calls, drawn = _build(1000, bad_every=100)
    assert len(a) == 1000 and np.allclose(a[:, -1], -0.5 * b)
    assert calls > 1000
    stored = {r[:20].reshape(5, 4).tobytes() for r in a}
    assert stored <= set(drawn)   # every stored event, replacements included, comes from the mixture draw


def test_virt_mixture_unusable_over_2pct_refused():
    import nlo_virtual_pipeline as N
    with pytest.raises(N.PoleGuardError):
        _build(400, bad_every=20)   # 5% unusable


if __name__ == "__main__":
    test_virt_mixture_rows_aligned(); test_virt_mixture_unusable_redrawn_from_mixture()
    test_virt_mixture_unusable_over_2pct_refused()
