"""nlo_virtual_pipeline.label_events keeps MadLoop's raw c0 / c1 / c2 / rc per point beside ok / value / born / alphas
(loop_r step 27 rev 16e): kept also where the guard drops the point; nan / -1 where the evaluator does not set them."""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, "tools"); sys.path.insert(0, ".")


def _run(set_raw):
    import nlo_virtual_pipeline as N
    proc = "v4_bbx_wpwm"
    npart = len(N.VIRT_PROCESSES[proc]["pdg_ids"])

    def fake(process, *a, **k):
        last, n = {}, []

        def ev(mom, sq):
            n.append(1)
            last["born"] = 2.0
            if set_raw:
                last.update(c0=-3.0 * len(n), c1=-4.0, c2=-8 / 3 + 1e-2 * (len(n) == 2), rc=100 + len(n))
            return (-6.0 * len(n), len(n) != 2)
        return ev, (lambda m: m), last, {"v3": False, "heavy_m": 0, "m_shift": 0, "ew": False, "loopind": False}

    saved, N.virt_evaluator = N.virt_evaluator, fake
    try:
        with tempfile.TemporaryDirectory() as d:
            rows = np.zeros((3, npart * 4)); rows[:, 0] = rows[:, 3] = rows[:, 4] = 50.0; rows[:, 7] = -50.0
            np.save(f"{d}/m.npy", rows)
            N.label_events(proc, f"{d}/m.npy", f"{d}/o.npz")
            return dict(np.load(f"{d}/o.npz"))
    finally:
        N.virt_evaluator = saved


def test_raw_fields_kept_where_dropped():
    z = _run(True)
    assert list(z["ok"]) == [True, False, True]
    assert np.allclose(z["c0_ml"], [-3, -6, -9]) and np.allclose(z["c1"], -4) and list(z["rc"]) == [101, 102, 103]
    assert abs(z["c2"][1] + 8 / 3 - 1e-2) < 1e-12
    assert np.allclose(z["born"], 2.0) and np.allclose(z["alphas"], 0.118) and z["value"][0] == -6.0


def test_raw_fields_default_without_evaluator_support():
    z = _run(False)
    assert np.isnan(z["c0_ml"]).all() and np.isnan(z["c2"]).all() and (z["rc"] == -1).all()
    assert list(z["ok"]) == [True, False, True] and np.allclose(z["value"], [-6, -12, -18])
