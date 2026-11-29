"""data.reshift_mass_scheme: a pool corrected by tools/unshift_pools.unshift gets its stored column back exactly."""
import json, os, sys, tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_reshift_inverts_unshift():
    from experiment import AmplitudeExperiment
    from keyed_aug import pool_identity
    from tools.unshift_pools import unshift
    rng = np.random.default_rng(0)
    n, E = 50, rng.uniform(100, 500, 50)
    rows = np.zeros((n, 5 * 4 + 1))
    rows[:, 0], rows[:, 3], rows[:, 4], rows[:, 7] = E, E, E, -E          # incoming pair along z: s = 4 E^2
    born = rng.uniform(1e-6, 1e-4, n)
    rows[:, -1] = rng.uniform(1e-6, 1e-4, n)                              # the stored, shifted column
    m = 173.0
    fixed, _ = unshift(rows, born, m, False, 0.118)
    with tempfile.TemporaryDirectory() as d:
        pool = os.path.join(d, "x_1-2GeV_val_amplitudes.npy")
        np.save(pool, fixed)
        json.dump({"process": "proc", "mass_shift": "none"}, open(pool + ".recipe.json", "w"))
        np.save(pool[:-4] + ".born.npy", born)
        json.dump({"pool_identity": pool_identity(pool)}, open(pool[:-4] + ".born.npy.json", "w"))
        out = AmplitudeExperiment._reshift_mass_scheme(pool, fixed, fixed[:, [-1]], {"proc": ("vb", m)})
    assert np.allclose(out[:, 0], rows[:, -1], rtol=1e-12, atol=0)


if __name__ == "__main__":
    test_reshift_inverts_unshift(); print("ok")
