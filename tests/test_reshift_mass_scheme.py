"""data.reshift_mass_scheme: a corrected pool gets its stored column back exactly for a parent trained before the
correction, stays as it is for one trained after, and is refused when that cannot be told."""
import json, os, sys, tempfile

import numpy as np
import pytest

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
    import datetime
    day = "2026-11-29"
    d0 = datetime.datetime.strptime(day, "%Y-%m-%d").timestamp()
    with tempfile.TemporaryDirectory() as d:
        pool = os.path.join(d, "x_1-2GeV_val_amplitudes.npy")
        np.save(pool, fixed)
        side = {"process": "proc", "mass_shift": "none", "provenance": {"unshifted": {"date": day}}}
        json.dump(side, open(pool + ".recipe.json", "w"))
        np.save(pool[:-4] + ".born.npy", born)
        json.dump({"pool_identity": pool_identity(pool)}, open(pool[:-4] + ".born.npy.json", "w"))
        f = lambda span: AmplitudeExperiment._reshift_mass_scheme(pool, fixed, fixed[:, [-1]], {"proc": ("vb", m)}, span)
        # a parent trained before the correction day: its shifted target back exactly
        assert np.allclose(f((d0 - 9 * 86400, d0 - 8 * 86400))[:, 0], rows[:, -1], rtol=1e-12, atol=0)
        # a parent trained after it: the corrected pool as stored
        assert np.array_equal(f((d0 + 2 * 86400, d0 + 3 * 86400)), fixed[:, [-1]])
        # a training that overlaps the correction day cannot be told: refused
        with pytest.raises(AssertionError, match="overlaps"):
            f((d0 - 86400, d0 + 3600))
        # a corrected pool with no correction date: refused
        side["provenance"] = {}
        json.dump(side, open(pool + ".recipe.json", "w"))
        with pytest.raises(AssertionError, match="no provenance.unshifted.date"):
            f((d0 - 9 * 86400, d0 - 8 * 86400))
        # the parent's span: its run root's config.yaml and the checkpoint behind a sigma_stage's models link
        root = os.path.join(d, "run"); os.makedirs(os.path.join(root, "models")); os.makedirs(os.path.join(root, "sigma_stage"))
        for f in ("config.yaml", "data_stats.json", "models/b.pt"):
            open(os.path.join(root, f), "w").close()
        os.symlink("../models", os.path.join(root, "sigma_stage", "models"))
        # a resumed parent: config.yaml rewritten at its second segment (150), data_stats.json kept from the first (100)
        for f, t in (("config.yaml", 150), ("data_stats.json", 100), ("models/b.pt", 200)):
            os.utime(os.path.join(root, f), (t, t))
        assert AmplitudeExperiment._parent_span(os.path.join(root, "sigma_stage", "models", "b.pt")) == (100, 200)
        os.rename(os.path.join(root, "models", "b.pt"), os.path.join(root, "models", "b.pt.gz"))   # a gzipped one
        assert AmplitudeExperiment._parent_span(os.path.join(root, "sigma_stage", "models", "b.pt")) == (100, 200)

if __name__ == "__main__":
    test_reshift_inverts_unshift(); print("ok")
