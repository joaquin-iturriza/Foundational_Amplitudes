"""ft_edge step 22 Part A: trajectory.output_stats, the mean output's measures in target units."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis", "ft_edge"))
from trajectory import output_stats


def test_output_stats_target_units():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 0.027, 1000)            # a target 37x narrower than the standardisation (SPatS's case)
    zp, z = y + 0.01, y + 0.01 + rng.normal(0, 0.002, 1000)
    d = output_stats(z, zp, y, 5.47, 4)
    assert np.isclose(d["target_std"], np.std(y) * 5.47)
    assert np.isclose(d["out_std"], np.std(z) * 5.47)
    assert np.isclose(d["d_out_rms"], np.sqrt(np.mean((z - zp) ** 2)) * 5.47)
    assert np.isclose(d["d_out_rms_per_step"], d["d_out_rms"] / 4)
    assert np.isclose(d["med_r"], np.median(np.abs(z - y)) * 5.47)


def test_output_stats_first_read():
    y = np.zeros(10); z = np.ones(10)
    d = output_stats(z, None, y, 2.0, 0)
    assert "d_out_rms" not in d and d["med_r"] == 2.0


def test_progress_against_residual():
    y = np.zeros(4); zp = np.array([1.0, -1, 1, -1]); z = zp / 2    # half the residual removed, straight at the target
    d = output_stats(z, zp, y, 1.0, 1)
    assert np.isclose(d["d_out_over_r_prev"], 0.5) and np.isclose(d["cos_d_out_neg_r_prev"], 1.0)
