"""tools/kit_predict.vb_ln_residual: a subtraction run's (data.target_loop_subtract) prediction scored on V/B = T + O."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from preprocessing import get_fn  # noqa: E402
from tools.kit_predict import vb_ln_residual  # noqa: E402


def _prep(T, trafos, mean, std):
    return (get_fn(trafos[0])(T, None) - mean) / std


def test_offset_added_back():
    rng = np.random.default_rng(0)
    O = rng.uniform(20, 1e5, 500)                 # U: Coulomb + Sudakov, large near threshold
    vb = O * rng.uniform(0.5, 2.0, 500)           # positive V/B, T = V/B - O of both signs
    T = vb - O
    trafos, mean, std = ["signedlog:3.0", "standardization"], 0.4, 2.5
    y = _prep(T, trafos, mean, std)
    res, p, t = vb_ln_residual(y, y, mean, std, trafos, O)
    assert np.allclose(t, vb, rtol=1e-10) and np.allclose(res, 0, atol=1e-10)
    # a prediction of 2 V/B gives ln 2 in every event, whatever T's sign
    res2, _, _ = vb_ln_residual(_prep(2 * vb - O, trafos, mean, std), y, mean, std, trafos, O)
    assert np.allclose(res2, np.log(2), atol=1e-9)
    assert (T < 0).any() and (T > 0).any()


def test_exact_truth_scored():
    # the stored standardized T is float32: where V/B << O its rebuilt V/B is off by ~1e-7 |O| (most of V/B); the
    # exact V/B is scored, the rebuilt one only returned (kit_twoloop_data's _raw bug, replayed on kit_predict)
    rng = np.random.default_rng(1)
    O = rng.uniform(1e4, 1e5, 500)
    vb = O * 1e-6 * rng.uniform(0.5, 2.0, 500)    # V/B far below the offset
    trafos, mean, std = ["signedlog:3.0", "standardization"], 0.4, 2.5
    y64 = _prep(vb - O, trafos, mean, std)
    y32 = y64.astype(np.float32)
    res, _, t = vb_ln_residual(y64, y32, mean, std, trafos, O, exact=vb)
    assert np.max(np.abs(t / vb - 1)) > 1e-2    # the rebuilt truth is far off
    assert np.max(np.abs(res)) < 1e-4    # the float64 prediction itself carries ~1e-16 |O| / V/B


if __name__ == "__main__":
    test_exact_truth_scored()
    test_offset_added_back()
    print("ok")
