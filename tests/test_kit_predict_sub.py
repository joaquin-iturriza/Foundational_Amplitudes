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


if __name__ == "__main__":
    test_offset_added_back()
    print("ok")
