"""A wave of guided GP trials, suggested blind of each other, must not pile up on one EI peak (dyhpo_sampler._suggest_gp's
minimum gap to trials in flight; zng1_lloca_lr_search wave 2, 2026-12-04: three trials at the same lr)."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sweep.dyhpo_sampler import DyHPOSampler  # noqa: E402


def test_wave_spreads(tmp_path):
    space = [{"name": "training.lr", "type": "float_log", "low": 1e-4, "high": 1e-1}]
    S = DyHPOSampler(space, {"t_steps": [1]}, n_candidates=2000, seed=42, output_path=str(tmp_path), n_startup=3,
                     surrogate="gp")
    for _ in range(3):   # start-up wave, observed: the loss falls toward the low edge, so EI peaks there
        i, hp, t = S.suggest()
        S.observe(i, t, float(hp["training.lr"]))
    wave = [math.log10(S.suggest()[1]["training.lr"]) for _ in range(3)]
    gaps = [abs(a - b) for k, a in enumerate(wave) for b in wave[k + 1:]]
    assert min(gaps) > 0.14, wave   # ~MIN_GAP of the 3-decade range apart (the cube spans the drawn candidates): three points, not one bought 3x


if __name__ == "__main__":
    import tempfile, pathlib
    test_wave_spreads(pathlib.Path(tempfile.mkdtemp()))
    print("ok")
