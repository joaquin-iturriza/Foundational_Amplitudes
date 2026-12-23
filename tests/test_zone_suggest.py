"""An extended search's guided trials go to the zone asked for, with every observation kept (dyhpo_sampler.suggest zone, drive.py --zone)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sweep.dyhpo_sampler import DyHPOSampler  # noqa: E402


def test_zone(tmp_path):
    space = [{"name": "training.lr", "type": "float_log", "low": 1e-3, "high": 1e-1}]
    S = DyHPOSampler(space, {"t_steps": [1]}, n_candidates=500, seed=42, output_path=str(tmp_path), n_startup=3, surrogate="gp")
    for _ in range(5):
        i, hp, t = S.suggest()
        S.observe(i, t, float(hp["training.lr"]) ** -1)   # best at the high edge: nothing pulls the search down
    with pytest.raises(AssertionError):
        S.suggest(zone=("training.lr", 1e-4, 9e-4))       # not extended yet
    S.extend_range("training.lr", low=1e-4, n_new=50)
    assert S.suggest()[1]["training.lr"] > 1e-3
    zone = [S.suggest(zone=("training.lr", 1e-4, 1e-3))[1]["training.lr"] for _ in range(3)]
    assert all(1e-4 <= x <= 1e-3 for x in zone) and len(set(zone)) == 3 and len(S._val_loss_history) == 5
