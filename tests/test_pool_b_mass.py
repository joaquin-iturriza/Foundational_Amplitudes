"""tools/pool_physics.b_mass_of_pool: the mass of the b inside the loops of a pool's labels, read from the pool's own
sidecar (loop_factor's mb: our hand-made one-loop pools 4.7 GeV, the catalogue's 0), never guessed."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.pool_physics import b_mass_of_pool


@pytest.mark.parametrize("side,mb", [
    ({"physics": {"model": "loop_sm-no_b_mass"}}, 0.0), ({"physics": {"model": "loop_sm-no_b_mass", "MB": 4.7}}, 0.0),
    ({"physics": {"model": "loop_sm", "MB": 4.7}}, 4.7), ({"physics": {"model": "loop_sm", "missing": ["MB"]}}, None),
    ({"physics": None}, None), ({}, None), (None, None)])
def test_b_mass_of_pool(tmp_path, side, mb):
    pool = str(tmp_path / "p.npy")
    if side is not None:
        json.dump(side, open(pool + ".recipe.json", "w"))
    assert b_mass_of_pool(pool) == mb
