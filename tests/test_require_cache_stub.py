"""datagen.ensure_dataset under require_cache: a train pool moved off the site and standing as its identity stub
(keyed_aug.pool_stub) is returned for data_mmap to read, not refused (loop_r parity FA-ccin2p3-7dc3b8e8, E34074);
without the stub, or beside another recipe's sidecar, it still refuses."""
import hashlib
import json
import os

import numpy as np
import pytest

import datagen
import mg5_pipeline_final as mg
from keyed_aug import STUB_SUFFIX

ENTRY = {"name": "ee_ddg_nlo", "sqrts": [25, 1000], "n_train": 50000, "n_val": 5000, "n_test": 5000,
         "sampling": {"mode": "mixture", "virt_mixture": True}}


def test_stubbed_train_pool_under_require_cache(tmp_path):
    mg.register_recipe_processes([ENTRY])
    rec = mg.variable_energy_recipe("ee_ddg_nlo", 25.0, 1000.0, 50000, role="train", seed=42)
    out = mg.recipe_output_path(rec, str(tmp_path))
    call = lambda: datagen.ensure_dataset("ee_ddg_nlo", 25.0, 1000.0, 50000, "train", 42, str(tmp_path),
                                          require_cache=True)
    side = out + ".recipe.json"
    json.dump({"recipe_id": mg.recipe_id(rec)}, open(side, "w"))
    with pytest.raises(RuntimeError, match="require_cache"):    # sidecar alone, no pool, no stub
        call()
    json.dump({"recipe_sha256": hashlib.sha256(open(side, "rb").read()).hexdigest(), "identity": ["x", 1, "y"]},
              open(out + STUB_SUFFIX, "w"))
    assert call() == out                                       # the stub stands for the absent pool
    json.dump({"recipe_id": "another"}, open(side, "w"))       # a stale sidecar: the stub is not this recipe's
    with pytest.raises(RuntimeError, match="require_cache"):
        call()
    np.save(out, np.zeros((2, 2)))                             # the stub never shadows a pool of another recipe
    with pytest.raises(RuntimeError):
        call()


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q"]))
