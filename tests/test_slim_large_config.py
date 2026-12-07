"""config/model/lgatr_slim.yaml (small) and lgatr_slim_large.yaml (large, long pretrainings) differ only in width.
Counts are for in_s_channels=20 (d_particle_hidden 16 + 4 order features) and loss HETEROSC, as the default encoding builds them."""
import os
import sys

import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from particle_ids import GLOBAL_PROPERTY_MATRIX as G  # noqa: E402


@pytest.mark.parametrize("model,n", [("lgatr_slim", 38034), ("lgatr_slim_large", 1545914)])
def test_param_count(model, n):
    with initialize_config_dir(os.path.join(ROOT, "config"), version_base=None):
        cfg = compose("amplitudes", overrides=[f"model={model}"])
    cfg.model.net.in_s_channels, cfg.model.net.loss = 20, "HETEROSC"
    w = instantiate(cfg.model)
    w.setup_particle_features(use_pids=False, property_matrix=G)
    assert sum(p.numel() for p in w.parameters() if p.requires_grad) == n
