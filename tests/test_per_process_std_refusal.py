import pytest
from omegaconf import OmegaConf

from experiment import refuse_per_process_std


def test_per_process_std_refused_D737():
    off = OmegaConf.create({"shared_standardization": False, "allow_per_process_std": False})
    with pytest.raises(ValueError, match="D737"):
        refuse_per_process_std(off, 2)
    refuse_per_process_std(off, 1)
    refuse_per_process_std(OmegaConf.create({"shared_standardization": True}), 2)
    refuse_per_process_std(OmegaConf.create({"shared_standardization": False, "allow_per_process_std": True}), 2)


def test_finetune_own_stats_refused_D746():
    data = OmegaConf.create({"shared_standardization": True, "allow_per_process_std": False})
    own = OmegaConf.create({"pretrained_path": "/p/models/m.pt", "target_stats": "own"})
    for n in (1, 3):                                   # whatever the process count
        with pytest.raises(ValueError, match="D746"):
            refuse_per_process_std(data, n, own)
    refuse_per_process_std(data, 1, own, train=False)  # an evaluation-only build reads a pool on its own stats
    with pytest.raises(ValueError, match="D746"):     # D737's opt-out does not lift it
        refuse_per_process_std(OmegaConf.create({"shared_standardization": True, "allow_per_process_std": True}), 1, own)
    for ts in ("parent", "parent_shared"):
        refuse_per_process_std(data, 1, OmegaConf.create({"pretrained_path": "/p/m.pt", "target_stats": ts}))
    refuse_per_process_std(data, 1, OmegaConf.create({"pretrained_path": None, "target_stats": "own"}))  # scratch
