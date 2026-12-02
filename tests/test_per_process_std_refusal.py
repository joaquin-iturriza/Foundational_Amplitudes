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
