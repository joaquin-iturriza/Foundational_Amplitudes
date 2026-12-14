"""data.order_feature_override changes the order features of the named process only, never the order vector the
target reads (experiment._order_row against _orders_of; plan fg_preproc, the loop flag read)."""
import os
import sys

import numpy as np
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiment import AmplitudeExperiment  # noqa: E402


def _exp(override):
    e = object.__new__(AmplitudeExperiment)
    e.cfg = OmegaConf.create({"data": {"dataset": ["v4_gg_zh_loop", "v4_gg_zz_loop"],
                                       "amp_orders": [[1, 0, 2, 2], [1, 0, 2, 2]],
                                       "order_feature_override": override}})
    e._coupling_scalar_row = lambda i: np.zeros(0, np.float32)
    e._internal_mass_row = lambda i: np.zeros(0, np.float32)
    return e


def test_override():
    e = _exp({"v4_gg_zh_loop": [0, 0, 2, 2]})
    ao = e.cfg.data.amp_orders
    assert e._order_row(0, ao).tolist() == [0, 0, 2, 2] and e._order_row(1, ao).tolist() == [1, 0, 2, 2]
    assert e._orders_of("v4_gg_zh_loop") == [1, 0, 2, 2]          # the target's order vector is unchanged
    assert _exp(None)._order_row(0, ao).tolist() == [1, 0, 2, 2]


if __name__ == "__main__":
    test_override()
    print("ok")
